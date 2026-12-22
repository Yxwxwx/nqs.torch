"""Development transport for the coupled bath. Only the realized readout propagates."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from nqs_torch.estimator._product_guard import _jk
from nqs_torch.gradient._product_fit import retract
from nqs_torch.models.vibronic import Features, Identity, ProductVibronicNQS
from nqs_torch.optimizer._projected_correction import horizontal_witness, signed_step

from .bath_response import BathResponse, residual_guide, surface_moments
from .path import free_index
from .response_probe import ResponseBank
from .systems import pyrazine


class Bank(ResponseBank):
    def __init__(self, b, tau, e, transform, seed):
        torch.nn.Module.__init__(self)
        self.b = b
        self.site = b.site
        self.tau = tau
        self.e = e
        self.transform = transform
        self.width = transform.shape[1]
        features = Features(1, self.width - 1, torch.Generator().manual_seed(seed))
        self.hidden = features(torch.arange(b.levels, dtype=torch.double)[:, None])
        self.cache = None

    def columns(self, x):
        return [q @ self.transform for q in self.b.split(self.b.prepare(x), self.tau, self.e)]

    def freeze(self, theta):
        """Compile the realized neural amplitudes for all local flip occupations."""
        params = theta * (1 + 0.1 * torch.tanh(self.hidden * theta))
        readout = self.transform[:, 0] + params @ self.transform[:, 1:].T
        return (self.tau, self.e, readout)


def values(b, state, data, tau):
    s, e, r = state
    q, h, d, u = b.split(data, s, e)
    k = data[2][0]
    a = r[k]
    return (q * a).sum(1), (h * a).sum(1) + tau * (
        (d * r[data[3][0]]).sum(1) + (u * r[data[4][0]]).sum(1)
    )


def orient(b, z):
    """Keep the full span while centering the first column on the predictor."""
    z = z / z.norm()
    v = z.clone()
    v[0] += torch.copysign(v.new_tensor(1.0), z[0])
    v /= v.norm()
    a = b - 2 * (b @ v[:, None]) * v
    a[:, 0] = b @ z
    return a


def moments(q, h, w):
    bra = q.T * w.square()
    return bra @ q, bra @ h


class Trial:
    def __init__(self, n, target, levels, count, seed):
        op = pyrazine(n, levels)
        self.seed = seed
        self.count = count
        self.b = b = BathResponse(op, free_index(op, target), capacity=32768)
        self.cursor = 0
        self.start = (0.0, b.energy, torch.eye(1, b.width, dtype=torch.double).expand(levels, -1))
        x, w, _ = self.panel(count=count * 2)
        v = b.split(b.prepare(x), 0.0, b.energy)[0]
        s = (v.T * w.square()) @ v
        vals, u = torch.linalg.eigh(s[1:, 1:])
        take = vals > vals[-1] * 1.0e-10
        mat = torch.zeros(b.width, 1 + int(take.sum()), dtype=torch.double)
        mat[0, 0] = 1
        mat[1:, 1:] = u[:, take] * vals[take].rsqrt()
        self.mat = mat
        x, w, _ = self.panel()
        v, h, _, _ = b.split(b.prepare(x), 0.0, b.energy)
        wit = self.witness(x, w, v @ mat, h @ mat, v @ mat, 0.0, lambda q, i: q @ mat)
        if int(wit.orientation) != (-1) ** free_index(op, target):
            raise ArithmeticError("wrong free orientation")
        self.sign = int(wit.orientation)
        self.rank = wit.rank
        if not self.sign or self.rank != mat.shape[1] - 1:
            raise ValueError(("unresolved initial chart", self.rank, mat.shape))
        self.initial = self.check(self.start, None)
        if self.initial["norm_ess"] < 32 or self.initial["upper"] > 1.0e-4:
            raise ValueError("anchor")

    def witness(self, x, w, q, h, v, tau, fn):
        keep = x[:, self.b.site] % 2 == 1

        def upper_rows():
            y, wt, _ = self.panel(self.b.upper_law)
            ok = y[:, self.b.site] % 2 == 0
            for z, r in zip(y[ok].split(1024), wt[ok].split(1024), strict=True):
                a, e = self.b.upper(z)
                yield fn(a, z[:, self.b.site]), e, r

        return horizontal_witness(
            *surface_moments(q[keep], h[keep], v[keep], w[keep], tau, upper_rows())
        )

    def panel(self, law=None, count=None):
        if law is None:
            law = self.b.law
        if count is None:
            count = self.count
        self.cursor += 1
        y = law.draw(count, torch.Generator().manual_seed(self.seed + 1000003 * self.cursor))
        x, inv, hits = torch.unique(y, dim=0, return_counts=True, return_inverse=True)
        lp = torch.cat([law.log_prob(z) for z in x.split(1024)])
        return x, (hits.double() / count * (-lp).exp()).sqrt(), (inv, hits, lp)

    def get(self, state, law=None):
        x, w, (inv, hits, _) = self.panel(law)
        tau, center, coefficients = state
        q, h = self.b.ladder(x, tau, center, coefficients, tau)
        i = torch.arange(len(x)), x[:, self.b.site]
        q, h = q[i], h[i]
        return x, q * w, h * w, inv, hits

    def check(self, state, law):
        _, q, h, iv, hits = self.get(state, law)
        e, se = _jk((q * h / hits)[iv], (q.square() / hits)[iv], 8)
        _, q, h, iv, hits = self.get(state, law)
        mass = (h - e * q).square()
        r, err = _jk((mass / hits)[iv], (q.square() / hits)[iv], 8)
        return dict(
            energy=float(e),
            se=float(se),
            rho=float(r.sqrt()),
            upper=float((r + 3 * err).sqrt()),
            ess=float(mass.sum().square() / (mass.square() / hits).sum().clamp_min(1.0e-100)),
            norm_ess=float(q.norm() ** 4 / (q.pow(4) / hits).sum()),
            nodes=int(hits[q == 0].sum()),
        )

    def distance(self, states):
        x, w, _ = self.panel()
        data = self.b.prepare(x)
        vec = []
        for st in states:
            q = values(self.b, st, data, st[0])[0] * w
            vec.append(q / q.norm())

        def pair(a, b):
            return float((a - b * (a @ b)).norm()), float((a @ b) ** 2)

        return [pair(vec[0], v) for v in vec[1:]]

    def fit_panel(self):
        x, _, (_, hits, lp) = self.panel()
        return x, lp - hits.double().log()

    def predictor(self, old, tau, ev):
        b = self.b
        mat = self.mat
        x, w, _ = self.panel()
        data = b.prepare(x)
        q, h = values(b, old, data, tau)
        e = float((q * w) @ (h * w) / (q * w).square().sum())
        ev["pilot"] = []
        y = None
        for j in range(2):
            v, h, d, u = b.split(data, tau, e)
            a = v @ mat
            ha = (h + tau * (d + u)) @ mat
            s, k = moments(a, ha, w)
            z = torch.linalg.solve(s, a.T @ (q * w.square()))
            rot = orient(torch.eye(len(s), dtype=s.dtype), z)
            step = signed_step(rot.T @ s @ rot, rot.T @ k @ rot)
            y = rot @ step.target()
            ne = float(y @ k @ y / (y @ s @ y))
            ev["pilot"].append([e, float(step.coefficients.norm()), ne])
            if j == 0:
                e = ne
                q = a @ y
        assert y is not None
        return e, orient(mat, y)

    def advance(self, old, tau, events):
        ev: dict[str, Any] = dict(tau=tau, cursor=self.cursor, steps=[])
        events.append(ev)
        b = self.b
        e, m = self.predictor(old, tau, ev)
        bank = Bank(b, tau, e, m, self.seed)
        model = ProductVibronicNQS(
            Identity(bank.width - 1), bank, 0, bank.width, anchor_tangent=True
        )
        for _ in range(3):
            x, w, _ = self.panel()
            q, h, v = bank.action(x, model.theta, False)
            step = signed_step(*moments(q, h + tau * v, w))
            train = self.fit_panel()
            test = self.fit_panel()
            bank.cache = (train[0], bank.columns(train[0])[0])
            try:
                fit, size = retract(model, model.chart(), step.target(), train, test)
            finally:
                bank.cache = None
            r: dict[str, Any] = dict(
                fit=fit,
                size=size,
                rank=len(step.spectrum),
                skew=float(step.skew),
                negative=int((step.spectrum < 0).sum()),
                checks=[],
            )
            ev["steps"].append(r)
            if not fit <= 0.1:
                ev["reject"] = "fit"
                return None
            state = bank.freeze(model.theta)
            x, q, h, _, _ = self.get(state)
            ee = q @ h / (q @ q)
            guide = residual_guide(b, state, x, ee)
            for _ in range(2):
                info = self.check(state, guide)
                r["checks"].append(info)
                if not (info["upper"] <= 0.0001 and min(info["norm_ess"], info["ess"]) >= 32):
                    break
                x, w, _ = self.panel()
                q, h, v = bank.action(x, model.theta, False)
                wit = self.witness(
                    x, w, q, h, v, tau, lambda a, i: bank.readout(a @ m, i, model.theta, False)
                )
                info.update(rank=wit.rank, gap=float(wit.separation), sign=int(wit.orientation))
                if wit.rank != self.rank or info["sign"] != self.sign:
                    ev["reject"] = "orientation"
                    return None
                if not info["upper"] <= 0.2 * info["gap"]:
                    break
            else:
                ov = self.distance([old, state])[0][1]
                ev["ov"] = ov
                if not ov >= 0.90:
                    ev["reject"] = "overlap"
                    return None
                return state, dict(theta=model.theta.detach(), frame=m, center=e, tau=tau)
        ev["reject"] = "residual or unresolved"
        return None


@torch.no_grad()
def run(dest, n, target, levels, count, seed, attempts):
    if count < 8 or count % 8 or attempts < 1:
        raise ValueError("expected eight equal sample groups and a positive attempt budget")
    dest.mkdir(exist_ok=False)
    start = time.perf_counter()
    trial = Trial(n, target, levels, count, seed)
    meta = dict(
        attempts=attempts,
        job=os.environ["SLURM_JOB_ID"],
        n=n,
        target=target,
        levels=levels,
        count=count,
        seed=seed,
        rank=trial.rank,
        sign=trial.sign,
        initial=trial.initial,
        initial_seconds=time.perf_counter() - start,
    )
    (dest / "config.json").write_text(json.dumps(meta))
    print(meta, flush=True)
    old = trial.start
    dt = 0.125
    records = []
    with (dest / "trial.jsonl").open("x") as out:
        for _ in range(attempts):
            t0 = old[0]
            if t0 == 1 or dt < 1 / 32768:
                break
            end = min(1.0, t0 + dt)
            events = []
            full = trial.advance(old, end, events)
            half = trial.advance(old, (t0 + end) / 2, events) if full is not None else None
            fine = trial.advance(half[0], end, events) if half is not None else None
            dist = ov = None
            if fine is not None and full is not None:
                (dist, _), (_, ov) = trial.distance([fine[0], full[0], old])
            accept = dist is not None and ov is not None and ov >= 0.9 and dist <= 0.01
            row = dict(
                start=t0,
                end=end,
                accept=accept,
                distance=dist,
                ov=ov,
                cursor=trial.cursor,
                events=events,
                elapsed=time.perf_counter() - start,
            )
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(t0, end, accept, events[-1].get("reject"), row["elapsed"], flush=True)
            if accept:
                assert fine is not None and half is not None
                old = fine[0]
                records.extend([half[1], fine[1]])
                torch.save(records, dest / "states.part")
                (dest / "states.part").replace(dest / "states.pt")
                dt = min(dt * 2, 0.125)
            else:
                dt *= 0.5

    files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file()
    }
    (dest / "seal.json").write_text(json.dumps(files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("target", choices=["plus0", "nu1", "nu6a_nu1"])
    p.add_argument("--levels", type=int, default=16)
    p.add_argument("--count", type=int, default=16384)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--attempts", type=int, default=25)
    run(**vars(p.parse_args()))
