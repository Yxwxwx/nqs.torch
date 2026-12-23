"""Development transport for the coupled bath. Only the realized readout propagates."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from nqs_torch.estimator._product_guard import _jk
from nqs_torch.gradient._product_fit import retract
from nqs_torch.models.vibronic import Features, Identity, ProductVibronicNQS
from nqs_torch.optimizer._projected_correction import horizontal_witness, signed_step
from nqs_torch.optimizer._transport_metric import MetricBudget, SpeedEstimate, path_response
from nqs_torch.sampler.vibronic import PilotMixture

from .bath_response import BathResponse, _increments, residual_guide
from .path import free_index
from .response_probe import ResponseBank
from .systems import PYRA_BANDS, pyrazine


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
    return readout(b.split(data, s, e), r, data, tau)


def readout(columns, r, data, tau):
    q, h, d, u = columns
    a = r[data[2][0]]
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


class PolePanel:
    """An exact finite core plus an IID tail, in a common local coordinate system.

    The horizontal witness uses a fixed list of protected lower products and
    the first paired responses of these products. The larger search chart
    can vary without changing this diagnostic. Neither projected inertia nor
    singular separation certifies the physical root number.
    """

    def __init__(self, b):
        self.b = b
        sources = b.protected.clone()
        sources[:, b.site] = 0
        sources = torch.unique(sources, dim=0)
        # No dependence on a Hilbert dimension or global occupation code.
        neighbors = _increments(sources, b.site, b.levels)

        def expand(rows, depth):
            count = min(depth, b.levels)
            y = rows.repeat_interleave(count, 0)
            y[:, b.site] = torch.arange(count).repeat(len(rows))
            return y

        first = _increments(b.protected[:2], b.site, b.levels)
        inside, outside = (
            (neighbors, _increments(first, b.site, b.levels))
            if b.enriched
            else (sources, neighbors)
        )
        self.core = torch.unique(
            torch.cat((expand(outside, 6), expand(inside, 2 * len(b.indices)))), dim=0
        )
        self.keys = set(map(tuple, self.core.tolist()))
        # _profiles begins with the unique protected spectator sources.
        first = len(b.protected)
        stride = (b.width - first) // len(b.indices)
        offsets = stride * torch.arange(min(4, len(b.indices)))
        upper = first + offsets[:, None] + torch.arange(len(sources))
        self.guard = torch.cat((torch.arange(1, first), upper.flatten()))

    def merge(self, x, w):
        # w already includes multiplicity and the original number of draws.
        # Hits in the core have zero tail contribution, without resampling.
        keep = torch.tensor([tuple(z) not in self.keys for z in x.tolist()], dtype=torch.bool)
        return torch.cat((self.core, x[keep])), torch.cat((w.new_ones(len(self.core)), w[keep]))

    def inspect(self, x, w, state):
        tau, center, coefficients = state
        data = self.b.prepare(x)
        v, a, d, u = self.b.split(data, tau, center)
        q, h = readout((v, a, d, u), coefficients, data, tau)
        panel = torch.cat((q[:, None], v[:, self.guard]), 1)
        image = torch.cat(
            (h[:, None], a[:, self.guard] + tau * (d[:, self.guard] + u[:, self.guard])), 1
        )
        s, k = moments(panel, image, w)
        wit = horizontal_witness(s, k)
        # Count negative directions as well. Even changes of inertia are
        # invisible to determinant sign alone.
        shifted = 0.5 * (k + k.T) - s * k[0, 0] / s[0, 0]
        horizontal = torch.eye(len(s), dtype=s.dtype)[:, 1:]
        horizontal[0] = -s[0, 1:] / s[0, 0]
        spectrum = torch.linalg.eigvalsh(horizontal.T @ shifted @ horizontal)
        return wit, int((spectrum < 0).sum())


def _metric_cursor(attempt, probe):
    # CPU MT19937 may ignore the high 32 seed bits. Partition the low
    # word instead. The odd panel stride permutes this word bijectively.
    start = (1 << 31) + 12 * attempt + 4 * probe
    if attempt < 0 or not 0 <= probe < 3 or start + 4 >= 1 << 32:
        raise ValueError("metric panel stream exhausted")
    return start


class Trial:
    def __init__(self, n, target, levels, count, seed, *, enriched=False):
        op = pyrazine(n, levels)
        self.seed = seed
        self.count = count
        self.index = free_index(op, target)
        self.b = b = BathResponse(op, self.index, capacity=32768, relaxed=True, enriched=enriched)
        self.probe = PolePanel(b)
        self.cursor = 0
        self.start = (0.0, b.energy, torch.eye(1, b.width, dtype=torch.double).expand(levels, -1))
        x, w = self.coupled(count=count * 2)
        v = b.split(b.prepare(x), 0.0, b.energy)[0]
        s = (v.T * w.square()) @ v
        vals, u = torch.linalg.eigh(s[1:, 1:])
        take = vals > vals[-1] * 1.0e-10
        mat = torch.zeros(b.width, 1 + int(take.sum()), dtype=torch.double)
        mat[0, 0] = 1
        mat[1:, 1:] = u[:, take] * vals[take].rsqrt()
        self.mat = mat
        wit, negative = self.probe.inspect(*self.coupled(), self.start)
        if int(wit.orientation) != (-1) ** self.index or negative != self.index:
            raise ArithmeticError("wrong free orientation")
        self.sign = int(wit.orientation)
        self.rank = wit.rank
        if not self.sign or self.rank != len(self.probe.guard):
            raise ValueError(("unresolved initial chart", self.rank, mat.shape))
        self.initial = self.check(self.start, None)
        if self.initial["norm_ess"] < 32 or self.initial["upper"] > 1.0e-4:
            raise ValueError("anchor")

    def coupled(self, count=None):
        x, w, _ = self.panel(count=count)
        return self.probe.merge(x, w)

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
        x, w = self.coupled()
        data = self.b.prepare(x)
        vec = []
        for st in states:
            q = values(self.b, st, data, st[0])[0] * w
            vec.append(q / q.norm())

        def pair(a, b):
            return float((a - b * (a @ b)).norm()), float((a @ b) ** 2)

        return [pair(vec[0], v) for v in vec[1:]]

    def fit_panel(self):
        x, w = self.coupled()
        return x, -2 * w.log()

    def metric(self, state, cursor):
        """Hold the fitted ket fixed, including the readout on both neighbor rows."""
        saved = self.cursor
        if not 0 <= saved < 1 << 31 or not 1 << 31 <= cursor < (1 << 32) - 4:
            raise ValueError("overlapping or exhausted panel stream")
        self.cursor = cursor
        try:
            return self._measure_metric(state)
        finally:
            self.cursor = saved

    def _measure_metric(self, state):
        tau, center, readout_matrix = state
        x, w = self.coupled()
        data = self.b.prepare(x)
        cols = self.b.split(data, tau, center)
        q, h = readout(cols, readout_matrix, data, tau)
        v, h0, down, up = cols
        # Differentiate H alone. Taking a derivative of the return
        # denominators here would differentiate the ket as well.
        dq = (down * readout_matrix[data[3][0]]).sum(1) + (up * readout_matrix[data[4][0]]).sum(1)
        values = torch.cat((q[:, None], v @ self.mat), 1)
        deriv = torch.cat((dq[:, None], (down + up) @ self.mat), 1)
        action = torch.cat((h[:, None], h0 @ self.mat + tau * deriv[:, 1:]), 1)
        s, k = moments(values, action, w)
        response = path_response(s, k, (values.T * w.square()) @ deriv)
        if response.unresolved:
            return SpeedEstimate(0.0, (), unresolved=True)
        assert response.pencil_rate is not None
        del data, cols, v, h0, down, up, values, action, deriv
        # Only two columns are needed on new rows. Never build a
        # dictionary-sized evaluation Gram for the single response.
        coeff = torch.stack((response.base, response.velocity), 1)
        effective = self.mat @ coeff[1:]
        check = []
        for _ in range(3):
            x, w = self.coupled()
            data = self.b.prepare(x)
            v = self.b.split(data, tau, center)[0]
            q = (v * readout_matrix[data[2][0]]).sum(1)
            y = (q[:, None] * coeff[0] + v @ effective) * w[:, None]
            check.append(float(response.speed_from_columns(y)))
        return SpeedEstimate(
            float(response.speed(s)), tuple(check), pencil_rate=float(response.pencil_rate)
        )

    def predictor(self, old, tau, ev):
        b = self.b
        mat = self.mat
        x, w = self.coupled()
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
            e = ne
            if j == 0:
                q = a @ y
        assert y is not None
        # A clipped first displacement may leave the first Rayleigh estimate
        # far from the second. Rebuild the return denominators at the latest
        # estimate. The neural corrector and approval both use this new frame.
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
            x, w = self.coupled()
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
            if b.enriched:
                # get() returned importance-weighted amplitudes. The pilot
                # table uses the physical amplitude exactly once per row.
                norm = b.ladder(x, *state, tau)[0][torch.arange(len(x)), x[:, b.site]]
                guide = PilotMixture(guide, x, norm.square(), mass=0.20, limit=1024)
            for _ in range(2):
                info = self.check(state, guide)
                r["checks"].append(info)
                if not (info["upper"] <= 0.0001 and min(info["norm_ess"], info["ess"]) >= 32):
                    break
                wit, negative = self.probe.inspect(*self.coupled(), state)
                info.update(inertia=negative)
                info.update(rank=wit.rank, gap=float(wit.separation), sign=int(wit.orientation))
                if negative != self.index or wit.rank != self.rank or info["sign"] != self.sign:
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
def run(dest, n, target, levels, count, seed, attempts, *, enriched=False, metric=False):
    if count < 8 or count % 8 or attempts < 1:
        raise ValueError("expected eight equal sample groups and a positive attempt budget")
    dest.mkdir(exist_ok=False)
    start = time.perf_counter()
    trial = Trial(n, target, levels, count, seed, enriched=enriched)
    meta = dict(
        relaxed=True,
        enriched=enriched,
        guard="pole4",
        predictor_center="last_rayleigh",
        free_index=trial.index,
        core=len(trial.probe.core),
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
    budget = MetricBudget() if metric else None
    if budget:
        meta["metric"] = asdict(budget)
    (dest / "config.json").write_text(json.dumps(meta))
    print(meta, flush=True)
    old = trial.start
    dt = 0.125
    records = []
    with (dest / "trial.jsonl").open("x") as out:
        for attempt in range(attempts):
            t0 = old[0]
            if t0 == 1 or dt < 1 / 32768:
                break
            probes = []

            def measure(state):
                # Reserve nonoverlapping four-panel pilot streams per probe.
                key = _metric_cursor(attempt, len(probes))
                est = trial.metric(state, key)
                probes.append(dict(cursor=key, tau=state[0], **asdict(est)))
                return est

            if budget:
                left = measure(old)
                cap = budget.propose(min(1 - t0, dt), left)
                while dt > cap and dt >= 1 / 32768:
                    dt *= 0.5
                if dt < 1 / 32768:
                    print(
                        json.dumps(
                            dict(
                                start=t0,
                                accept=False,
                                reason="metric unresolved",
                                metric=probes,
                                cursor=trial.cursor,
                                elapsed=time.perf_counter() - start,
                            ),
                            allow_nan=False,
                        ),
                        file=out,
                        flush=True,
                    )
                    break
            end = min(1.0, t0 + dt)
            events = []
            full = trial.advance(old, end, events)
            half = trial.advance(old, (t0 + end) / 2, events) if full is not None else None
            refused = (
                budget is not None
                and half is not None
                and budget.veto(dt, measure(half[0]), remaining=dt / 2)
            )
            fine = trial.advance(half[0], end, events) if half is not None and not refused else None
            refused = refused or (
                budget is not None
                and fine is not None
                and budget.veto(dt, measure(fine[0]), remaining=0.0)
            )
            dist = ov = None
            if fine is not None and full is not None:
                (dist, _), (_, ov) = trial.distance([fine[0], full[0], old])
            accept = (
                not refused and dist is not None and ov is not None and ov >= 0.9 and dist <= 0.01
            )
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
            if budget:
                row.update(metric=probes, metric_veto=refused)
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
    p.add_argument("target", choices=tuple(PYRA_BANDS))
    p.add_argument("--levels", type=int, default=16)
    p.add_argument("--count", type=int, default=16384)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--attempts", type=int, default=25)
    p.add_argument(
        "--enriched",
        action="store_true",
        help="Include passive neighbors and their return profiles",
    )
    p.add_argument(
        "--metric",
        action="store_true",
        help="Limit steps by frozen-chart response and check the realized midpoint and endpoint",
    )
    run(**vars(p.parse_args()))
