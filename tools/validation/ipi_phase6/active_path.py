"""Bounded shifted-surface development path, with independent sampled approvals."""

import argparse
import hashlib
import json
import os
from math import comb
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy.linalg import solve

from nqs_torch.estimator._product_guard import _jk
from nqs_torch.gradient._product_fit import retract
from nqs_torch.models.vibronic import Features, Identity, ProductVibronicNQS
from nqs_torch.optimizer._projected_correction import horizontal_witness, signed_step
from nqs_torch.sampler.vibronic import ProductGuide

from .active_basis import Core
from .systems import pyrazine


class Bank(torch.nn.Module):
    """Evaluate the bounded response on occupation strings, including exterior nodes."""

    f: torch.Tensor
    hidden: torch.Tensor

    def __init__(self, core, f, hidden):
        super().__init__()
        self.states = core.states
        self.register_buffer("f", torch.nn.functional.pad(torch.from_numpy(f), (0, 0, 0, 1)))
        self.register_buffer("hidden", torch.nn.functional.pad(hidden, (0, 0, 0, 1)))

    def forward(self, x):
        ids = torch.tensor([self.states.get(tuple(z), -1) for z in x.tolist()], dtype=torch.long)
        return self.f[ids], self.hidden[ids]


class Panels:
    def __init__(self, core, n: int, seed: int):
        self.core = core
        self.n = n
        self.seed = seed
        self.cursor = 0
        op = core.op
        self.flat = ProductGuide(
            torch.ones(1), torch.ones(1, op.modes, op.levels, dtype=torch.float64), total=op.total
        )
        self.volume = comb(op.modes + op.total, op.total)
        if self.volume <= len(core.states):
            raise ValueError("core must be strictly smaller than the space")
        _, _, y, _ = op.connections(core.x, 1.0)
        ext = {}
        for z in y.tolist():
            key = tuple(z)
            if key not in core.states:
                ext.setdefault(key, len(ext))
        self.boundary = ext
        self.edges = torch.tensor(list(ext))

    def rng(self):
        self.cursor += 1
        return np.random.default_rng([self.seed, self.cursor])

    def moments(self, p, b, h):
        # Exterior bra rows vanish for this finite chart, but not for H psi.
        hit = self.rng().choice(len(p), self.n, p=p)
        ids, c = np.unique(hit, return_counts=True)
        bra = (b[ids] * (c / (self.n * p[ids]))[:, None]).T
        return torch.from_numpy(bra @ b[ids]), torch.from_numpy(bra @ (h[ids] @ b))

    def sample_core(self, p):
        ids, c = np.unique(self.rng().choice(len(p), self.n, p=p), return_counts=True)
        return ids, np.log(p[ids] / c)

    def fit(self, p):
        ids, logp = self.sample_core(p)
        return self.core.x[ids], torch.from_numpy(logp)

    def distance(self, a, b):
        p = 0.5 * (a * a + b * b)
        p /= p.sum()
        ix = self.rng().choice(len(p), self.n, p=p)
        x = a[ix] / np.sqrt(p[ix])
        y = b[ix] / np.sqrt(p[ix])
        x /= np.linalg.norm(x)
        y /= np.linalg.norm(y)
        return float(np.linalg.norm(x - y * (x @ y))), float((x @ y) ** 2)

    def lookup(self, x):
        return np.array([self.core.states.get(tuple(z), -1) for z in x.tolist()], dtype=np.int64)

    def draw(self, y, t, p, pilot=None):
        rng = self.rng()
        n = self.n
        a = rng.choice(len(p), n, p=p)
        rows = self.core.x[torch.from_numpy(a)].clone()
        u = rng.random(n)
        edge = (u >= 0.7) & (u < 0.9)
        rows[edge] = self.edges[rng.integers(len(self.edges), size=int(edge.sum()))]
        gen = torch.Generator().manual_seed(self.seed + 1000003 * self.cursor)
        rows[u >= 0.9] = self.flat.draw(int((u >= 0.9).sum()), gen)
        if pilot:
            keys = list(pilot)
            b = rng.random(n) < 0.5
            rows[b] = torch.tensor(keys)[
                rng.choice(len(keys), size=int(b.sum()), p=list(pilot.values()))
            ]
        uniq, ix = torch.unique(rows, dim=0, return_inverse=True)
        idx = self.lookup(uniq)
        prob = np.where(idx >= 0, 0.7 * p[idx], 0.0) + 0.1 / self.volume
        keys = list(map(tuple, uniq.tolist()))
        prob += np.array([(0.2 / len(self.edges) if z in self.boundary else 0.0) for z in keys])
        if pilot:
            prob = 0.5 * (prob + np.array([pilot.get(z, 0.0) for z in keys]))
        a, offs, ket, h = self.core.op.connections(uniq, t)
        vals = torch.from_numpy(np.append(y, 0.0))
        q = vals[idx]
        action = a * q
        owner = torch.repeat_interleave(torch.arange(len(q)), offs.diff())
        action.index_add_(0, owner, h * vals[self.lookup(ket)])
        w = torch.from_numpy(prob).rsqrt()
        return (q * w)[ix], (action * w)[ix], keys, ix

    def guide(self, y, t, p):
        q, h, keys, ix = self.draw(y, t, p)
        e = float((q @ h) / (q @ q))
        mass = torch.zeros(len(keys), dtype=q.dtype).index_add_(0, ix, (h - e * q) ** 2)
        if not mass.sum() > 0:
            return {}
        vals, ids = mass.topk(min(len(mass), 256))
        return dict(zip((keys[i] for i in ids.tolist()), (vals / vals.sum()).tolist(), strict=True))

    def test(self, y, t, p, guide):
        q, h, _, _ = self.draw(y, t, p, guide)
        e, se = _jk(q * h, q.square(), 8)
        q, h, _, _ = self.draw(y, t, p, guide)
        mass = (h - e * q) ** 2
        r, err = _jk(mass, q.square(), 8)
        return dict(
            energy=float(e),
            se=float(se),
            rho=float(r.sqrt()),
            upper=float((r + 3 * err).sqrt()),
            ess=float(mass.sum().square() / mass.square().sum().clamp_min(1.0e-60)),
            norm_ess=float(q.square().sum().square() / q.pow(4).sum()),
            nodes=int((q == 0).sum()),
            node_rho2=float(mass[q == 0].sum() / q.square().sum()),
        )


def orient(b, z):
    unit = z / np.linalg.norm(z)
    v = unit.copy()
    v[0] += np.copysign(1.0, v[0])
    v /= np.linalg.norm(v)
    bank = b - 2 * np.outer(b @ v, v)
    bank[:, 0] = b @ unit
    return bank


class Trial:
    def __init__(self, op, target, budget, n, seed, *, selected=None, linear=False):
        self.linear = linear
        self.core = c = Core(op, target, budget, selected=selected)
        self.panels = Panels(c, n, seed)
        self.start = np.zeros(len(c.x))
        self.start[c.seeds[c.anchor]] = 1.0
        frame = c.frame(c.e0)
        self.rank = frame.shape[1]
        self.features = Features(op.modes, self.rank - 1, torch.Generator().manual_seed(seed))(
            c.x.double()
        )
        p = self.law(frame, self.start)
        witness = horizontal_witness(*self.panels.moments(p, frame, c.op0))
        if witness.rank != self.rank - 1 or witness.orientation == 0:
            raise ArithmeticError("anchor rank")
        self.sign = int(witness.orientation)
        self.initial = self.panels.test(self.start, 0.0, p, None)
        if self.initial["upper"] > 1.0e-4 or self.initial["norm_ess"] < 32:
            raise ArithmeticError("anchor residual")

    def law(self, b, q):
        return 0.55 * np.sum(b * b, axis=1) / b.shape[1] + 0.45 * q * q / (q @ q)

    def advance(self, t, q, events):
        c = self.core
        panels = self.panels
        h = c.op0 + t * c.v
        p = 0.5 * q * q / (q @ q) + 0.5 / len(q)
        r, hr, _, _ = panels.draw(q, t, p)
        center = float((r @ hr) / (r @ r))
        event: dict[str, Any] = dict(tau=t, center=center, steps=[], cursor=panels.cursor)
        events.append(event)
        b = c.frame(center)
        if b.shape[1] != self.rank:
            event["reject"] = "frame rank"
            return None
        p = self.law(b, q)
        idx, logp = panels.sample_core(p)
        lhs = b[idx].T * np.exp(-logp)
        z = solve(lhs @ b[idx], lhs @ q[idx], assume_a="pos")
        bank = orient(b, z)
        model = ProductVibronicNQS(
            Identity(self.rank - 1),
            Bank(c, bank, self.features),
            0,
            self.rank,
            anchor_tangent=True,
            linear=self.linear,
        )
        y = bank[:, 0]
        for _ in range(12):
            p = self.law(bank, y)
            chart = model.chart()
            design = chart(c.x).numpy()
            step = signed_step(*panels.moments(p, design, h))
            fit, size = retract(model, chart, step.target(), panels.fit(p), panels.fit(p))
            item: dict[str, Any] = dict(
                fit=fit,
                size=size,
                skew=float(step.skew),
                negative=int((step.spectrum < 0).sum()),
                checks=[],
            )
            event["steps"].append(item)
            if not fit <= 0.1:
                event["reject"] = "fit"
                return None
            y = model.amplitude(c.x).numpy()
            y /= np.linalg.norm(y)
            p = self.law(bank, y)
            guide = panels.guide(y, t, p)
            for _test in range(2):
                info = panels.test(y, t, p, guide)
                item["checks"].append(info)
                if info["upper"] > 1.0e-4 or min(info["ess"], info["norm_ess"]) < 32:
                    break
                design = bank.copy()
                design[:, 0] = y
                wit = horizontal_witness(*panels.moments(p, design, h))
                info.update(sign=int(wit.orientation), gap=float(wit.separation), rank=wit.rank)
                if wit.rank != self.rank - 1 or info["sign"] != self.sign:
                    event["reject"] = "orientation"
                    return None
                if info["upper"] > 0.2 * info["gap"]:
                    break
            else:
                _, ov = panels.distance(q, y)
                event["overlap"] = ov
                if ov >= 0.9:
                    event["theta"] = model.theta.tolist()
                    event["anchor"] = z.tolist()
                    return y
                event["reject"] = "overlap"
                return None
        event["reject"] = "residual or unresolved"
        return None


@torch.no_grad()
def run(dest, target, selected=None, *, budget=2048, seed=104109, linear=False):
    dest.mkdir(exist_ok=False)
    start = perf_counter()
    trial = Trial(
        pyrazine(4, 17, shifted=True), target, budget, 8192, seed, selected=selected, linear=linear
    )
    q = trial.start
    records = [(0.0, q)]
    f = dest / "trial.jsonl"
    t = 0.0
    dt = 1 / 32
    with f.open("x") as fp:
        for i in range(180):
            if dt < 1 / 32768 or t == 1.0:
                break
            end = min(1.0, t + dt)
            mid = (t + end) * 0.5
            events = []
            full = trial.advance(end, q, events)
            half = trial.advance(mid, q, events) if full is not None else None
            fine = trial.advance(end, half, events) if half is not None else None
            distance = trial.panels.distance(full, fine)[0] if fine is not None else None
            ov = trial.panels.distance(q, fine)[1] if fine is not None else None
            accepted = distance is not None and ov is not None and distance <= 0.01 and ov >= 0.9
            row = dict(
                target=target,
                budget=budget,
                seed=seed,
                linear=linear,
                job=os.environ["SLURM_JOB_ID"],
                attempt=i + 1,
                start=t,
                end=end,
                events=events,
                accepted=accepted,
                distance=distance,
                ov=ov,
                cursor=trial.panels.cursor,
                elapsed=perf_counter() - start,
            )
            print(json.dumps(row, allow_nan=False), file=fp, flush=True)
            print(i + 1, t, end, accepted, events[-1].get("reject"), row["elapsed"], flush=True)
            if accepted:
                assert half is not None and fine is not None
                q = fine
                t = end
                records.extend([(mid, half), (end, q)])
                dt = min(dt * 2, 0.125)
            else:
                dt /= 2
    np.savez(
        dest / "path.npz",
        x=trial.core.x.numpy(),
        t=np.array([t for t, z in records]),
        q=np.array([z for t, z in records]),
    )
    receipt = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (f, dest / "path.npz")}
    (dest / "seal.json").write_text(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("target", type=int)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=104109)
    parser.add_argument("--linear", action="store_true")
    run(**vars(parser.parse_args()))
