"""Joint parity sector, implicit oscillator rows and node-safe signed embeddings."""

from math import prod
from typing import Literal, overload

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn

from .common import SPEC, Record, measure, reference, solve

CFG = SPEC["bedt"]


class Anchored(nn.Module):
    anchor: torch.Tensor
    initial: torch.Tensor
    neighbors: torch.Tensor
    offset: torch.Tensor

    def __init__(self, sizes, width, seed, anchor, decay):
        super().__init__()
        neighbors = []
        for j, size in enumerate(sizes):
            for step in [-1, 1]:
                trial = list(anchor)
                trial[j] += step
                if 0 <= trial[j] < size:
                    neighbors.append(trial)
        rng = np.random.default_rng(seed)
        initial = np.r_[
            np.zeros(len(neighbors)),
            rng.normal(size=width) / np.sqrt(width),
            rng.normal(size=sum(sizes) * width) / np.sqrt(len(sizes)),
        ]
        self.theta = nn.Parameter(torch.from_numpy(initial))
        self.register_buffer("initial", self.theta.detach().clone())
        self.register_buffer("anchor", torch.tensor(anchor))
        self.register_buffer("neighbors", torch.tensor(neighbors))
        self.register_buffer("offset", torch.tensor(np.cumsum([0, *sizes[:-1]])))
        self.decay, self.width = decay, width

    @overload
    def raw(self, x, p, jac: Literal[False] = False) -> torch.Tensor: ...
    @overload
    def raw(self, x, p, jac: Literal[True]) -> tuple[torch.Tensor, torch.Tensor]: ...
    def raw(self, x, p, jac=False):
        count = len(self.neighbors)
        a, y, emb = (
            p[:count],
            p[count : count + self.width],
            p[count + self.width :].view(-1, self.width),
        )
        ids = x + self.offset
        h = emb[ids].sum(1).tanh()
        c = (x[:, None] == self.neighbors).all(-1).double()
        w = (-self.decay * torch.lgamma(x.double() + 1).sum(1)).exp()
        v = c @ a + w * (h @ y)
        if not jac:
            return v
        one = (ids[..., None] == torch.arange(len(emb), device=x.device)).any(1)
        grad = (one[:, :, None] * ((1 - h * h) * y)[:, None, :]).flatten(1)
        return v, torch.cat([c, w[:, None] * torch.cat([h, grad], 1)], 1)

    def amplitude(self, x, *, log_scale=0.0):
        q = (x == self.anchor).all(1).double() + (
            self.raw(x, self.theta) - self.raw(x, self.initial)
        )
        return q * torch.exp(-torch.as_tensor(log_scale, device=x.device, dtype=q.dtype))

    def forward(self, x):
        return self.amplitude(x).to(torch.complex128).log()

    @overload
    def evaluate(self, x, p, jac: Literal[False] = False) -> np.ndarray: ...
    @overload
    def evaluate(self, x, p, jac: Literal[True]) -> tuple[np.ndarray, np.ndarray]: ...
    @torch.no_grad()
    def evaluate(self, x, p, jac=False):
        v = self.raw(x, torch.as_tensor(p), jac)
        base = (x == self.anchor).all(1).double() - self.raw(x, self.initial)
        if jac:
            return (v[0] + base).numpy(), v[1].numpy()
        return (v + base).numpy()


def draw(dims, cut, tail, rng):
    if not tail:
        return np.arange(prod(dims)), np.ones(prod(dims))

    def lower(prefix, rem):
        i = len(prefix)
        if i == len(dims):
            yield prefix
        else:
            for j in range(min(dims[i], rem + 1)):
                yield from lower((*prefix, j), rem - j)

    core = np.asarray(np.ravel_multi_index(np.array(list(lower((), cut))).T, dims))
    rest = prod(dims) - len(core)
    # Sample ranks in the complement. Skip excluded indices without listing the tail.
    ranks = rng.choice(rest, tail, replace=False)
    ids = ranks + np.searchsorted(core - np.arange(len(core)), ranks, side="right")
    return np.r_[core, ids], np.r_[np.ones(len(core)), np.full(tail, rest / tail)]


class Panel:
    def __init__(self, dims, params, sector, tau, hop, ids, weights):
        self.ids = ids
        self.w = np.sqrt(weights)
        occ = np.array(np.unravel_index(ids, dims)).T
        omega, g = params
        diag = occ @ omega - sector * hop * (-1) ** occ.sum(1)
        row, cols, val = [np.arange(len(ids))], [ids], [diag]
        for j, size in enumerate(dims):
            for step in (-1, 1):
                r = np.flatnonzero((occ[:, j] + step >= 0) & (occ[:, j] + step < size))
                row.append(r)
                cols.append(ids[r] + step * prod(dims[j + 1 :]))
                val.append(tau * g[j] * np.sqrt((occ[r, j] + int(step > 0)) / 2))
        union, inv = np.unique(np.concatenate(cols), return_inverse=True)
        self.pos = inv[: len(ids)]
        self.x = torch.from_numpy(np.array(np.unravel_index(union, dims)).T)
        self.h = csr_matrix(
            (np.concatenate(val), (np.concatenate(row), inv)), shape=(len(ids), len(union))
        )
        self.calls = 0
        self.jcalls = 0

    @overload
    def state(self, model, p, jac: Literal[False] = False) -> tuple[np.ndarray, float]: ...
    @overload
    def state(self, model, p, jac: Literal[True]) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def state(self, model, p, jac=False):
        self.calls += 1
        values = model.evaluate(self.x, p, jac)
        psi = values[0] if jac else values
        z = np.linalg.norm(self.w * psi[self.pos])
        q = self.w * psi[self.pos] / z
        hq = self.w * (self.h @ psi) / z
        e = q @ hq
        r = hq - e * q
        if not jac:
            return q, np.linalg.norm(r)
        self.jcalls += 1
        g = values[1] / z
        j = g - np.outer(psi / z, q @ (self.w[:, None] * g[self.pos]))
        t = self.w[:, None] * j[self.pos]
        b = self.w[:, None] * (self.h @ j) - e * t
        return t, b, r


def train(folder, seed, arm, mode, sign, start):
    rec = Record(
        folder, "bedt", seed, mode + "_" + arm, "gs" if sign == 1 else "ir" if start else "bright"
    )
    single = len(mode) == 1
    dims = (CFG["levels"],) * len(mode)
    params = np.array([reference("bedt").MODES[m] for m in mode]).T
    cut = 16 if single else 12 if arm == "small" else 21
    tail = 0 if arm == "full" else 3 if single else 64
    t0 = 0.30 if single or arm == "fixed" else 0.37
    anchor = [start] + [0] * (len(mode) - 1)
    model = Anchored(dims, 3 if single else 10, seed, anchor, 0.36 if single else 0.37)
    p = model.theta.detach().numpy().copy()
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, sign + 1, start]).spawn(3)
    ]
    calls = d_calls = 0
    for j in range(1, CFG["segments"] + 1):
        tau = j / CFG["segments"]
        hop = t0 + tau * (0.30 - t0)
        for i in range(CFG["inner"]):
            panels = [
                Panel(dims, params, sign, tau, hop, *draw(dims, cut, tail, rng)) for rng in streams
            ]
            fit, trial, hold = panels
            t, b, r = fit.state(model, p, True)
            q, base = trial.state(model, p)
            qh, ref = hold.state(model, p)
            if max(base, ref, np.linalg.norm(r)) < 1e-10:
                calls += 3
                d_calls += 1
                break
            d, info = solve(t, b, r, 1e-7 if single else 1e-6, not tail)
            alpha = min(1.0, 0.4 / max(info["displacement"], 1e-15))
            tests = []
            for _ in range(CFG["backtracks"]):
                qc, new = trial.state(model, p + alpha * d)
                tests.append([alpha, new, (qc @ q) ** 2])
                if new < base and (qc @ q) ** 2 >= 0.9:
                    break
                alpha /= 2
            else:
                alpha = 0.0
            # Veto only once. The independent defect is not used for selection.
            qc, new = hold.state(model, p + alpha * d)
            accepted = bool(alpha and new < ref and (qc @ qh) ** 2 >= 0.9)
            th, bh, rh = hold.state(model, p, True)
            u = th @ d
            y = bh @ d
            independent = np.linalg.norm(th.T @ (rh + y))
            rec.snapshot(step_p=p, step_d=d, panels=[z.ids for z in panels], step_tau=tau)
            rec.log(
                tau=tau,
                it=i,
                **info,
                accepted=accepted,
                alpha=alpha,
                tests=tests,
                pre=ref,
                post=new,
                overlap=(qc @ qh) ** 2,
                derivative=2 * rh @ y,
                independent_absolute_defect=independent,
                linear_motion=np.linalg.norm(u),
                fit_rows=len(fit.ids),
                kets=len(fit.x),
                ess=sum(fit.w**2) ** 2 / sum(fit.w**4),
                edges=fit.h.nnz - len(fit.ids),
                actions=sum(z.calls for z in panels),
                hj_rows=sum(z.jcalls * len(z.x) for z in panels),
            )
            calls += sum(z.calls for z in panels)
            d_calls += sum(z.jcalls for z in panels)
            if not accepted:
                break
            p = p + alpha * d
        rec.snapshot(parameters=p, tau=tau, hop=hop)
    # Measurement-only enumeration after the last fit. Never used for proposal or veto.
    for tau, hop, point in zip(
        rec.arrays["tau"], rec.arrays["hop"], rec.arrays["parameters"], strict=True
    ):
        rows = draw(dims, 0, 0, None)
        cur = Panel(dims, params, sign, tau, hop, *rows)
        end = Panel(dims, params, sign, 1.0, 0.30, *rows)
        q = model.evaluate(cur.x, point)
        q /= np.linalg.norm(q)
        rec.snapshot(q=q)
        rec.log(tau=tau, current=measure(q, cur.h @ q), physical=measure(q, end.h @ q))
    if calls > CFG["max_action_panels"]:
        raise RuntimeError("action cap exceeded")
    rec.finish(
        1.0,
        mode=mode,
        sign=sign,
        start=start,
        t0=t0,
        cut=cut,
        tail=tail,
        params=len(p),
        h_actions=calls,
        hj_actions=d_calls,
        offline_actions=2 * CFG["segments"],
    )


def suite(folder, seed):
    for mode in CFG["modes"]:
        for arm in CFG["arms"] if mode == "39" else CFG["arms"][:2]:
            for sign, start in [(1, 0), (-1, 0)] + ([(-1, 1)] if mode != "39" else []):
                train(folder, seed, arm, mode, sign, start)
