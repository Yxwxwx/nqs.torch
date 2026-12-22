"""Bounded, row-addressed oscillator response probes in the bare first surface basis."""

from heapq import heappop, heappush
from math import comb, sqrt

import numpy as np
import torch
from scipy.linalg import svd
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import splu

from nqs_torch.models.vibronic import low_products


class Core:
    """A restricted free response generator. Exterior rows still enter validation."""

    def __init__(self, op, target, budget, *, selected=None):
        if op.linear[0].any() or op.slope.any() or op.total is None or not op.zero_point:
            raise ValueError(
                "expected a shifted reference with a total cutoff and zero-point energy"
            )
        if not 24 <= budget < comb(op.total + op.modes, op.modes):
            raise ValueError("support budget must fit the sources and exclude full enumeration")
        self.op = op
        eig = torch.linalg.eigvalsh(op.local_matrices())
        roots = [
            (e, x)
            for e, x in low_products(eig, op.offset, op.parity, 64)
            if op.surface(torch.tensor([x])).item() == 0 and sum(x) <= op.total
        ]
        if len(roots) < 24 or not 0 <= target < len(roots):
            raise ValueError("insufficient free products for this target")
        self.e0, self.label = roots[target]
        if op.offset[1] + eig[1, :, 0].sum() <= self.e0:
            raise ValueError("Unresolved upper threshold")
        seeds = [z for _, z in sorted(roots, key=lambda k: abs(k[0] - self.e0))[:24]]
        self.anchor = seeds.index(self.label)
        # Rank local strings by incoming amplitudes from both ladder directions.
        q = []
        states = {}
        score = dict.fromkeys(seeds, 1.0)
        for z in seeds:
            heappush(q, (-1.0, z))
        freq = op.omega.tolist()
        offset = op.offset.tolist()
        active = op.parity.tolist()
        coupling = (op.flip + op.linear).abs().tolist()
        while selected is None and len(states) < budget and q:
            neg, z = heappop(q)
            if z in states:
                continue
            states[z] = len(states)
            side = 1 - sum(a for a, f in zip(z, active) if f) % 2

            for i, k in enumerate(z):
                if coupling[side][i] == 0:
                    continue
                for delta in (-1, 1):
                    if k + delta < 0 or sum(z) + delta > op.total:
                        continue
                    y = z[:i] + (k + delta,) + z[i + 1 :]
                    if y in states:
                        continue
                    e = offset[side ^ int(active[i])] + sum((m + 0.5) * w for m, w in zip(y, freq))
                    score[y] = min(
                        0.99,
                        score.get(y, 0.0)
                        - neg
                        * coupling[side][i]
                        * sqrt((k + int(delta > 0)) / 2)
                        / max(abs(e - self.e0), min(freq)),
                    )
                    heappush(q, (-score[y], y))
        if selected is not None:
            states = {tuple(z): i for i, z in enumerate(selected.tolist())}
            if (
                len(states) != budget
                or selected.shape != (budget, op.modes)
                or selected.dtype != torch.long
                or (selected < 0).any()
                or (selected.sum(1) > op.total).any()
                or not set(seeds).issubset(states)
            ):
                raise ValueError("invalid selected response set")
        if len(states) < budget:
            raise ValueError("insufficient connected configurations for the requested budget")
        self.states = states
        self.x = torch.tensor(list(states))
        self.seeds = np.array([states[z] for z in seeds])
        self.lower = op.surface(self.x).numpy() == 0
        self.op0 = self.action(0.0)
        self.v = self.action(1.0) - self.op0

    def action(self, tau):
        a, offs, y, h = self.op.connections(self.x, tau)
        col = np.array([self.states.get(tuple(z), -1) for z in y.tolist()])
        rows = np.repeat(np.arange(len(a)), np.diff(offs.numpy()))
        ok = col >= 0
        return csr_matrix(
            diags(a.numpy())
            + csr_matrix((h.numpy()[ok], (rows[ok], col[ok])), shape=(len(a), len(a)))
        )

    def frame(self, e, order=11):
        low = self.lower
        high = ~low
        factor = splu((self.op0[high][:, high] - eye(sum(high)) * e).tocsc())
        rhs = np.zeros((len(low), len(self.seeds)))
        rhs[self.seeds, np.arange(len(self.seeds))] = 1
        q = rhs
        for _ in range(order):
            w = self.v @ rhs
            w[high] = factor.solve(w[high])
            delta = self.op0.diagonal()[low] - e
            w[low] /= np.where(abs(delta) < 1.0e-12, np.inf, delta)[:, None]
            w[self.seeds] = 0
            for _ in range(2):
                w -= q @ (q.T @ w)
            u, s, _ = svd(w, full_matrices=False)
            rhs = u[:, s > s[0] * 1e-10]
            if not rhs.shape[1]:
                break
            q = np.hstack((q, rhs))
        return q
