"""Small spin-scalar probes generated from current neural prototypes only."""

from __future__ import annotations

import random
from math import sqrt

import torch
from torch import nn


def _tree(row, rng, limit):
    # Singlet-pair the beta slots with distinct alpha slots. All unpaired
    # spins are alpha. Pairing order is independent of the readout fit.
    a = [i for i, v in enumerate(row) if v == 1]
    b = [i for i, v in enumerate(row) if v == 2]
    if len(b) > len(a) or 2 ** len(b) > limit:
        raise ValueError("invalid or excessively large highest-weight probe")
    rng.shuffle(a)
    states = {sum(v << (2 * i) for i, v in enumerate(row)): 1.0}
    for i, j in zip(a, b):
        mask = (3 << (2 * i)) | (3 << (2 * j))
        states.update({k ^ mask: -v for k, v in states.items()})
    return states


def _transfer(states, i, a):
    # E_ai = sum_s c†_{as} c_{is}, interleaved alpha/beta order.
    image = {}
    for spin in (0, 1):
        p, q = 2 * i + spin, 2 * a + spin
        between = (1 << max(p, q)) - (2 << min(p, q))
        mask = (1 << p) | (1 << q)
        for state, value in states.items():
            if state & (1 << p) and not state & (1 << q):
                key = state ^ mask
                sign = -1 if (state & between).bit_count() % 2 else 1
                image[key] = image.get(key, 0.0) + sign * value
    return {k: v for k, v in image.items() if v}


class CoupledHeads(nn.Module):
    """Pair-coupled spin functions and optional spin-free orbital responses.

    Sparse additive discovery probes for the packed spatial-electron case.
    Only the small prototypes are expanded. No sector or H is enumerated.
    """

    keys: torch.Tensor
    values: torch.Tensor
    powers: torch.Tensor

    def __init__(
        self,
        centers,
        *,
        seed,
        transfers: list[tuple[tuple[int, int], ...]] | None = None,
        max_terms=1024,
    ):
        super().__init__()
        if (
            centers.ndim != 2
            or centers.dtype != torch.int64
            or not centers.numel()
            or centers.size(1) > 31
            or not ((centers >= 0) & (centers <= 3)).all()
        ):
            raise ValueError("expected packed electron prototypes")
        if transfers is None:
            transfers = [()] * len(centers)
        rng = random.Random(seed)
        maps = []
        for row, moves in zip(centers.tolist(), transfers, strict=True):
            states = _tree(row, rng, max_terms)
            for i, a in moves:
                if i == a or min(i, a) < 0 or max(i, a) >= len(row):
                    raise ValueError("invalid orbital transfer")
                states = _transfer(states, i, a)
                if not states or len(states) > max_terms:
                    raise ValueError("empty or oversized orbital response")
            norm = sqrt(sum(v * v for v in states.values()))
            maps.append({k: v / norm for k, v in states.items()})
        keys = sorted(set().union(*maps))
        self.register_buffer("keys", torch.tensor(keys, dtype=torch.long))
        self.register_buffer(
            "values",
            torch.tensor([[d.get(k, 0.0) for d in maps] for k in keys], dtype=torch.float64),
        )
        self.register_buffer("powers", 1 << (2 * torch.arange(centers.size(1))))
        self.to(centers.device)

    def forward(self, x):
        if x.dtype != torch.long or x.ndim != 2 or x.size(1) != len(self.powers):
            raise ValueError("invalid ket layout")
        code = (x * self.powers).sum(1)
        i = torch.searchsorted(self.keys, code).clamp_max(len(self.keys) - 1)
        return self.values[i] * (self.keys[i] == code)[:, None]


def response_readout(data, coeff, hidden, diagonal, core, *, mode="damped", width=0.02, rank=None):
    """Fit physical, preconditioned, or diagonal-equation labels before H replay.

    data and hidden share sqrt weights, diagonal is unweighted. Return the
    *bare* new readout. Its final projection must use both measured channels.
    """
    from _st_block import extract, whiten
    from _st_radial import fit_targets, response_labels

    x, hx = data
    spec = extract(x @ coeff, hx @ coeff, required=coeff.size(1))
    c = coeff @ spec.coeff
    e = spec.energy
    r = hx @ c - (x @ c) * e
    s = torch.linalg.svdvals(r)
    k = len(e) if rank is None else rank
    if not 1 <= k <= len(e) or not 0 <= core <= len(x):
        raise ValueError("invalid output rank or core")
    ridge = 1 / (len(x) - core) if core < len(x) else 0.0
    if mode == "diagonal":
        # Solve (D-E_j) M_j ≈ -r_j on projected features. The true action
        # on the resulting kets remains mandatory, even at resonance.
        z = whiten(x, truncate=True)[0]
        q = x @ z
        f = hidden - q @ (q.mH @ hidden)
        readouts = []
        for j in range(len(e)):
            a = (diagonal - e[j])[:, None] * f
            left, v = torch.linalg.qr(
                torch.cat([a, torch.eye(a.size(1), device=a.device, dtype=a.dtype) * width])
            )
            readouts.append(
                torch.linalg.solve_triangular(v, -left[: len(r)].mH @ r[:, j : j + 1], upper=True)
            )
        w = torch.cat(readouts, 1)
    elif mode in ("raw", "damped"):
        target = response_labels(r, e, diagonal if mode == "damped" else None, width)
        target = target / target.norm(dim=0).clamp_min(1e-14)
        _, w, _ = fit_targets(x, hidden, target, rtol=1e-8, core=core, ridge=ridge)
    else:
        raise ValueError("unknown label type")
    if k < len(e):
        v = torch.linalg.svd(r, full_matrices=False).Vh[:k].mH
        w = w @ v
    return w, s
