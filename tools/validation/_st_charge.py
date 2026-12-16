"""Spin-independent orbital energy scales for C1 spatial s8 neural features."""

from __future__ import annotations

import math
from itertools import combinations

import torch
from _st_radial import occupations


class ChargeEnergy:
    """Trace-averaged diagonal within a spatial occupation at fixed total spin.

    For two singly occupied sites the exchange operator is 1/2 + 2 s_i.s_j.
    Its spin-averaged value follows by expanding total S^2. Closed shells
    exchange with either spin. No CI coefficients or excitation labels enter.
    """

    def __init__(self, h1, g8, offset, ms2):
        def pair(i, j):
            hi, lo = torch.maximum(i, j), torch.minimum(i, j)
            return hi * (hi + 1) // 2 + lo

        i = torch.arange(len(h1), device=h1.device)
        ij = pair(i[:, None], i[None, :])
        d = ij.diagonal()
        j = g8[pair(d[:, None], d[None, :])]
        k = g8[pair(ij, ij)]
        self.one = h1.diagonal() - 0.5 * j.diagonal()
        self.exchange = k.fill_diagonal_(0)
        self.two = j - 0.5 * self.exchange
        self.offset = offset
        self.ms2 = ms2

    def _direct(self, n):
        return self.offset + n @ self.one + 0.5 * ((n @ self.two) * n).sum(1)

    def __call__(self, x):
        n = occupations(x).double()
        u = (n == 1).double()
        count = u.sum(1)
        ss = self.ms2 * (self.ms2 + 2) * 0.25
        delta = (ss - 0.75 * count) / (0.5 * count * (count - 1)).clamp_min(1)
        return self._direct(n) - 0.5 * delta * ((u @ self.exchange) * u).sum(1)

    def projected(self, x):
        """Energy of each highest-weight projected spin prototype at fixed charge.

        Exchanging two like spins leaves the prototype unchanged. For unlike
        spins, the ratio of the one-swap to diagonal projector elements is
        -1/n_alpha, counting only open shells. The direct term already includes
        half of each exchange integral. This score selects initial features,
        never a spin-dependent preconditioner on the evaluated kets.
        """
        n = occupations(x).double()
        u = (n == 1).double()
        sign = (x == 1).double() - (x == 2).double()
        alpha = (x == 1).sum(1).double().clamp_min(1)
        all_pairs = ((u @ self.exchange) * u).sum(1)
        signed = ((sign @ self.exchange) * sign).sum(1)
        return self._direct(n) + 0.25 * ((all_pairs - signed) / alpha - signed)

    def descend(self, x, *, paired=False, projected=False):
        """Return one low-cost prototype from one or more starting rows."""
        if x.ndim != 2 or not len(x):
            raise ValueError("expected one or more starting configurations")
        if projected and paired:
            raise ValueError("choose paired or spin-projected descent")
        for _ in range(x.shape[1] * 2):
            items = [x]
            for bit in (1, 2, 3):
                if bit == 3:
                    left, right = x == 3, x == 0
                else:
                    left = (x & bit) != 0
                    right = ~left
                a, b, c = torch.where(left[:, :, None] & right[:, None, :])
                y = x[a]
                ids = torch.arange(len(y), device=x.device)
                y[ids, b] ^= bit
                y[ids, c] ^= bit
                items.append(y)
            cand = torch.cat(items)
            if paired:
                cand = cand[((cand == 1) | (cand == 2)).sum(1) == self.ms2]
            if projected:
                # Include pure spin exchanges, which a charge-only search cannot see.
                a, b, c = torch.where((x == 1)[:, :, None] & (x == 2)[:, None, :])
                y = x[a]
                ids = torch.arange(len(y), device=x.device)
                y[ids, b], y[ids, c] = 2, 1
                cand = torch.cat((cand, y))
            val = self.projected(cand) if projected else self(cand)
            new = cand[val.argmin()].unsqueeze(0)
            if torch.equal(new, x):
                return x
            x = new
        return x


def spin_closed_core(rows, priority, limit, ms2, *, required=None):
    """Budgeted deterministic quadrature for a fixed-Ms, C1 spatial sector.

    Include all spin assignments of required prototypes first. Rank a bounded
    shortlist of optional prototypes by priority and skip groups that do not
    fit. The remaining sector must still be sampled by the calling guide.
    """
    if rows.ndim != 2 or rows.dtype != torch.long or priority.shape != (len(rows),):
        raise ValueError("expected integer configurations and one priority per row")
    if limit < 1 or ms2 < 0 or not torch.isfinite(priority).all():
        raise ValueError("invalid spin closure budget or priorities")
    if required is None:
        required = rows[:0]
    if required.dtype != rows.dtype or required.shape[1:] != rows.shape[1:]:
        raise ValueError("invalid required spin prototypes")
    indices = priority.topk(min(4 * limit, len(rows))).indices
    candidates = torch.cat((required, rows[indices])).cpu()
    if not (((candidates == 1).sum(1) - (candidates == 2).sum(1)) == ms2).all():
        raise ValueError("inconsistent spin sector")
    seen = set()
    result = []
    for i, pattern in enumerate(occupations(candidates).tolist()):
        key = tuple(pattern)
        if key in seen:
            continue
        seen.add(key)
        single = [j for j, count in enumerate(pattern) if count == 1]
        beta = (len(single) - ms2) // 2
        if math.comb(len(single), beta) > limit - len(result):
            if i < len(required):
                raise ValueError("required spin groups exceed deterministic budget")
            continue
        base = [3 if n == 2 else n for n in pattern]
        for indices_beta in combinations(single, beta):
            x = base.copy()
            for j in indices_beta:
                x[j] = 2
            result.append(x)
        if len(result) == limit and i + 1 >= len(required):
            break
    if not result:
        raise ValueError("no spin group fits in the deterministic budget")
    return rows.new_tensor(result)


def spin_group_priority(rows, mass, ms2):
    """Rank spatial patterns by total pilot mass per required spin assignment.

    The cost counts the entire spin orbit, including spin rows absent from
    the one-hop shell. Packed charge keys avoid a sort per orbital, without
    assuming that the ternary charge code fits into a single int64.
    """
    if rows.ndim != 2 or rows.dtype != torch.long or mass.shape != (len(rows),):
        raise ValueError("expected integer rows and matching masses")
    if not len(rows) or ms2 < 0 or not (torch.isfinite(mass) & (mass >= 0)).all():
        raise ValueError("invalid spin projection or masses")
    length = rows.shape[1]
    order = torch.arange(len(rows), device=rows.device)
    start = torch.zeros_like(order, dtype=torch.bool)
    start[0] = True
    # Sort stably by successive 31-orbital limbs. Compare keys only in
    # final order to capture boundaries of the full multi-limb key.
    keys = []
    for block in rows.split(31, dim=1):
        n = block.shape[1]
        bits = 1 << torch.arange(n, device=rows.device)
        key = ((block != 0) * bits).sum(1) | (((block == 3) * bits).sum(1) << n)
        order = order[key[order].argsort(stable=True)]
        keys.append(key)
    for key in keys:
        ordered = key[order]
        start[1:] |= ordered[1:] != ordered[:-1]
    ids = torch.where(start)[0]
    counts = ids.diff(append=ids.new_tensor([len(rows)]))
    group = torch.segment_reduce(mass[order], "sum", lengths=counts)
    prototypes = rows[order[ids]]
    singles = ((prototypes == 1) | (prototypes == 2)).sum(1)
    sizes = mass.new_tensor([math.comb(i, max(0, (i - ms2) // 2)) for i in range(length + 1)])
    return prototypes, group / sizes[singles]
