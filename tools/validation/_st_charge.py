"""Spin-independent orbital energy scales for C1 spatial s8 neural features."""

from __future__ import annotations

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

    def __call__(self, x):
        n = occupations(x).double()
        u = (n == 1).double()
        count = u.sum(1)
        ss = self.ms2 * (self.ms2 + 2) * 0.25
        delta = (ss - 0.75 * count) / (0.5 * count * (count - 1)).clamp_min(1)
        return (
            self.offset
            + n @ self.one
            + 0.5 * ((n @ self.two) * n).sum(1)
            - 0.5 * delta * ((u @ self.exchange) * u).sum(1)
        )

    def descend(self, x, *, paired=False):
        """Local orbital substitutions minimize an initialization cost, with no H diagonalization."""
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
            val = self(cand)
            new = cand[val.argmin()].view_as(x)
            if torch.equal(new, x):
                return x
            x = new
        return x
