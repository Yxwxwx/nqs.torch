"""Hermitian cross-stratum control for physical Rayleigh matrices on frozen rows."""

from __future__ import annotations

from math import prod

import torch
from _st_block import herm
from _st_strata import CoreBatch


class CoreCoupling:
    """Use the known core-to-exterior term instead of estimating its adjoint.

    X and F = H X are the original unweighted columns on deterministic rows C.
    Let K = H P_C X. By Hermiticity, X_C† (F_C - K_C) is the adjoint
    of the exterior sum of X_i† K_i. Replace the latter by the former
    inside the Hermitian part of X† H X. This removes fluctuations from
    the cross term, but can also remove useful covariance. Compare with the
    original matrix on independent samples. Never use K as a physical action
    in a residual, a shifted loss, or a node contribution.

    Requires a fixed Hermitian bra-row operator and one immutable neural bank.
    The return value is conditional on the supplied quadrature. A negative
    eigenvalue on sampled rows is not a certificate.
    """

    @torch.no_grad()
    def __init__(self, h, rows, data, *, tile=128):
        if (
            rows.ndim != 2
            or rows.dtype != torch.long
            or not len(rows)
            or data.ndim != 3
            or data.shape[:2] != (2, len(rows))
            or not data.shape[2]
            or data.dtype not in (torch.float64, torch.complex128)
            or data.device != rows.device
            or not torch.isfinite(data).all()
            or tile < 1
        ):
            raise ValueError("expected unit-weight deterministic rows and two finite channels")
        h.space.check(rows)
        self.h = h
        self.tile = tile
        self.rows = rows.clone()
        self.data = data.clone()
        dims = h.space.dims
        self.strides = (
            rows.new_tensor([prod(dims[:i]) for i in range(len(dims))])
            if prod(dims) < 2**63
            else None
        )
        self.keys, self.order = self._keys(rows).sort()
        if (self.keys[1:] == self.keys[:-1]).any():
            raise ValueError("duplicate deterministic rows")
        x, hx = self.data
        self.cross = herm(x.mH @ (hx - self._action(rows)))

    def _keys(self, rows):
        if self.strides is None:
            return self.h.space.index.rank(rows)
        return (rows * self.strides).sum(1)

    def _lookup(self, rows):
        keys = self._keys(rows)
        loc = torch.searchsorted(self.keys, keys).clamp_max(len(self.keys) - 1)
        return loc, self.keys[loc] == keys

    def _action(self, rows):
        # Restrict the ket, never the bra. Do not allocate a ket-by-bank
        # matrix for millions of neighbors whose projected amplitude is zero.
        result = []
        x = self.data[0]
        for block in rows.split(self.tile):
            diag, offsets, dst, values = self.h.connections(block)
            pos, inside = self._lookup(block)
            value = x[self.order[pos]] * (diag * inside)[:, None]
            loc, valid = self._lookup(dst)
            bra = torch.arange(len(block), device=rows.device).repeat_interleave(
                offsets.diff(), output_size=len(dst)
            )
            i, j, a = bra[valid], self.order[loc[valid]], values[valid]
            for start in range(0, len(i), 16384):
                sl = slice(start, start + 16384)
                value.index_add_(0, i[sl], a[sl, None] * x[j[sl]])
            result.append(value)
        return torch.cat(result)

    @torch.no_grad()
    def matrix(self, batch: CoreBatch, data, *, origin=0.0):
        """Estimate Herm(X† (H - origin) X) without changing any sample weights."""
        n = batch.core_size
        rows = batch.configurations
        if (
            n != len(self.rows)
            or not torch.equal(rows[:n], self.rows)
            or data.shape != (2, len(rows), self.data.shape[2])
            or data.device != rows.device
            or data.dtype != self.data.dtype
            or not torch.equal(data[:, :n], self.data)
        ):
            raise ValueError("inconsistent frozen core or bank")
        x, hx = data
        center = x[:n].mH @ (hx[:n] - origin * x[:n])
        if len(rows) == n:
            if self.h.space.index.dimension != n:
                raise ValueError("missing exterior samples")
            return herm(center)
        tail = rows[n:]
        self.h.space.check(tail)
        if self._lookup(tail)[1].any():
            raise ValueError("tail overlaps deterministic core")
        w = batch.quadrature_weights()[n:]
        if not ((w > 0) & w.isfinite()).all() or not torch.isfinite(data[:, n:]).all():
            raise ValueError("nonfinite tail or invalid weights")
        action = self._action(tail) * w.sqrt()[:, None]
        return herm(center + self.cross + x[n:].mH @ (hx[n:] - origin * x[n:] - action))
