"""Signed neural responses and a shared, exact one-hop map for validation.

The scalar LinearRows operator has per-ket log gauges. Here every replayable
column supplies amplitudes directly, in a column gauge fixed across all rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nqs_torch.gradient._amplitude import (
    RealParameterLayout,
    parameter_jvp_functional,
    parameter_vjp_from_output,
)
from nqs_torch.local_energy._api import _unique_state_rows


def amplitudes(model, x):
    fn = getattr(model, "amplitude", None)
    if fn is None:
        logs = model(x)
        if not torch.isfinite(logs).all():
            raise ValueError("provide differentiable amplitudes at wavefunction nodes")
        values = logs.exp()
    else:
        values = fn(x)
    if values.ndim == 1:
        values = values[:, None]
    if (
        values.ndim != 2
        or len(values) != len(x)
        or values.dtype not in (torch.float64, torch.complex128)
    ):
        raise ValueError("expected [ket, column] FP64 or complex128 amplitudes")
    return values


@dataclass
class OneHop:
    """Sparse (identity, shift - H) with center weighting and duplicate draws preserved."""

    states: torch.Tensor
    centers: torch.Tensor
    diag: torch.Tensor
    bra: torch.Tensor
    ket: torch.Tensor
    values: torch.Tensor
    scale: torch.Tensor
    order: torch.Tensor

    @classmethod
    def build(cls, h, x, weight):
        if x.ndim != 2 or x.dtype != torch.int64 or weight.shape != (len(x),):
            raise ValueError("expected physical int64[B,L] rows and one weight per row")
        if weight.dtype != torch.float64 or not (weight.isfinite() & (weight >= 0)).all():
            raise ValueError("invalid FP64 quadrature weights")
        unique, order = _unique_state_rows(x, h.space.dims, "auto")
        diag, offsets, dst, values = h.connections(unique)
        states, idx = _unique_state_rows(torch.cat((unique, dst)), h.space.dims, "auto")
        bra = torch.arange(len(unique), device=x.device).repeat_interleave(
            offsets.diff(), output_size=len(values)
        )
        # Duplicate centers share the same ket evaluations but keep individual weights.
        return cls(
            states, idx[: len(unique)], diag, bra, idx[len(unique) :], values, weight.sqrt(), order
        )

    def apply(self, f, shift=0.0):
        if f.ndim != 2 or len(f) != len(self.states):
            raise ValueError("one amplitude vector per unique ket required")
        x = f[self.centers]
        y = (shift - self.diag[:, None]) * x
        y = y.to(torch.promote_types(y.dtype, self.values.dtype))
        for tile in range(0, len(self.bra), 65536):
            sl = slice(tile, tile + 65536)
            y.index_add_(0, self.bra[sl], -self.values[sl, None] * f[self.ket[sl]])
        return torch.stack((x[self.order], y[self.order])) * self.scale[None, :, None]

    def pull(self, pair, shift=0.0):
        gx, gy = pair * self.scale[None, :, None]
        result = gy.new_zeros((len(self.states), gy.shape[1]))
        result.index_add_(
            0, self.centers[self.order], gx + (shift - self.diag[self.order, None].conj()) * gy
        )
        merged = gy.new_zeros((len(self.centers), gy.shape[1])).index_add_(0, self.order, gy)
        for tile in range(0, len(self.bra), 65536):
            sl = slice(tile, tile + 65536)
            result.index_add_(0, self.ket[sl], -self.values[sl, None].conj() * merged[self.bra[sl]])
        return result

    def evaluate(self, fn, shift=0.0, *, chunk=8192):
        return self.apply(torch.cat([fn(s) for s in self.states.split(chunk)]), shift)

    def push(self, layout, vector, shift=0.0, *, chunk=8192):
        def tangent(x):
            return parameter_jvp_functional(lambda m: amplitudes(m, x), layout, vector).detach()

        return self.evaluate(tangent, shift, chunk=chunk)

    @torch.enable_grad()
    def pullback(self, layout, pair, shift=0.0, *, chunk=8192):
        weights = self.pull(pair, shift)
        result = pair.real.new_zeros(layout.n_parameters)
        for x, w in zip(self.states.split(chunk), weights.split(chunk), strict=True):
            result.add_(parameter_vjp_from_output(amplitudes(layout.model, x), layout, w))
        return result


class Responses:
    """Freeze directional coefficients, including both projections in P W P J."""

    def __init__(self, model, vectors, *, scale=None):
        self.layout = RealParameterLayout(model)
        self.version = self.layout.version_signature()
        if vectors.ndim != 2 or vectors.shape[1] != self.layout.n_parameters:
            raise ValueError("directions must use the real parameter layout")
        self.vectors = vectors.detach().clone()
        self.scale = scale
        self.before = self.after = None
        self.paths = {}

    def raw(self, x):
        self.layout.verify()
        if self.layout.version_signature() != self.version:
            raise RuntimeError("neural response anchor changed")

        def eval_fn(m):
            return amplitudes(m, x)

        anchor = eval_fn(self.layout.model).detach()
        if anchor.shape[1] != 1:
            raise ValueError("directional responses require a single anchor")
        jvp = torch.cat(
            [
                parameter_jvp_functional(eval_fn, self.layout, v, paths=self.paths).detach()
                for v in self.vectors
            ],
            dim=1,
        )
        return anchor, jvp

    def _weight(self, x):
        return self.scale(x)[:, None] if self.scale is not None else 1.0

    @torch.no_grad()
    def fit(self, x, weight):
        psi, j = self.raw(x)
        bra = psi.mH * weight
        mass = (bra @ psi).real
        if not (torch.isfinite(mass) & (mass > 0)).all():
            raise ValueError("anchor missing on physical rows")
        self.before = bra @ j / mass
        self.after = bra @ ((j - psi @ self.before) * self._weight(x)) / mass
        return self

    def __call__(self, x):
        if self.before is None or self.after is None:
            raise RuntimeError("fit projections on independent rows first")
        psi, j = self.raw(x)
        return torch.cat([psi, (j - psi @ self.before) * self._weight(x) - psi @ self.after], dim=1)


@torch.no_grad()
def residual_mass(h, rows, amplitudes):
    """Score a one-hop proposal from a compact neural pilot, not a new state.

    The pilot is zero outside its input rows. On the union of neighbors,
    accumulate the complex signed action before measuring the squared row
    norms of (I - QQ*) H Q. Whitening makes the score invariant to readout
    rotations. No truncation is applied to the actual variational state.
    """
    from _st_block import whiten

    if amplitudes.ndim != 2 or len(rows) != len(amplitudes):
        raise ValueError("expected one pilot amplitude vector per row")
    op = OneHop.build(h, rows, amplitudes.real.new_ones(len(rows)))
    if len(op.centers) != len(rows):
        raise ValueError("repeated pilot configurations")
    q = amplitudes @ whiten(amplitudes, truncate=True)[0]
    q = q.to(torch.promote_types(q.dtype, op.values.dtype))
    # Input records are bra rows. The adjoint scatters into the union of
    # physical kets, including paths with opposite signs to the same ket.
    action = op.pull(torch.stack((torch.zeros_like(q), -q)))
    at = op.centers[op.order]
    action[at] -= q @ (q.mH @ action[at])
    return op.states, action.abs().square().sum(1)
