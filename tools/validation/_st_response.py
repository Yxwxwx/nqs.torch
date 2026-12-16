"""Signed neural responses and a shared, exact one-hop map for validation.

The scalar LinearRows operator has per-ket log gauges. Here every replayable
column supplies amplitudes directly, in a column gauge fixed across all rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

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
class _Stencil:
    """Sparse (identity, shift - H) with center weighting and duplicate draws preserved."""

    centers: torch.Tensor
    diag: torch.Tensor
    bra: torch.Tensor
    ket: torch.Tensor
    values: torch.Tensor
    scale: torch.Tensor
    order: torch.Tensor

    def contract(self, f, shift):
        x = f[self.centers]
        y = (shift - self.diag[:, None]) * x
        y = y.to(torch.promote_types(y.dtype, self.values.dtype))
        for tile in range(0, len(self.bra), 65536):
            sl = slice(tile, tile + 65536)
            y.index_add_(0, self.bra[sl], -self.values[sl, None] * f[self.ket[sl]])
        return torch.stack((x[self.order], y[self.order])) * self.scale[None, :, None]

    def scatter_adjoint(self, result, pair, shift):
        gx, gy = pair.to(result.dtype) * self.scale[None, :, None]
        result.index_add_(
            0, self.centers[self.order], gx + (shift - self.diag[self.order, None]).conj() * gy
        )
        merged = gy.new_zeros((len(self.centers), gy.shape[1])).index_add_(0, self.order, gy)
        for tile in range(0, len(self.bra), 65536):
            sl = slice(tile, tile + 65536)
            result.index_add_(0, self.ket[sl], -self.values[sl, None].conj() * merged[self.bra[sl]])


@dataclass
class OneHop(_Stencil):
    """A sparse block with its own unique physical ket configurations."""

    states: torch.Tensor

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
            idx[: len(unique)], diag, bra, idx[len(unique) :], values, weight.sqrt(), order, states
        )

    def apply(self, f, shift=0.0):
        if f.ndim != 2 or len(f) != len(self.states):
            raise ValueError("one amplitude vector per unique ket required")
        return self.contract(f, shift)

    def pull(self, pair, shift=0.0):
        dtype = torch.promote_types(pair.dtype, torch.result_type(self.diag, shift))
        result = pair.new_zeros(
            (len(self.states), pair.shape[-1]), dtype=torch.promote_types(dtype, self.values.dtype)
        )
        self.scatter_adjoint(result, pair, shift)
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


@dataclass
class FrozenRows:
    """Compile fixed bra rows once for successive independent neural heads.

    The Hamiltonian, configurations, ordering and quadrature must all stay
    fixed. Only the sparse operator and mixed-radix keys persist between
    calls. A model always receives int64 states. Return to streaming OneHop
    when the space or retained-storage budget cannot support global reuse.
    """

    keys: torch.Tensor
    dims: torch.Tensor
    strides: torch.Tensor
    blocks: list[_Stencil]
    retained_bytes: int
    restore: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    @torch.no_grad()
    def prepare_singlet(cls, h, x, weight, *, tile, max_bytes):
        """Replay only one bra per spin-inversion orbit.

        Opt in only for a spin-scalar spatial Hamiltonian and singlet
        columns. Both channels transform with the same sign, including
        at nodes. Restore individual weights and order before statistics.
        """
        from _st_singlet import singlet_orbits

        if x.ndim != 2 or tile < 1 or max_bytes < 0 or tuple(h.space.dims) != (4,) * x.shape[1]:
            raise ValueError("expected spatial fermion sites and a valid storage budget")
        if (
            weight.dtype != torch.float64
            or weight.device != x.device
            or weight.shape != (len(x),)
            or not (weight.isfinite() & (weight >= 0)).all()
        ):
            raise ValueError("invalid FP64 quadrature weights")
        if not max_bytes:
            return None
        reps, inverse, sign = singlet_orbits(x)
        scale = sign * weight.sqrt()
        extra = inverse.untyped_storage().nbytes() + scale.untyped_storage().nbytes()
        if extra >= max_bytes:
            return None
        cache = cls.prepare(
            h, x[reps], weight.new_ones(len(reps)), tile=tile, max_bytes=max_bytes - extra
        )
        if cache is not None:
            cache.restore = inverse, scale
            cache.retained_bytes += extra
        return cache

    @classmethod
    @torch.no_grad()
    def prepare(cls, h, x, weight, *, tile, max_bytes):
        """Bound retained tensor storage. Allow extra workspace for sort and model calls."""
        if tile < 1 or max_bytes < 0 or not len(x) or weight.shape != (len(x),):
            raise ValueError("invalid fixed-row data or budget")
        dims = h.space.dims
        if not max_bytes or prod(dims) >= 2**63:
            return None
        radices = x.new_tensor(dims)
        strides = x.new_tensor([prod(dims[:k]) for k in range(len(dims))])
        keys = []
        blocks = []
        used = radices.nbytes + strides.nbytes
        entries = 0
        for start in range(0, len(x), tile):
            sl = slice(start, start + tile)
            local = OneHop.build(h, x[sl], weight[sl])
            entries += len(local.states)
            if entries >= 2**31:
                return None
            # Own compact buffers rather than slices of large intermediate
            # inverse maps. A single int32 index addresses the full table.
            block = _Stencil(
                local.centers.int(),
                local.diag.clone(),
                local.bra.int(),
                local.ket.int(),
                local.values.clone(),
                local.scale,
                local.order.clone(),
            )
            used += sum(t.untyped_storage().nbytes() for t in vars(block).values())
            if used > max_bytes:
                return None
            keys.append((local.states * strides).sum(1))
            blocks.append(block)
            del local
        sizes = [len(k) for k in keys]
        unique, inv = torch.unique(torch.cat(keys), return_inverse=True)
        del keys
        used += unique.untyped_storage().nbytes()
        if used > max_bytes:
            return None
        for block, index in zip(blocks, inv.split(sizes), strict=True):
            codes = index.int()
            block.centers = codes[block.centers]
            block.ket = codes[block.ket]
        return cls(unique, radices, strides, blocks, used)

    def _decode(self, key):
        return torch.div(key[:, None], self.strides, rounding_mode="floor") % self.dims

    @torch.no_grad()
    def pull(self, pair, shift=0.0):
        """Pull both weighted channels onto the unique ket table.

        With singlet reuse these are cotangents of the representative
        amplitudes. Use an uncompressed stencil for physical ket masses.
        """
        n = sum(len(b.order) for b in self.blocks)
        rows = n if self.restore is None else len(self.restore[0])
        if (
            pair.ndim != 3
            or pair.shape[:2] != (2, rows)
            or not pair.shape[2]
            or pair.dtype not in (torch.float64, torch.complex128)
        ):
            raise ValueError("expected two FP64 or complex128 cotangent channels")
        if self.restore is not None:
            inverse, scale = self.restore
            pair = pair.new_zeros((2, n, pair.shape[2])).index_add_(
                1, inverse, pair * scale[None, :, None]
            )
        block = self.blocks[0]
        dtype = torch.promote_types(pair.dtype, torch.result_type(block.diag, shift))
        weights = pair.new_zeros(
            (len(self.keys), pair.shape[-1]), dtype=torch.promote_types(dtype, block.values.dtype)
        )
        start = 0
        for block in self.blocks:
            stop = start + len(block.order)
            block.scatter_adjoint(weights, pair[:, start:stop], shift)
            start = stop
        return weights

    @torch.no_grad()
    def project_heads(self, features, pair, shift=0.0, *, chunk=8192):
        """Pull both weighted channels onto a fresh linear neural head.

        For head activations B and row map L compute (L B)† pair.
        Scatter to the shared ket table first. Temporary storage scales
        with unique kets times output rank, never kets times hidden width.
        Singlet reuse requires the same symmetry for all new activations.
        """
        if chunk < 1:
            raise ValueError("expected a positive ket chunk")
        weights = self.pull(pair, shift)
        result = None
        for key, w in zip(self.keys.split(chunk), weights.split(chunk), strict=True):
            b = features(self._decode(key))
            if (
                b.ndim != 2
                or len(b) != len(key)
                or b.dtype not in (torch.float64, torch.complex128)
            ):
                raise ValueError("expected FP64 or complex128 neural activations")
            dtype = torch.promote_types(b.dtype, w.dtype)
            if result is None:
                result = b.new_zeros((b.shape[1], w.shape[1]), dtype=dtype)
            if b.shape[1] != result.shape[0] or dtype != result.dtype:
                raise ValueError("inconsistent neural activations")
            result.addmm_(b.to(dtype).mH, w.to(dtype))
        return result

    def evaluate(self, fn, shift=0.0, *, chunk=8192):
        """Evaluate each ket once per call, including configurations at nodes."""
        if chunk < 1:
            raise ValueError("expected a positive ket chunk")

        def evaluate_keys(key):
            return fn(self._decode(key))

        # Inference banks can be several GiB. Keep only one output table
        # alive, rather than all partial results plus their concatenation.
        if len(self.keys) <= chunk:
            f = evaluate_keys(self.keys)
        elif torch.is_grad_enabled() or torch._C._are_functorch_transforms_active():
            f = torch.cat([evaluate_keys(k) for k in self.keys.split(chunk)])
        else:
            first = evaluate_keys(self.keys[:chunk])
            if first.ndim != 2 or len(first) != chunk:
                raise ValueError("one amplitude vector per unique ket required")
            f = first.new_empty((len(self.keys), first.shape[1]))
            f[:chunk] = first
            del first
            for start in range(chunk, len(self.keys), chunk):
                sl = slice(start, start + chunk)
                value = evaluate_keys(self.keys[sl])
                if value.shape != f[sl].shape or value.dtype != f.dtype or value.device != f.device:
                    raise ValueError("inconsistent neural replay channels")
                f[sl] = value
                del value
        if f.ndim != 2 or len(f) != len(self.keys):
            raise ValueError("one amplitude vector per unique ket required")
        result = torch.cat([block.contract(f, shift) for block in self.blocks], dim=1)
        if self.restore is not None:
            inverse, scale = self.restore
            result = result[:, inverse] * scale[None, :, None]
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
