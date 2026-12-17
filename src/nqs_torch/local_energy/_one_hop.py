"""Exact, weighted two-channel action on unique kets shared by all outputs."""

from dataclasses import dataclass

import torch

from ._api import _unique_state_rows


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
    def build(cls, h, x, weight, *, execution="auto", workspace=None):
        if x.ndim != 2 or x.dtype != torch.int64 or weight.shape != (len(x),):
            raise ValueError("expected physical int64[B,L] rows and one weight per row")
        if weight.dtype != torch.float64 or not (weight.isfinite() & (weight >= 0)).all():
            raise ValueError("invalid FP64 quadrature weights")
        unique, order = _unique_state_rows(x, h.space.dims, execution)
        if execution == "auto":
            diag, offsets, dst, values = h.connections(unique)
        else:
            diag, offsets, dst, values = h.connections(unique, execution=execution)
        if (
            workspace is not None
            and (len(unique) + len(values)) * (32 * x.shape[1] + 256) > workspace
        ):
            raise MemoryError("one-hop block exceeds the connection workspace")
        states, idx = _unique_state_rows(torch.cat((unique, dst)), h.space.dims, execution)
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
