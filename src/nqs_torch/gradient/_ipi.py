"""Frozen real-coordinate Galerkin equations for inverse power iteration."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import NumericalValueError

from ._amplitude import RealParameterLayout, realify_residual
from ._grassmann import herm


@dataclass(frozen=True)
class IPILinearSystem:
    """Tangent T, unprojected operator images B, and residual r on the same rows.

    Rows are globally collected. Each unknown is a real parameter, even when
    amplitudes are complex. The physical half-gradient is T.T @ r.
    """

    t: torch.Tensor
    b: torch.Tensor
    r: torch.Tensor
    exact: bool
    author: bool = False
    layout: RealParameterLayout | None = None
    revision: tuple = ()
    # The physical column frame must be reused for finite-step fits. Repeating
    # a whitening SVD can rotate an exactly degenerate cluster.
    whitening: torch.Tensor | None = None
    basis: torch.Tensor | None = None
    vertical: torch.Tensor | None = None
    guard: object | None = None

    def __post_init__(self):
        if self.t.ndim != 2 or self.b.shape != self.t.shape or self.r.shape != self.t.shape[:1]:
            raise ValueError("IPI expects T and B [rows, parameters] and r [rows]")
        if not self.t.numel():
            raise ValueError("empty IPI system")
        for x in (self.t, self.b, self.r):
            if x.dtype != torch.float64 or x.device != self.t.device:
                raise TypeError("IPI designs require FP64 on a common device")
        if not (self.t.isfinite().all() & self.b.isfinite().all() & self.r.isfinite().all()):
            raise NumericalValueError("nonfinite IPI system")

    @property
    def force(self):
        return self.t.T @ self.r

    def verify(self):
        if self.layout is not None:
            self.layout.verify()
            if self.layout.version_signature() != self.revision:
                raise RuntimeError("IPI parameters or buffers changed during the solve")


def real_rows(x: torch.Tensor) -> torch.Tensor:
    """Stack real and imaginary observation rows, retaining the parameter axis."""
    a = x.reshape(-1, x.shape[-1])
    return torch.cat((a.real, a.imag)) if a.is_complex() else a


def restore_rows(vector, like):
    """Invert realify_residual in the original physical column frame."""
    if like.is_complex():
        vector = torch.complex(*vector.chunk(2))
    return vector.reshape_as(like)


def partition_mask(x, groups):
    if not groups:
        return None
    if sum(groups) != x.shape[1] or min(groups) < 1:
        raise ValueError("IPI groups must partition the physical columns")
    labels = x.real.new_tensor([i for i, n in enumerate(groups) for _ in range(n)])
    return labels[:, None] == labels


def horizontal_system(x, y, dx, dy, z, sigma, shift, *, exact, layout=None, groups=()):
    """Construct the full action before projection. Inputs already include sqrt(W).

    y and dy use (sigma I - H). The small vertical term must be subtracted
    from the *entire* differentiated ket before H acts, including neighbors.
    """
    q = x @ z
    aq = y @ z
    mask = partition_mask(x, groups)
    small = q.mH @ aq
    if mask is not None:
        small = small * mask
    residual = q @ small - aq
    right = (
        herm(small)
        if shift == "ritz"
        else (sigma - shift) * torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
    )
    d = dx.movedim(-1, 0) @ z
    c = q.mH @ d
    if mask is not None:
        c = c * mask
    tangent = d - q @ c
    image = aq @ c - dy.movedim(-1, 0) @ z + tangent @ right
    system = IPILinearSystem(
        real_rows(tangent.movedim(0, -1)),
        real_rows(image.movedim(0, -1)),
        realify_residual(residual),
        exact,
        layout=layout,
        whitening=z,
        basis=q,
        vertical=c,
        revision=() if layout is None else layout.version_signature(),
    )
    return system
