"""Paired analysis of deterministic or sampled SR normal equations."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class SRComparison:
    """Damped directions and additive changes in common real parameter coordinates."""

    update: torch.Tensor
    reference: torch.Tensor
    force_change: torch.Tensor
    metric_change: torch.Tensor
    norm: float
    relative_error: float | None
    cosine: float | None


@torch.no_grad()
def compare_sr_updates(
    force: torch.Tensor,
    metric: torch.Tensor,
    *,
    reference_force: torch.Tensor,
    reference_metric: torch.Tensor,
    diag_shift: float,
) -> SRComparison:
    """Split an SR step difference exactly at fixed absolute damping.

    Pass small dense real normal equations, optionally in one common
    orthonormal basis spanning both designs. The step is -(G+shift I)^-1 g.
    Both changes use the sampled inverse so that their sum is the step
    difference, including finite perturbations. Zero reference norms give
    no relative error or cosine. This diagnostic never steps an optimizer.
    """
    n = force.numel()
    if (
        n == 0
        or force.shape != (n,)
        or reference_force.shape != (n,)
        or metric.shape != (n, n)
        or reference_metric.shape != (n, n)
    ):
        raise ValueError("SR comparisons require two vectors and square metrics of the same size")
    if isinstance(diag_shift, bool) or not isfinite(diag_shift) or diag_shift <= 0:
        raise ValueError("diag_shift must be finite and positive")
    for value in (force, metric, reference_force, reference_metric):
        if (
            value.dtype not in (torch.float32, torch.float64)
            or value.dtype != force.dtype
            or value.device != force.device
            or not value.isfinite().all()
        ):
            raise ValueError("SR inputs must be finite with one real dtype and device")

    def factor(matrix: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(matrix.dtype).eps
        if (matrix - matrix.T).abs().amax() > 64 * eps * matrix.abs().amax():
            raise ValueError("SR metrics must be symmetric")
        shifted = 0.5 * matrix + 0.5 * matrix.T
        shifted.diagonal().add_(diag_shift)
        return torch.linalg.cholesky(shifted)

    ref = torch.cholesky_solve(-reference_force[:, None], factor(reference_metric))[:, 0]
    rhs = torch.stack((-force, reference_force - force, (reference_metric - metric) @ ref), 1)
    step, dg, dm = torch.cholesky_solve(rhs, factor(metric)).unbind(1)
    if not all(v.isfinite().all() for v in (ref, step, dg, dm)):
        raise ValueError("nonfinite SR comparison")
    norm, base = float(step.norm()), float(ref.norm())
    return SRComparison(
        step,
        ref,
        dg,
        dm,
        norm,
        float((step - ref).norm() / base) if base else None,
        float(((step / norm) @ (ref / base)).clamp(-1, 1)) if norm and base else None,
    )
