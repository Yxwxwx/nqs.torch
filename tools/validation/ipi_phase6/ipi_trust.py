"""Frozen real-coordinate residual comparator for a signed IPI chart.

Use only for development. The optimizer and the validation streams remain
separate. The returned target includes the original, unnormalized anchor.
"""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class ResidualTrial:
    target: torch.Tensor
    rank: int
    shift: torch.Tensor
    size: torch.Tensor
    predicted: torch.Tensor


def _stack(x):
    return torch.cat((x.real, x.imag)) if x.is_complex() else x


@torch.no_grad()
def residual_trial(columns, images, weights, *, radius=0.15, gram_rtol=1.0e-9):
    """Minimize the projected linear residual at fixed physical distance.

    The first column is the old ket. The other columns are unweighted
    physical derivatives and their exact one-hop images, including nodes.
    The relative threshold applies to eigenvalues of the real Gram matrix.
    """
    if (
        columns.ndim != 2
        or columns.shape != images.shape
        or columns.shape[1] < 2
        or weights.shape != (len(columns),)
        or columns.dtype not in (torch.float64, torch.complex128)
        or images.dtype != columns.dtype
        or weights.dtype != torch.float64
        or not 0 < gram_rtol < 1
        or not isfinite(radius)
        or radius < 0
    ):
        raise ValueError("invalid residual chart, weights or trust parameters")
    if not (
        (weights >= 0).all()
        and weights.isfinite().all()
        and columns.isfinite().all()
        and images.isfinite().all()
    ):
        raise ValueError("invalid weighted rows")
    w = weights.sqrt()
    scale = (columns[:, 0] * w).norm()
    if not (scale > 0 and scale.isfinite()):
        raise ArithmeticError("unresolved physical norm")
    a = (w / scale)[:, None]
    x = columns * a
    h = images * a
    p, hp = x[:, 0], h[:, 0]
    energy = torch.vdot(p, hp).real
    residual = hp - energy * p
    gauge = p.conj() @ x[:, 1:]
    tangent = x[:, 1:] - p[:, None] * gauge
    _, sv, vh = torch.linalg.svd(_stack(tangent), full_matrices=False)
    floor = 64 * torch.finfo(w.dtype).eps * x[:, 1:].norm()
    keep = sv > torch.maximum(floor, sv[0] * gram_rtol**0.5)
    z = vh[keep].T / sv[keep]
    rank = z.shape[1]
    shift = scale.new_zeros(())
    target = x.new_zeros(x.shape[1])
    target[0] = 1
    if not rank or not radius:
        return ResidualTrial(target, rank, shift, shift, residual.norm())
    image = (h[:, 1:] - hp[:, None] * gauge - energy * tangent) @ z.to(x.dtype)
    image -= p[:, None] * (p.conj() @ image)
    matrix = _stack(image)
    u, s, v = torch.linalg.svd(matrix, full_matrices=False)
    active = s > torch.finfo(s.dtype).eps * max(matrix.shape) * s[0]
    c = -s * (u.T @ _stack(residual))
    c = torch.where(active, c, 0.0)
    squares = torch.where(active, s.square(), 1.0)
    if (c / squares).norm() > radius:
        high = c.norm() / radius
        for _ in range(64):
            middle = (high + shift) * 0.5
            outside = (c / (squares + middle)).norm() > radius
            shift, high = torch.where(outside, middle, shift), torch.where(outside, high, middle)
        shift = high
    step = v.T @ (c / (squares + shift))
    target[1:] = z @ step
    target[0] -= gauge @ target[1:]
    return ResidualTrial(
        target, rank, shift, step.norm(), (residual + image @ step.to(image.dtype)).norm()
    )
