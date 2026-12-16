"""Complex circular filtering controls for the small full-sum validation arm."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from _st_block import herm, whiten


@dataclass
class Filter:
    coeff: torch.Tensor
    nodes: torch.Tensor
    residuals: torch.Tensor
    bound: torch.Tensor
    labels: torch.Tensor


def circle(data, rhs, window, nodes, *, method):
    """Solve every node and measure the original row equation, including for Galerkin.

    rhs is already weighted on the common rows. The error bound is for the
    quadrature, not the spectral projector. Labels can only supervise a
    replayable neural response, never be passed to H as a wavefunction.
    """
    a, b = window
    if a >= b or nodes < 2 or nodes % 2 or method not in ("galerkin", "rows"):
        raise ValueError("expected an open interval, even node count and known solver")
    x, hx = data.to(torch.complex128)
    rhs = rhs.to(torch.complex128)
    if rhs.ndim != 2 or len(x) != len(rhs):
        raise ValueError("one weighted column per right-hand side")
    t = whiten(x, truncate=True)[0]
    q = x @ t
    center = (a + b) / 2
    y = (hx - center * x) @ t
    theta = (torch.arange(nodes, dtype=torch.float64, device=x.device) + 0.5) * (
        2 * math.pi / nodes
    )
    offsets = 0.5 * (b - a) * torch.exp(1j * theta)
    m = herm(q.mH @ y)
    eye = torch.eye(len(m), dtype=m.dtype, device=x.device)
    coeff = []
    errors = []
    labels = []
    for d in offsets:
        mat = d * q - y
        if method == "galerkin":
            u = torch.linalg.solve(d * eye - m, q.mH @ rhs)
        else:
            left, r = torch.linalg.qr(mat, mode="reduced")
            u = torch.linalg.solve_triangular(r, left.mH @ rhs, upper=True)
        residual = mat @ u - rhs
        errors.append(torch.linalg.matrix_norm(residual, ord=2))
        labels.append(residual)
        coeff.append((d / nodes) * u)
    norm = torch.stack(errors)
    bound = (offsets.abs() * norm / offsets.imag.abs()).mean()
    return Filter(
        t @ torch.stack(coeff).sum(0), center + offsets, norm, bound, torch.cat(labels, 1)
    )
