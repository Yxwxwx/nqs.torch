"""Row-constrained subspace selection for a frozen neural response bank."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize


@dataclass(frozen=True)
class Selection:
    rotation: torch.Tensor
    score: float
    upper_bound: float


@torch.no_grad()
def supported_modes(criterion, tail, budget, count) -> Selection | None:
    """Maximize a Hermitian trace over count orthonormal readout directions.

    tail consists of weighted random rows of an already whitened bank
    orthogonal to the retained columns. budget is the remaining squared
    leverage per row. For a trial rotation R, ||tail[i] R||² is the greatest
    squared contribution of row i to any normalized new linear combination.
    Use -Herm(U†HU) for a low-energy proposal in orthonormal coordinates U.

    For any nonnegative multiplier vector d, the sum of the count largest
    eigenvalues of criterion - tail† diag(d) tail, plus budget·d, bounds
    every feasible score from above. Work only with small matrices on CPU.
    Search the dual with a slight safety margin, report the bound for the
    original budget and verify feasibility of the actual rotation separately.
    At a spectral tie the dual can be nonsmooth. None means no verified
    proposal was found, including when the requested rank is infeasible.
    This training-row check does not replace independent verification.
    """
    if (
        criterion.ndim != 2
        or criterion.shape[0] != criterion.shape[1]
        or criterion.dtype not in (torch.float64, torch.complex128)
        or tail.ndim != 2
        or tail.shape[1] != len(criterion)
        or tail.dtype != criterion.dtype
        or budget.shape != (len(tail),)
        or budget.dtype != torch.float64
        or not 0 < count <= len(criterion)
    ):
        raise ValueError("expected a square score, compatible tail rows, budgets and rank")
    h, v, b = criterion.cpu(), tail.cpu(), budget.cpu()
    if (
        not torch.isfinite(h).all()
        or not torch.isfinite(v).all()
        or not torch.isfinite(b).all()
        or (b < 0).any()
        or not torch.allclose(h, h.mH, atol=1.0e-12, rtol=1.0e-12)
    ):
        raise ValueError("expected finite Hermitian score and nonnegative row budgets")
    h = (h + h.mH) * 0.5
    # Zero allowance is a homogeneous equality. Solve in its null space
    # instead of sending the corresponding dual multipliers to infinity.
    basis = torch.eye(len(h), dtype=h.dtype)
    zero = b == 0
    if zero.any():
        _, s, vh = torch.linalg.svd(v[zero], full_matrices=len(v[zero]) < len(h))
        basis = vh.mH[:, int((s > s[0] * 1.0e-12).sum()) :]
    if basis.size(1) < count:
        return None
    rows = v[~zero] @ basis
    active = rows.abs().square().sum(1) > b[~zero]
    rows = rows[active]
    limits = b[~zero][active]
    reduced = basis.mH @ h @ basis
    origin = reduced.diagonal().real.mean()
    reduced.diagonal().sub_(origin)
    scale = reduced.norm().clamp_min(1.0e-14)
    reduced /= scale
    bound = float("inf")
    best: Selection | None = None

    def evaluate(d: np.ndarray):
        nonlocal bound, best
        lam = torch.from_numpy(d)
        vals, vecs = torch.linalg.eigh(reduced - rows.mH @ (lam[:, None] * rows))
        q = vecs[:, -count:]
        top = vals[-count:].sum()
        upper = (top + limits @ lam) * scale + count * origin
        bound = min(bound, float(upper))
        rotation = basis @ q
        actual = (v @ rotation).abs().square().sum(1)
        if (actual <= b + 1.0e-12).all():
            score = float((rotation.conj() * (h @ rotation)).sum().real)
            if best is None or score > best.score:
                best = Selection(rotation, score, bound)
        safe = 0.999 * limits
        return float(top + safe @ lam), (safe - (rows @ q).abs().square().sum(1)).numpy()

    initial = np.zeros(len(rows), dtype=np.float64)
    evaluate(initial)
    if best is None and len(rows):
        minimize(
            evaluate,
            initial,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0, None)] * len(rows),
            options=dict(ftol=1.0e-14, gtol=1.0e-10, maxiter=300, maxcor=20),
        )
    if best is None:
        return None
    if bound < best.score - 1.0e-9 * max(1.0, abs(best.score)):
        raise ArithmeticError("inconsistent subspace trace bound")
    return Selection(best.rotation.to(criterion.device), best.score, bound)
