"""Multi-head SR in the last layer of a frozen neural feature family."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch
from _st_block import Metric, herm, objective, whiten


def channels(data, mode, shift):
    x, hx = data
    return x, hx if mode == "physical" else shift * x - hx


@dataclass
class Update:
    delta: torch.Tensor
    force_norm: float
    tangent_norm: float
    residual: float
    predicted: float
    value: float


def direction(data, c, *, mode, shift, metric, ridge, radius, horizontal=False):
    """Solve a separable Grassmann SR system without building its Kronecker product.

    Real and imaginary readouts are independent real parameters for complex
    features. All columns share the same left metric. The right metric mixes
    heads and is essential even when their individual norms are close to one.
    """
    if ridge <= 0 or radius <= 0:
        raise ValueError("expected positive SR regularizer and radius")
    x, y = channels(data, mode, shift)
    f = objective(x @ c, y @ c, mode, horizontal=horizontal)
    gx, gy = f.cotangent
    force = x.mH @ gx + y.mH @ gy
    if metric == "center":
        basis = y
        left = herm(basis.mH @ basis)
        right = torch.eye(c.shape[1], dtype=c.dtype, device=c.device)
    elif metric in ("physical", "shifted"):
        basis = x if metric == "physical" else y
        z, _ = whiten(basis @ c)
        q = (basis @ c) @ z
        h = basis - q @ (q.mH @ basis)
        left = herm(h.mH @ h)
        right = herm(z @ z.mH)
    else:
        raise ValueError(metric)
    s, u = torch.linalg.eigh(left)
    t, v = torch.linalg.eigh(right)
    step = -u @ ((u.mH @ force @ v) / (s.clamp_min(0)[:, None] * t.clamp_min(0) + ridge)) @ v.mH
    image = left @ step @ right
    err = (force + image + ridge * step).norm() / force.norm().clamp_min(1.0e-300)
    if not err <= 1.0e-8:
        raise ArithmeticError(f"unresolved SR direction {float(err):g}")
    size = ((step.conj() * image).sum().real.clamp_min(0)).sqrt()
    physical = Metric(x @ c).push(x @ step).norm()
    step = step * (radius / torch.maximum(size, physical).clamp_min(radius))
    slope = (force.conj() * step).sum().real
    return Update(step, float(force.norm()), float(size), float(err), float(slope), float(f.value))


def deletions(data, core):
    """Retain the exact core once, renormalizing only the remaining IID draws."""
    tail = data.shape[1] - core
    if tail == 0:
        return
    if core < 0 or tail < 32 or tail % 16:
        raise ValueError("expected 16 equal blocks of IID draws")
    size = tail // 16
    for i in range(16):
        lo = core + i * size
        yield torch.cat(
            [
                data[:, :core],
                data[:, core:lo] * sqrt(16 / 15),
                data[:, lo + size :] * sqrt(16 / 15),
            ],
            1,
        )


def physical(data, c):
    x, hx = data @ c
    z, _ = whiten(x)
    q = x @ z
    hq = hx @ z
    e, r = torch.linalg.eigh(herm(q.mH @ hq))
    defect = hq @ r - (q @ r) * e
    return e, q @ r, torch.linalg.matrix_norm(defect, ord=2)


def paired(data, core, c, next_c, mode, shift, *, min_overlap=0.90, critical=2.13145):
    """Verify one fixed step. Reject drift and rank loss before committing any weights."""

    def estimate(part):
        x, y = channels(part, mode, shift)
        old = objective(x @ c, y @ c, mode).value
        new = objective(x @ next_c, y @ next_c, mode).value
        e, q, r = physical(part, c)
        en, qn, rn = physical(part, next_c)
        overlap = torch.linalg.svdvals(q.mH @ qn)[-1].square()
        delta = en - e
        return torch.stack([new - old, overlap, delta.abs().max(), rn - r, delta.mean()])

    try:
        central = estimate(data)
        reps = [estimate(p) for p in deletions(data, core)]
    except ArithmeticError:
        return dict(status="rank_loss")
    half = (
        critical * sqrt(15) * torch.stack(reps).std(0, correction=0)
        if reps
        else torch.zeros_like(central)
    )
    low, high = central - half, central + half
    if not torch.isfinite(central + half).all():
        return dict(status="nonfinite")
    if low[1] < min_overlap or any(row[1] < min_overlap for row in reps):
        status = "identity_drift"
    elif mode == "st" and high[0] < 0 and low[3] > 0 and low[4] > 0:
        # For a broad state, -d/(d²+variance) can decrease merely by
        # moving the mean d = E - omega farther from the lower edge.
        # Veto simultaneous resolved growth of the physical spectral
        # residual and mean Ritz energy on the paired confirmation rows.
        status = "physical_regression"
    elif high[0] < 0:
        status = "accepted"
    elif low[0] > 0:
        status = "uphill"
    else:
        status = "uncertain"
    return dict(status=status, change=central.tolist(), radius=half.tolist())


def trial(data, c, *, mode, shift, metric, ridge=1.0e-5, radius=0.1, horizontal=False):
    """Backtracking uses training rows only. No mutation on a rejected trial."""
    step = direction(
        data,
        c,
        mode=mode,
        shift=shift,
        metric=metric,
        ridge=ridge,
        radius=radius,
        horizontal=horizontal,
    )
    info = dict(
        force=step.force_norm,
        tangent=step.tangent_norm,
        residual=step.residual,
        slope=step.predicted,
        value=step.value,
    )
    x, y = channels(data, mode, shift)
    for i in range(12):
        candidate = c + step.delta * 2.0 ** (-i)
        try:
            loss = objective(x @ candidate, y @ candidate, mode).value
        except ArithmeticError:
            continue
        if loss < step.value + 1.0e-4 * step.predicted * 2.0 ** (-i):
            return candidate, dict(info, backtrack=i, trial=float(loss))
    return None, dict(info, status="no_descent")
