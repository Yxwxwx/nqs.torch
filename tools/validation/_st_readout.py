"""Multi-head SR in the last layer of a frozen neural feature family."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch
from _st_block import Metric, herm, objective, thin_factor, whiten


@torch.no_grad()
def locked_frame(x, lower, *, group=None):
    """Restrict a small readout to the physical complement of frozen lower states.

    X contains sqrt-weighted training amplitudes. For lower readouts L the
    constraint on any new coefficient C is (XL)†XC = 0. Apply the returned
    Euclidean isometry to *both* channels before solving the reduced SR
    problem. This preserves the coefficient ridge. Check an incumbent lies
    in the complement before using the adjoint to change coordinates.

    Only the training quadrature is constrained. Neither the true identity
    of L nor a small overlap on a new sample follows from this construction.
    """
    if (
        x.ndim != 2
        or lower.ndim != 2
        or lower.size(0) != x.size(1)
        or not 0 < lower.size(1) < x.size(1)
        or x.dtype not in (torch.float64, torch.complex128)
        or x.dtype != lower.dtype
        or x.device != lower.device
    ):
        raise ValueError("expected a proper block of lower readouts on FP64 or complex128 rows")
    r = thin_factor(x, group)
    g = r @ lower
    q = g @ whiten(g)[0]
    # R†Q = X†(XL)W with W nonsingular. Reject unresolved constraints
    # rather than silently dropping a lower state from the lock.
    normals = r.mH @ q
    basis = normals @ whiten(normals)[0]
    return torch.linalg.qr(basis, mode="complete").Q[:, lower.size(1) :]


def channels(data, mode, shift):
    x, hx = data
    return x, hx if mode == "physical" else shift * x - hx


def energy_translation_slope(x, y):
    """Derivative of the block ST loss for H -> H + t I at fixed shift.

    In coordinates with Y†Y = I, set B = Herm(Y†X). Replacing Y by
    Y - t X changes its Gram by -2 t B and B by -t X†X to first order.
    A negative derivative flags sensitivity to an upward energy drift.
    It neither verifies the state identity nor predicts a particular step.
    """
    z, _ = whiten(y)
    u = x @ z
    b = herm((y @ z).mH @ u)
    return 2 * b.abs().square().sum() - u.abs().square().sum()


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
    proposal_norm = float(force.norm())
    if horizontal:
        # Self-adjointness in the full space need not survive row sampling.
        # The projected force proposes a step, but cannot predict its slope.
        gx, gy = objective(x @ c, y @ c, mode).cotangent
        force = x.mH @ gx + y.mH @ gy
    slope = (force.conj() * step).sum().real
    return Update(step, proposal_norm, float(size), float(err), float(slope), float(f.value))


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
    return _physical_columns(*(data @ c))


def _physical_columns(x, hx):
    z, _ = whiten(x)
    q = x @ z
    hq = hx @ z
    e, r = torch.linalg.eigh(herm(q.mH @ hq))
    defect = hq @ r - (q @ r) * e
    return e, q @ r, torch.linalg.matrix_norm(defect, ord=2)


def compact_core(data, core):
    """Reduce fixed rows jointly, keeping all random rows individually deletable.

    The thin QR of [X, HX] preserves all inner products of any linear
    readouts, including cross terms between old and new columns. It cannot
    be used for row-dependent operations such as diagonal preconditioning.
    """
    if data.ndim != 3 or data.shape[0] != 2 or not 0 <= core <= data.shape[1]:
        raise ValueError("expected two channels and a valid deterministic prefix")
    width = 2 * data.shape[2]
    if core <= width:
        return data, core
    rows = torch.cat(data[:, :core].unbind(), dim=1)
    r = torch.linalg.qr(rows, mode="r").R
    fixed = torch.stack(r.chunk(2, dim=1))
    return torch.cat((fixed, data[:, core:]), dim=1), width


def _same_span(pair):
    """Right multiplication by an invertible matrix leaves a block unchanged."""
    # Both channels matter at nodes. Compare the joint physical columns,
    # not coefficients in a possibly ill-conditioned feature basis.
    c, other = pair.flatten(0, 1).chunk(2, dim=1)
    try:
        q = c @ whiten(c)[0]
        p = other @ whiten(other)[0]
    except ArithmeticError:
        # Each channel still gets its own mandatory rank checks.
        return False
    return bool((p - q @ (q.mH @ p)).norm() <= 32 * torch.finfo(c.real.dtype).eps * q.norm())


def _roundoff(value):
    return 64 * torch.finfo(torch.float64).eps * max(1.0, abs(float(value)))


def paired(data, core, c, next_c, mode, shift, *, min_overlap=0.90, critical=2.13145):
    """Verify one fixed step. Reject drift and rank loss before committing any weights."""
    if c.shape != next_c.shape:
        raise ValueError("confirmation requires matching readout shapes")
    unchanged = torch.equal(c, next_c)

    def estimate(part, same):
        # A QR of duplicate columns can turn a no-op into a tiny descent.
        # Still validate rank, including every leave-one-block-out fit.
        prev, curr = (part, part) if unchanged else part.chunk(2, dim=2)
        old = objective(*channels(prev, mode, shift), mode).value
        e, q, r = _physical_columns(*prev)
        if unchanged:
            return e.new_tensor([0, 1, 0, 0, 0]), old
        new = objective(*channels(curr, mode, shift), mode).value
        en, qn, rn = _physical_columns(*curr)
        if same:
            return e.new_tensor([0, 1, 0, 0, 0]), old
        overlap = torch.linalg.svdvals(q.mH @ qn)[-1].square()
        delta = en - e
        return torch.stack([new - old, overlap, delta.abs().max(), rn - r, delta.mean()]), old

    try:
        # The proposal is fixed before the first deletion. Project once
        # instead of repeating two full-bank multiplications per replicate.
        columns = data @ (c if unchanged else torch.cat((c, next_c), dim=1))
        columns, core = compact_core(columns, core)
        same = unchanged or _same_span(torch.stack(channels(columns, mode, shift)))
        central, old = estimate(columns, same)
        reps = [estimate(p, same)[0] for p in deletions(columns, core)]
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
    elif mode == "st" and high[0] < -_roundoff(old) and low[4] > 0 and high[3] >= 0:
        # For a broad state, -d/(d²+variance) can decrease merely by
        # moving the mean d = E - omega farther from the lower edge.
        # Removing lower-state contamination can legitimately raise the
        # trace. In that case require a resolved contraction of the physical
        # residual before accepting the move.
        status = "physical_regression" if low[3] > 0 else "physical_unresolved"
    elif high[0] < -_roundoff(old):
        status = "accepted"
    elif low[0] > _roundoff(old):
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
    if mode == "st":
        info["energy_translation_slope"] = float(energy_translation_slope(x @ c, y @ c))
    if not step.predicted < 0:
        return None, dict(info, status="no_descent")
    for i in range(12):
        candidate = c + step.delta * 2.0 ** (-i)
        try:
            new = torch.stack((x @ candidate, y @ candidate))
            loss = objective(new[0], new[1], mode).value
        except ArithmeticError:
            continue
        decrease = max(_roundoff(step.value), -1.0e-4 * step.predicted * 2.0 ** (-i))
        if loss < step.value - decrease:
            old = torch.stack((x @ c, y @ c))
            if not _same_span(torch.cat((old, new), dim=2)):
                return candidate, dict(info, backtrack=i, trial=float(loss))
    return None, dict(info, status="no_descent")
