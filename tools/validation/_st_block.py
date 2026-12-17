"""Validation algebra on common physical rows. No wavefunction or target labels."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nqs_torch.gradient._grassmann import Metric as Metric
from nqs_torch.gradient._grassmann import cross, herm, thin_factor, whiten
from nqs_torch.gradient._grassmann import total as total


def residual_floors(x, hx, *, group=None):
    """Lower bounds on the physical residual norm at each readout rank.

    Let Q = X Z be an orthonormal basis and D = (I - QQ†) (H X) Z.
    Any rank-k readout has orthonormal columns Q C with C†C = I. Its
    residual includes D C orthogonally, so its spectral norm is at least
    the kth smallest singular value of D. This holds on the supplied
    weighted rows only, regardless of the shift or target identity.

    Use the lower-right block of a joint QR to avoid subtracting two
    large Grams. Never truncate a null center combination here. It can
    have nonzero action on the sampled rows and cancel part of D.
    """
    return _floors(_joint_factor(x, hx, group), x.shape[1])


def _joint_factor(x, hx, group):
    if (
        x.ndim != 2
        or x.shape != hx.shape
        or not x.shape[1]
        or x.dtype != hx.dtype
        or x.dtype not in (torch.float64, torch.complex128)
    ):
        raise ValueError("expected paired FP64 or complex128 feature matrices")
    r = thin_factor(torch.cat((x, hx), dim=1), group)
    if not torch.isfinite(r).all():
        raise ArithmeticError("nonfinite readout channels")
    return r


def _floors(r, n):
    z, _ = whiten(r[:n, :n])
    tail = r[n:, n:]
    if not len(tail):
        return r.real.new_zeros(n)
    values = torch.linalg.svdvals(tail @ z).flip(0)
    return torch.nn.functional.pad(values, (n - len(values), 0))


def readout_limits(x, hx, q, window, *, group=None):
    """Residual floor and fixed-shift capacity on the supplied weighted rows.

    For Y = a X - HX, whiten Y Z = U. With T = Herm(U† X Z), the
    interval form in these coordinates is I + (b-a) T. A rank-q
    negative space exists iff its qth smallest eigenvalue is negative.
    This is a statement about this frozen bank, not the number of roots.
    Return None for a missing window or unresolved shifted rank. Never
    drop a null direction to manufacture a finite pole estimate.
    """
    if x.ndim != 2 or x.shape != hx.shape:
        raise ValueError("expected paired feature matrices")
    n = x.shape[1]
    if not 1 <= q <= n:
        raise ValueError("invalid requested rank")
    if window is None:
        return float(residual_floors(x, hx, group=group)[q - 1]), None
    a, b = window
    if not a < b:
        raise ValueError("expected open interval")
    # A scalar shift leaves the exterior residual unchanged. Center before
    # the shared TSQR to avoid subtracting large projected energies.
    r = _joint_factor(x, a * x - hx, group)
    floor = float(_floors(r, n)[q - 1])
    center, shifted = r.split(n, dim=1)
    try:
        z, _ = whiten(shifted)
    except ArithmeticError:
        return floor, None
    values = torch.linalg.eigvalsh(herm((shifted @ z).mH @ (center @ z)))
    if not torch.isfinite(values).all():
        return floor, None
    qth = float(values[q - 1])
    return floor, dict(
        qth=qth,
        trace_min=float(values[:q].sum()),
        margin=1 + (b - a) * qth,
    )


@dataclass
class BlockLoss:
    value: torch.Tensor
    cotangent: torch.Tensor
    physical_singular: torch.Tensor
    shifted_singular: torch.Tensor | None


def objective(x, y, mode="st", *, horizontal=False, group=None):
    """Real cotangents on fixed weighted rows.

    For ST, horizontal=True returns a projected proposal. Its pullback
    equals the derivative only with the self-adjoint inner product.
    """
    if x.shape != y.shape or x.dtype != y.dtype or horizontal and mode != "st":
        raise ValueError("invalid block or incompatible horizontal force")
    zx, sx = whiten(x, group=group)
    sy = None
    if mode == "st":
        # Test poles in an orthonormal physical basis, independent of column scales.
        a = thin_factor(y @ zx, group)
        scale = torch.linalg.svdvals(a)
        if scale[-1] <= 1.0e-12 * scale[0].clamp_min(1.0):
            raise ArithmeticError("unresolved transformed rank or pole")
        z, sy = whiten(y, group=group)
        k = z @ z.mH
        q = y @ z
        value = cross(q, x @ z, group).trace().real
        if horizontal:
            gx = torch.zeros_like(x)
            # Project before applying the inverse factors. Forming the
            # normal-equation projector amplifies cancellation at invariant spans.
            normal = x - q @ cross(q, x, group)
            normal = normal - q @ cross(q, normal, group)
            gy = 2 * (normal @ z) @ z.mH
        else:
            gx = y @ k
            gy = (x - 2 * gx @ herm(cross(x, y, group))) @ k
    elif mode in ("fold", "physical"):
        k = zx @ zx.mH
        if mode == "fold":
            t = cross(y, y, group)
            gx = -2 * x @ k @ t @ k
            gy = 2 * y @ k
        else:
            # Here the second channel is H Psi, without a sign or shift.
            t = herm(cross(x, y, group))
            gx = (y - 2 * x @ k @ t) @ k
            gy = x @ k
        value = (k @ t).trace().real
    else:
        raise ValueError(mode)
    return BlockLoss(value, torch.stack((gx, gy)), sx, sy)


@dataclass
class Spectrum:
    energy: torch.Tensor
    coeff: torch.Tensor
    singular: torch.Tensor
    matrix: torch.Tensor
    condition: torch.Tensor
    defect: torch.Tensor
    usable: bool


def extract(x, hx, *, origin=0.0, method="ritz", required=1, rtol=1.0e-10, group=None):
    """Use a common, rank-revealed space. Retain complex LS eigenpairs on rejection."""
    z, s = whiten(x, rtol=rtol, truncate=True, group=group)
    r = z.shape[1]
    if not 0 < required <= r:
        raise ArithmeticError("insufficient response rank for guard")
    q = x @ z
    a = (hx - origin * x) @ z
    m = cross(q, a, group)
    if method == "ritz":
        e, v = torch.linalg.eigh(herm(m))
        condition = torch.ones_like(e)
        usable = True
    elif method == "ls":
        e, v = torch.linalg.eig(m)
        order = e.real.argsort()
        e, v = e[order], v[:, order]
        inv, info = torch.linalg.inv_ex(v)
        condition = torch.linalg.vector_norm(inv, dim=1)
        condition = torch.where(info == 0, condition, torch.inf)
        delta = (e[:, None] - e[None, :]).abs()
        delta.fill_diagonal_(torch.inf)
        # A conjugate pair cannot be discarded to re-number the next root.
        tol = torch.minimum(1.0e-9 * (1 + e.abs()), delta.amin(dim=1) * 1.0e-3)
        # A repeated real eigenvalue has zero spacing even when its computed
        # Schur cluster carries roundoff-sized imaginary components.
        tol = tol.clamp_min(32 * r * torch.finfo(e.real.dtype).eps * torch.linalg.matrix_norm(m))
        usable = bool(((e.imag.abs() <= tol) & (condition < 1.0e7))[:required].all())
    else:
        raise ValueError(method)
    coeff = z.to(v.dtype) @ v
    defect = torch.linalg.vector_norm(m.to(v.dtype) @ v - v * e, dim=0)
    return Spectrum(e + origin, coeff, s, m, condition, defect, usable)


def inertia(x, hx, window, *, group=None, threshold=0.0):
    """Negative directions provide a lower bound with exact inner products only."""
    a, b = window
    if not a < b:
        raise ValueError("expected open interval")
    z, _ = whiten(x, group=group)
    r = thin_factor((hx - (a + b) * 0.5 * x) @ z, group)
    width = (b - a) * 0.5
    eigen = torch.linalg.svdvals(r).square() - width**2
    return eigen, int((eigen < -max(threshold, 1.0e-12 * width**2)).sum())


def paired_change(old, new, *, group=None, rtol=1e-10):
    """Raw and locally horizontal changes on identical weighted rows at one shift.

    Rebuild both frames on each resample. The horizontal change is a local
    comparison, not a scalar potential to integrate along a trajectory.
    """
    x, y = old
    a, b = new
    if not x.shape == y.shape == a.shape == b.shape:
        raise ValueError("paired measurements need common rows and head counts")
    z = whiten(y, group=group)[0]
    t = whiten(b, group=group)[0]
    q, u, v, w = y @ z, x @ z, b @ t, a @ t
    left, sigma, right = torch.linalg.svd(cross(q, v, group))
    if sigma[-1] <= rtol:
        raise ArithmeticError("alignment_unresolved")
    rotation = right.mH @ left.mH
    v, w = v @ rotation, w @ rotation
    raw = (cross(v, w, group) - cross(q, u, group)).trace().real
    horizontal = cross(v - q, w + u, group).trace().real
    return raw, horizontal, sigma


def physical_defect(x, y, *, group=None):
    """Separate sampled least-squares leakage and skew in the physical frame.

    The returned right map acts in the original column gauge. Independent rows
    must use that same gauge. Neither diagnostic replaces physical Ritz tests.
    """
    z = whiten(x, group=group)[0]
    q, v = x @ z, y @ z
    c = cross(q, v, group)
    ls = v - q @ c
    skew = (c - c.mH) / 2
    residual = v - q @ herm(c)
    mapping = torch.linalg.solve(z, z @ c, left=False)
    return mapping, cross(ls, ls, group), skew.mH @ skew, cross(residual, residual, group)
