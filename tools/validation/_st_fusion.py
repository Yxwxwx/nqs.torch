"""Validation-only extraction for fixed, common sqrt-weighted rows.

Uses the existing _st_block primitives. No model sampling, new Hamiltonian calls
or training. Coefficients always refer to the input columns. All statuses here
describe the projected pencils on these rows, never physical identity.
"""

from __future__ import annotations

from math import isfinite

import torch
from _st_block import herm, objective, thin_factor, whiten


def _rotate(x, u, c, a, width):
    c = c @ whiten(x @ c)[0]
    q, y = x @ c, u @ c
    delta, v = torch.linalg.eigh(-herm(q.mH @ y))
    residual = (y @ v + (q @ v) * delta) * width
    return {
        "coeff": c @ v,
        "energy": a + width * delta,
        "sigma": torch.linalg.matrix_norm(residual, ord=2),
    }


def _count(values, tol):
    return int((values < -tol).sum()), int((values.abs() <= tol).sum())


@torch.no_grad()
def fusion(x, hx, window, q, *, group=None, rtol=1e-10, interior=False):
    """Return full physical Ritz frame, q-dimensional proposals, and interval inertia.

    x and hx are on *identical* weighted rows. Apply any trusted common
    constraints first on BOTH channels. No truncation or pole regularization.
    """
    a, b = map(float, window)
    width = b - a
    if not (isfinite(a) and isfinite(b) and isfinite(width) and width > 0):
        raise ValueError("finite open interval required")
    if (
        x.ndim != 2
        or x.shape != hx.shape
        or x.dtype != hx.dtype
        or x.dtype not in (torch.float64, torch.complex128)
        or hx.device != x.device
        or not 1 <= q <= x.shape[1]
        or not 0 < rtol < 1
    ):
        raise ValueError("incompatible rows, precision or requested rank")
    n = x.shape[1]
    # Only this joint reduction communicates. All later factors are small and local.
    r = thin_factor(torch.cat((x, (a * x - hx) / width), 1), group)
    if not torch.isfinite(r).all():
        raise ArithmeticError("nonfinite joint factor")
    x, u = r.split(n, dim=1)
    z, sx = whiten(x, rtol=rtol)
    p, y = x @ z, u @ z
    cross = p.mH @ y
    e, v = torch.linalg.eigh(-herm(cross))
    center = y + 0.5 * p
    _, s, vh = torch.linalg.svd(center, full_matrices=False)
    values = s.flip(0).square() - 0.25
    # Only account for arithmetic resolution here. A sampling CI is additional.
    atol = max(rtol, 64 * torch.finfo(s.dtype).eps * n * max(1.0, float(s[0])) ** 2)
    nf, uf = _count(values, atol)
    cf = z @ vh.mH.flip(1)
    fold = _rotate(x, u, cf[:, :q], a, width)
    out: dict = {
        "window": (a, b),
        "dimension": n,
        "requested": q,
        "physical_singular": sx,
        "skew": width * (cross - herm(cross)).norm(),
        "exterior": width * torch.linalg.svdvals(y - p @ cross),
        "energy": a + width * e,
        "physical": z @ v,
        "fold": fold,
        "fold_frame": cf,
        "fold_values": values,
        "count": nf,
        "near_edge": uf,
        "margin": -values[q - 1],
        "next_margin": -values[q] if q < n else None,
        "st_margin": None,
        "roundoff": atol,
        "st": None,
        "bridge": None,
        "status": "unresolved_pole",
        "st_count": None,
    }
    # The optional t=1/2 metric is a probe only. It does not regularize ST.
    if interior:
        mid = whiten(torch.cat((p, y), dim=0) * (0.5**0.5), rtol=rtol)[0]
        f = center @ mid
        w = p @ mid
        t, vectors = torch.linalg.eigh(herm(f.mH @ f - 0.25 * w.mH @ w))
        out["bridge"] = _rotate(x, u, z @ mid @ vectors[:, :q], a, width)
        out["bridge_values"] = t
    left, s, right = torch.linalg.svd(y, full_matrices=False)
    out["pole_singular"] = s
    if float(s[-1]) <= rtol * max(1.0, float(s[0])):
        return out
    t = right.mH / s
    ell, v = torch.linalg.eigh(herm(left.mH @ (p @ t)))
    signs = 1 + ell
    st_tol = max(rtol, 64 * torch.finfo(s.dtype).eps * n * max(1.0, float(ell.abs().max())))
    ns, us = _count(signs, st_tol)
    cs = z @ t @ v
    out.update(
        st_frame=cs,
        st_margin=signs[q - 1],
        st_values=ell / width,
        st_count=ns,
        st_near_edge=us,
        st=_rotate(x, u, cs[:, :q], a, width),
    )
    if uf or us:
        out["status"] = "unresolved_edge"
    elif nf != ns:
        out["status"] = "inertia_mismatch"
    elif nf < q:
        out["status"] = "insufficient_negative_directions"
    elif nf > q:
        out["status"] = "extra_negative_directions"
    else:
        out["status"] = "projected_count_matches"
    return out


def check_nested(small, large):
    """Compare nested subspaces after measuring them on the very same rows."""
    added = large["dimension"] - small["dimension"]
    if small["window"] != large["window"] or small["requested"] != large["requested"] or added < 0:
        raise ValueError("expected one fixed interval, rank and nested spaces")
    tolerance = small["roundoff"] + large["roundoff"]
    gain = large["margin"] - small["margin"]
    if gain < -tolerance:
        raise ArithmeticError("physical interval margin decreased under expansion")
    if small["near_edge"] or large["near_edge"]:
        return gain, None
    change = large["count"] - small["count"]
    if not 0 <= change <= added:
        raise ArithmeticError("negative inertia violates interlacing")
    return gain, change


@torch.no_grad()
def envelope(x, hx, window, q, *, group=None, rtol=1e-10):
    """Optimal unrestricted trace and local cotangents for physical X,HX.

    Freeze the quadrature, window and constraint frame for the entire outer
    derivative. A degeneracy straddling q invalidates this envelope.
    """
    data = fusion(x, hx, window, q, group=group, rtol=rtol)
    if data["st"] is None:
        raise ArithmeticError("singular shifted channel")
    spectrum = data["st_values"]
    if q < len(spectrum) and spectrum[q] - spectrum[q - 1] <= rtol * spectrum.abs().max().clamp_min(
        1
    ):
        raise ArithmeticError("unresolved trace cutoff")
    c = data["st"]["coeff"]
    a = window[0]
    loss = objective(x @ c, (a * x - hx) @ c, group=group)
    gx, gy = loss.cotangent
    return loss.value, torch.stack(((gx + a * gy) @ c.mH, -gy @ c.mH))


@torch.no_grad()
def reserve(x, locked, folded, capacity, *, rtol=1e-9, group=None):
    """Candidate coefficient frame. Preserve locks, then leading Folded differences.

    Capacity is for this reserved part only. Other slots (exploration, physics,
    recent corrections) must be budgeted separately. Re-measure before restart.
    """
    if (
        x.ndim != 2
        or locked.ndim != 2
        or folded.ndim != 2
        or locked.size(0) != x.size(1)
        or folded.size(0) != x.size(1)
        or not 1 <= locked.size(1) <= capacity <= x.size(1)
    ):
        raise ValueError("invalid common dimensions or reservation budget")
    r = thin_factor(x, group)
    base = locked @ whiten(r @ locked, rtol=rtol)[0]
    delta = folded @ whiten(r @ folded, rtol=rtol)[0]
    q = r @ base
    for _ in range(2):
        delta = delta - base @ (q.mH @ (r @ delta))
    _, s, vh = torch.linalg.svd(r @ delta, full_matrices=False)
    keep = min(capacity - base.size(1), int((s > rtol).sum()))
    # Never split an unresolved singular cluster at a hard capacity limit.
    while 0 < keep < len(s) and s[keep - 1] - s[keep] <= rtol:
        keep -= 1
    if not keep:
        return base, s
    trial = torch.cat([base, delta @ (vh[:keep].mH / s[:keep])], 1)
    return trial @ whiten(r @ trial, rtol=rtol)[0], s
