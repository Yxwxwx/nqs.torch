"""Offline residual blocks on common physical rows. No model, solver or RNG calls."""

from __future__ import annotations

import math

import torch
from _st_block import herm, thin_factor, whiten


def _entropy(masses):
    p = masses[masses > 0]
    if not len(p):
        return 0.0
    p = p / p.sum()
    return float(torch.exp(-torch.special.xlogy(p, p).sum()))


def _spectrum(r, floor):
    sv = torch.linalg.svdvals(r)
    sv = torch.nn.functional.pad(sv, (0, r.shape[1] - len(sv)))
    cutoff = max(floor, 1.0e-10 * float(sv[0]))
    rank = int((sv > cutoff).sum())
    mass = sv.square()
    quota = mass.cumsum(0) / mass.sum() if rank else torch.zeros_like(mass)
    return dict(
        gram=r.mH @ r,
        norms=r.norm(dim=0),
        singular=sv,
        numerical_rank=rank,
        frobenius=float(sv.norm()),
        spectral=float(sv[0]),
        effective=_entropy(mass[:rank]),
        cumulative=quota,
        first=float(quota[0]) if rank else None,
        compression=[1 + int((quota < f).sum()) if rank else 0 for f in (0.9, 0.95, 0.99)],
    )


def _conditioning(x):
    s = torch.linalg.svdvals(x)
    largest = float(s[0])
    rank = int((s > 1.0e-10 * largest).sum())
    return dict(
        gram=x.mH @ x,
        minimum=float(s[-1] ** 2) if len(s) == x.size(1) else 0.0,
        condition=float((s[0] / s[-1]) ** 2) if rank == x.size(1) else math.inf,
        numerical_rank=rank,
        effective=_entropy(s.square()),
    )


def _remove(x, q):
    for _ in range(2):
        x = x - q @ (q.mH @ x)
    return x


def correlations(r, floor, *, noise=None, converged=0.0):
    """Exclude unresolved columns before division, retaining original indices."""
    norms = r.norm(dim=0)
    if noise is None:
        noise = torch.zeros_like(norms)
    if noise.shape != norms.shape or (noise < 0).any() or converged < 0 or floor < 0:
        raise ValueError("invalid residual thresholds")
    reasons = []
    for a, b in zip(norms.tolist(), noise.tolist(), strict=True):
        if a <= floor:
            reasons.append("numerical_zero")
        elif a <= converged:
            reasons.append("converged")
        elif not math.isfinite(b) or a <= b:
            reasons.append("noise")
        else:
            reasons.append("")
    keep = [i for i, k in enumerate(reasons) if not k]
    u = r[:, keep] / norms[keep]
    w = u.mH @ u
    eig = torch.linalg.eigvalsh(w).flip(0)
    return dict(
        matrix=w,
        absolute=w.abs(),
        indices=keep,
        excluded=reasons,
        eigenvalues=eig,
        effective=_entropy(eig),
        first=float(eig[0] / len(keep)) if keep else None,
    )


@torch.no_grad()
def diagnose(x, hx, coeff, omega, *, group=None, noise=None, converged=0.0):
    """Analyse a retained subspace of the bank X, with matching one-hop rows HX.

    Weight both inputs *after* H acts, once, by sqrt(quadrature mass).
    Repeated draws can remain separate. All shards share coeff and omega.
    Reduce jointly before doing any whitening, rotation or projection.
    No physical rank loss is hidden. At a pole only physical diagnostics survive.
    """
    if (
        x.ndim != 2
        or hx.shape != x.shape
        or coeff.ndim != 2
        or coeff.size(0) != x.size(1)
        or not 0 < coeff.size(1) <= x.size(1)
        or x.dtype not in (torch.float64, torch.complex128)
        or x.dtype != hx.dtype
        or coeff.dtype != x.dtype
        or not math.isfinite(omega)
    ):
        raise ValueError("expected FP64 or complex128 bank, matching images and readout")
    # Center before combining large total energies. Only the retained images
    # need to enter the global QR, but the entire search span must be present.
    n = x.size(1)
    tri = thin_factor(torch.cat((x, (hx - omega * x) @ coeff), 1), group)
    if not torch.isfinite(tri).all():
        raise ArithmeticError("nonfinite residual input")
    bank, action = tri[:, :n], tri[:, n:]
    psi = bank @ coeff
    c, _ = whiten(psi)
    k = (psi @ c).mH @ (action @ c)
    delta, u = torch.linalg.eigh(herm(k))
    c = c @ u
    q = psi @ c
    h = action @ c
    r = h - q * delta
    span = bank @ whiten(bank, truncate=True)[0]
    ext = _remove(r, span)
    eps = torch.finfo(x.dtype).eps
    floor = 128 * eps * max(1.0, abs(omega), float(h.norm()))
    # At finite sample size Q†HQ can have a skew part. Preserve it in
    # the actual residual and expose the defect of the exact identity.
    d = h.mH @ h
    defect = r.mH @ r - (d - torch.diag(delta.square()))
    result: dict = dict(
        energy=delta + omega,
        rotation=coeff @ c,
        physical=_spectrum(r, floor),
        external=_spectrum(ext, floor),
        normalized=correlations(r, floor, noise=noise, converged=converged),
        search_rank=span.size(1),
        floor=floor,
        skew=float((k - herm(k)).norm()),
        moment_defect=defect,
        original=_conditioning(psi),
        transformed=_conditioning(h),
        orthogonality=q.mH @ r,
        shift=omega,
        inverse=None,
    )
    # Polar factor of A Q = -h. A global inverse is never formed.
    z, s, vh = torch.linalg.svd(-h, full_matrices=False)
    if float(s[-1]) <= max(floor, 1.0e-10 * float(s[0])):
        result["status"] = "unresolved_shift"
        return result
    z = z @ vh
    lift = (vh.mH / s) @ vh
    y = q @ lift
    inv = _remove(y, z)
    mu = torch.linalg.eigvalsh(herm(z.mH @ y))
    finite = mu.abs() > 128 * eps * max(1.0, float(lift.norm()))
    harmonic = torch.full_like(mu, math.nan)
    harmonic[finite] = omega - 1 / mu[finite]
    result.update(
        inverse=_spectrum(inv, 128 * eps * max(1.0, float(lift.norm()))),
        harmonic=harmonic,
        inverse_ritz=mu,
        cosines=torch.linalg.svdvals(q.mH @ z),
        status="ok" if finite.all() else "infinite_harmonic",
    )
    return result


@torch.no_grad()
def fit_extension(bank, extra, action, *, group=None, rtol=1.0e-10):
    """Freeze nested projections of centered Ritz images on a training quadrature.

    For independently remeasured [bank, extra] = B and (H - shift) Q = A,
    compare A - B @ before and A - B @ after without refitting either map.
    The Ritz coefficients, shift and neural features must also stay fixed.
    This measures prediction of the missing image, not a change in energy.
    An independent sample can give a *negative* improvement.
    """
    if (
        bank.dtype not in (torch.float64, torch.complex128)
        or not 0 < rtol < 1
        or any(
            v.ndim != 2
            or v.shape[1] == 0
            or v.size(0) != bank.size(0)
            or v.dtype != bank.dtype
            or v.device != bank.device
            for v in (bank, extra, action)
        )
    ):
        raise ValueError("expected common FP64 or complex128 rows with nonempty channels")
    n, k = bank.size(1), extra.size(1)
    tri = thin_factor(torch.cat((bank, extra, action), dim=1), group)
    if not torch.isfinite(tri).all():
        raise ArithmeticError("nonfinite extension rows")
    x, z, y = tri.split((n, k, action.size(1)), dim=1)
    white, q, direction, u = _increment(x, z, rtol)
    before = torch.nn.functional.pad(white @ (q.mH @ y), (0, 0, 0, k))
    after = before + direction @ (u.mH @ _remove(y, q))
    rank = direction.shape[1]
    if not torch.isfinite(after).all() or not torch.isfinite(before).all():
        raise ArithmeticError("unrepresentable extension readout")
    return before, after, rank


def _increment(x, z, rtol):
    """Whiten the parent span and map the independent increment to joint readouts."""
    white, _ = whiten(x, rtol=rtol, truncate=True)
    q = x @ white

    # Scale against *original* units. Normalizing after projection can turn
    # roundoff in a repeated column into a spurious new direction.
    norms = z.norm(dim=0)
    scale = torch.where(norms > 0, norms, 1.0)
    z = z / scale
    against = white @ (q.mH @ z)
    innovation = z - x @ against
    correction = white @ (q.mH @ innovation)
    against = against + correction
    innovation = innovation - x @ correction
    u, s, vh = torch.linalg.svd(innovation, full_matrices=False)
    rank = int((s > rtol * s[0].clamp_min(1.0)).sum())
    beta = vh[:rank].mH / s[:rank]
    direction = torch.cat((-against @ beta, beta / scale[:, None]))
    return white, q, direction, u[:, :rank]


@torch.no_grad()
def ritz_coupling(x, hx, extra, h_extra, *, origin=0.0, group=None, rtol=1.0e-10):
    """Resolve the change in a Ritz problem when adding neural columns.

    Use common sqrt-weighted physical rows and one-hop images. In the basis
    of parent Ritz vectors Q and orthogonal increments Z, Z†HQ measures
    coverage of the parent residual. (HZ)†Q can differ on sampled rows.
    Only their mean enters the Hermitian bordered problem. Return both
    couplings and the joint readouts for frozen out-of-sample checks.

    Across degenerate clusters compare block norms, not individual entries.
    A redundant extension leaves the original Ritz space intact.
    """
    if (
        x.ndim != 2
        or x.dtype not in (torch.float64, torch.complex128)
        or not math.isfinite(origin)
        or not 0 < rtol < 1
        or any(
            v.ndim != 2
            or not v.size(1)
            or v.size(0) != x.size(0)
            or v.device != x.device
            or v.dtype != x.dtype
            for v in (x, hx, extra, h_extra)
        )
        or hx.shape != x.shape
        or h_extra.shape != extra.shape
    ):
        raise ValueError("expected two matching FP64 or complex128 one-hop pairs")
    n, k = x.size(1), extra.size(1)
    rows = thin_factor(torch.cat((x, extra, hx - origin * x, h_extra - origin * extra), 1), group)
    if not torch.isfinite(rows).all():
        raise ArithmeticError("nonfinite Ritz extension")
    parent, added, action = rows.split((n, k, n + k), dim=1)
    white, q, direction, u = _increment(parent, added, rtol)
    energy, rotation = torch.linalg.eigh(herm(q.mH @ (action[:, :n] @ white)))
    old = torch.nn.functional.pad(white @ rotation, (0, 0, 0, k))
    q = q @ rotation
    hq, hu = action @ old, action @ direction
    forward = u.mH @ hq
    reverse = hu.mH @ q
    coupling = (forward + reverse) * 0.5
    top = torch.cat((torch.diag(energy).to(x.dtype), coupling.mH), 1)
    bottom = torch.cat((coupling, herm(u.mH @ hu)), 1)
    extended, mixing = torch.linalg.eigh(torch.cat((top, bottom)))
    return dict(
        energy=energy + origin,
        extended=extended + origin,
        parent=old,
        direction=direction,
        readout=torch.cat((old, direction), 1) @ mixing,
        forward=forward,
        reverse=reverse,
        residual=(hq - q * energy).norm(dim=0),
    )
