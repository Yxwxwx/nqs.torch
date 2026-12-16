"""Keep lower-edge placement, target identity and window coverage separate."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
from _st_block import extract, herm, inertia, readout_limits, whiten
from _st_readout import deletions


@dataclass(frozen=True)
class Request:
    roots: tuple[int, ...] = ()
    window: tuple[float, float] | None = None

    def __post_init__(self):
        if not self.roots and self.window is None:
            raise ValueError("provide roots or an open interval")
        if (
            any(type(i) is not int or i < 0 for i in self.roots)
            or tuple(sorted(set(self.roots))) != self.roots
        ):
            raise ValueError("roots must be strictly increasing nonnegative integers")
        if self.window is not None:
            a, b = self.window
            if not (isfinite(a) and isfinite(b) and a < b):
                raise ValueError("invalid energy window")

    def interval(self, e):
        if self.roots:
            return self.roots[0], self.roots[-1]
        if self.window is None:
            raise ValueError("missing window")
        a, b = self.window
        return int((e <= a).sum()), int((e < b).sum()) - 1


def affinity(a, b):
    if a.shape[1] != b.shape[1]:
        return 0.0
    if not a.shape[1]:
        return 1.0
    p = a @ whiten(a)[0]
    q = b @ whiten(b)[0]
    return float(torch.linalg.svdvals(p.mH @ q)[-1].square())


def _apply(data, coeff):
    dtype = torch.promote_types(data.dtype, coeff.dtype)
    return data.to(dtype) @ coeff.to(dtype)


def statistics(data, coeff, core, *, window=None) -> dict:
    """Check *frozen* columns on a fresh measure; also extract local physical Ritz values."""
    fixed = _apply(data, coeff)
    x, hx = fixed
    mass = x.abs().square()
    norm = mass.sum(0).sqrt()
    raw = (x.conj() * hx).sum(0) / norm.square()
    residual = (hx - x * raw.real).norm(dim=0) / norm
    ess = mass.sum(0).square() / mass.square().sum(0)
    tail = mass[core:]
    tail_ess = tail.sum(0).square() / tail.square().sum(0).clamp_min(1.0e-300)

    def measure(b):
        spec = extract(*b, origin=raw.real.mean(), required=coeff.shape[1])
        u = spec.coeff
        q, y = b @ u
        sr = (y - q * spec.energy).norm(dim=0)
        local = (b[0].conj() * b[1]).sum(0).real / b[0].abs().square().sum(0)
        return torch.stack([local, spec.energy, sr]), u

    vals, u = measure(fixed)
    copies = []
    min_match = 1.0
    inside = []
    lower = []
    for part in [fixed, *deletions(fixed, core)]:
        stat, rot = measure(part)
        copies.append(stat)
        # Measure each rotation on the same original rows. A swap is visible
        # in the diagonal even when the spanned cluster has not changed.
        a = x @ u
        b = x @ rot
        overlap = (a.mH @ b).abs() / b.norm(dim=0)
        min_match = min(min_match, float(overlap.diagonal().square().min()))
        if window is not None:
            _, count = inertia(part[0], part[1], window)
            lower.append(count)
            inside.append(int(((window[0] < stat[1]) & (stat[1] < window[1])).sum()))
    radius = (
        torch.stack(copies[1:]).std(0, correction=0) * sqrt(15) * 2.13145
        if len(copies) > 1
        else torch.zeros_like(vals)
    )
    return dict(
        energy=raw.real,
        imaginary=raw.imag if raw.is_complex() else torch.zeros_like(raw),
        residual=residual,
        ess=ess,
        tail_ess=tail_ess,
        tail_fraction=tail.sum(0) / mass.sum(0),
        ritz=vals[1],
        ritz_residual=vals[2],
        radius=radius[0],
        ritz_radius=radius[1],
        delete_overlap=min_match,
        n_inside=inside,
        negative=lower,
    )


def _bank_counts(data, core, a, b):
    """Veto missed roots in the entire frozen feature bank, including cross terms.

    D = (H-b)X. On exact rows Herm(X†D) counts directions below b,
    and D†D + (b-a) Herm(X†D) counts directions inside (a,b).
    Neither requires inverting X†X or dropping action on sampled nodes.
    Reuse each stratum's Gram for all leave-block-out estimates.
    """
    x, hx = data
    n = x.shape[1]
    joint = torch.cat((x, hx - b * x), dim=1)
    scale = joint.norm(dim=0).reshape(2, n).norm(dim=0)
    joint = joint / torch.where(scale > 0, scale, 1.0).repeat(2)
    gram = joint[:core].mH @ joint[:core]
    tail = joint[core:]
    copies = []
    if len(tail):
        blocks = tail.reshape(16, -1, 2 * n)
        pieces = blocks.mH @ blocks
        random = pieces.sum(0)
        copies = list(gram + (random - pieces) * (16 / 15))
        gram = gram + random
    g = torch.stack([gram, *copies])
    upper = herm(g[:, :n, n:])
    forms = {"below_upper": upper}
    if a is not None:
        forms["below_lower"] = upper + (b - a) * g[:, :n, :n]
        forms["inside"] = g[:, n:, n:] + (b - a) * upper
    counts = {}
    for key, form in forms.items():
        eigen = torch.linalg.eigvalsh(herm(form))
        if not eigen.isfinite().all():
            raise ArithmeticError("nonfinite bank inertia")
        tol = 1.0e-12 * eigen.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        counts[key] = (eigen < -tol).sum(1).tolist()
    return counts


def locate(request, fit, checks, core, *, method="ritz", origin=0.0, probe=None, basis=None):
    """Fit once; verify twice. No knowledge of the exact root count is assumed."""
    if len(checks) != 2:
        raise ValueError("two independent physical validations required")
    needed = (request.roots[-1] + 2) if request.roots else 1
    validation = checks
    if basis is not None:
        fit = _apply(fit, basis)
        checks = [_apply(d, basis) for d in checks]
    spec = extract(*fit, origin=origin, required=needed, method=method)
    e = spec.energy.real
    first, last = request.interval(e)
    if last < first or last + 1 >= len(e):
        raise ArithmeticError("no candidate or upper guard in response space")
    stop = last + 2
    c = spec.coeff[:, :stop]
    reasons = []
    if not spec.usable:
        reasons.append("complex_or_defective_low_root")
    if (
        not request.roots
        and method == "ls"
        and not extract(*fit, origin=origin, required=stop, method=method).usable
    ):
        reasons.append("unresolved_window_spectrum")
    # The fit and its deletion versions use the same representation.
    shifts = []
    rank_stable = True
    common = 1.0
    for part in deletions(fit, core):
        try:
            other = extract(*part, origin=origin, method=method, required=stop)
            if not other.usable or len(other.energy) != len(e):
                rank_stable = False
                break
            f = fit[0].to(c.dtype)
            for span in [slice(first), slice(first, last + 1)]:
                common = min(common, affinity(f @ c[:, span], f @ other.coeff[:, span]))
            shifts.append(other.energy[:stop].real)
        except ArithmeticError:
            rank_stable = False
            break
    if not rank_stable:
        reasons.append("deletion_rank_or_spectrum")
    if common < 0.99:
        reasons.append("unstable_subspace")
    drift = (torch.stack(shifts) - e[:stop]).abs().amax(0) if shifts else torch.zeros_like(e[:stop])
    prelim = [statistics(data, c, core) for data in checks]
    lo, hi = [], []
    agreement = 1.0
    for d, full, stats in zip(checks, validation, prelim, strict=True):
        radius = 2 * stats["residual"] + stats["radius"] + drift + stats["imaginary"].abs()
        lo.append(stats["energy"] - radius)
        hi.append(stats["energy"] + radius)
        if len(d[0]) > core and ((stats["tail_ess"] < 8) & (stats["tail_fraction"] > 0.01)).any():
            reasons.append("insufficient_tail_support")
        if probe is not None:
            dtype = torch.promote_types(c.dtype, probe.dtype)
            candidate = _apply(d[0], c.to(dtype))
            independent = _apply(full[0], probe.to(dtype))
            for span in [slice(first), slice(first, last + 1)]:
                agreement = min(
                    agreement,
                    affinity(candidate[:, span], independent[:, span]),
                )
    if probe is None or agreement < 0.99:
        reasons.append("independent_direction_missing")
    low, high = torch.stack(lo).amin(0), torch.stack(hi).amax(0)
    first_low = float(low[first : last + 1].min())
    last_high = float(high[first : last + 1].max())
    above = float(low[last + 1])
    below = float(high[:first].max()) if first else None
    upper = last_high < above
    lower = below is not None and below < first_low
    if request.window is not None:
        a, b = request.window
        lower = first_low > a and (below is None or below < a)
        upper = last_high < b < above
    else:
        a = (
            (
                (below + first_low) * 0.5
                if below is not None and lower
                else float((e[first - 1] + e[first]) * 0.5)
            )
            if first
            else None
        )
        b = (last_high + above) * 0.5 if upper else float((e[last] + e[last + 1]) * 0.5)
    if not lower and (first or request.window is not None):
        reasons.append("lower_edge")
    if not upper:
        reasons.append("upper_guard")
    if a is not None and (a >= b or not first or not e[first - 1] < a < e[first]):
        if request.window is None or first:
            reasons.append("invalid_shift")
    if (
        request.window is not None
        and a is not None
        and request.roots
        and not ((e[first : last + 1] > a) & (e[first : last + 1] < b)).all()
    ):
        reasons.append("request_conflict")
    count = []
    if a is not None and a < b:
        for d, full in zip(checks, validation, strict=True):
            # Lock the full retained span before testing for additional negative directions.
            count.append(statistics(d, spec.coeff, core, window=(a, b)))
            if basis is not None and probe is not None:
                count.append(statistics(full, probe, core, window=(a, b)))
    q = last - first + 1
    # Search and probe can both miss the same competitor. The unrestricted
    # bank is fixed before validation. Its counts only veto, never certify.
    bank = [_bank_counts(d, core, a, b) for d in validation] if a is None or a < b else []
    if request.roots:
        if any(max(r.get("below_lower", [0])) > first for r in bank):
            reasons.append("additional_lower_direction")
        if any(max(r["below_upper"]) > last + 1 for r in bank):
            reasons.append("additional_prefix_direction")
    least = min((min(r["negative"]) for r in count), default=0)
    excess = any(max(r["negative"]) > q for r in count) or any(
        max(r.get("inside", [0])) > q for r in bank
    )
    if excess:
        reasons.append("extra_negative_direction")
    stable = least == q and not excess and all(n == q for r in count for n in r["n_inside"])
    if count and any(n > q for r in count for n in r["n_inside"]):
        reasons.append("additional_competitor")
    if not request.roots and not stable:
        reasons.append("unresolved_count")
    # The optimizer may use the entire bank, including columns outside
    # the search basis. A bound for the smaller span would be misleading.
    floors, limits = [], []
    interval = (a, b) if a is not None and a < b else None
    for block in validation:
        try:
            floor, limit = readout_limits(block[0], block[1], q, interval)
        except ArithmeticError:
            floor, limit = None, None
        floors.append(floor)
        limits.append(limit)
    report = dict(
        requested_roots=list(request.roots),
        computed_roots=list(range(first, last + 1)),
        search_rank=len(e),
        optimized_rank=q,
        readout_residual_floor=floors,
        shifted_readout_limits=limits,
        window=(a, b) if a is not None else None,
        omega=a,
        count_lower=least,
        count_status="empirical" if stable and not reasons and basis is not None else "unresolved",
        ordinal_status="unresolved" if reasons or not request.roots else "empirical",
        identity_status="unresolved" if reasons else "empirical",
        role="native_probe" if reasons else "native_auto",
        reasons=sorted(set(reasons)),
        lower_supported=lower,
        upper_supported=upper,
        intervals=torch.stack((low, high)),
        deletion_affinity=common,
        probe_affinity=agreement,
        validation=prelim,
        n_inside=[r["n_inside"] for r in count],
        negative=[r["negative"] for r in count],
        bank_counts=bank,
    )
    return spec, report
