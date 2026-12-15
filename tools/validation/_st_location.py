"""Validation-only guarded Ritz subspaces with independent window and ordinal diagnostics."""

from __future__ import annotations

import numpy as np
from _st_prior import Exhausted, SpectrumProposal, Support, group
from _st_tracking import normalized, orthogonal, principal


def spaces(left, right, k):
    if left.vectors is None or right.vectors is None:
        raise ValueError("missing Ritz columns")
    rows = sorted(set(left.configurations) | set(right.configurations))
    ix = {r: i for i, r in enumerate(rows)}

    def aligned(prop):
        if prop.vectors.shape[1] < k + 2:
            raise ValueError("missing protection")
        x = np.zeros((len(rows), k + 2), dtype=prop.vectors.dtype)
        x[[ix[r] for r in prop.configurations]] = prop.vectors[:, : k + 2]
        return x

    return rows, aligned(left), aligned(right)


def local_evidence(left, right, k, *, count_supported=False, cut=0.9):
    """Agreement cannot detect a common missing lower root without a separate count."""
    if k < 1 or min(left.shape[1], right.shape[1]) <= k + 1:
        return dict(status="missing_guard", supported=False)
    if left.shape[0] != right.shape[0] or not 0 < cut <= 1:
        raise ValueError("incompatible spaces or principal cosine threshold")
    # The three overlapping subwindows alone do not detect a guard that
    # duplicates a far-away lower state.
    try:
        left, right = (normalized(x[:, : k + 2]) for x in (left, right))
    except ValueError:
        return dict(status="invalid_column", supported=False)
    if any(orthogonal(x)[0].shape[1] != k + 2 for x in (left, right)):
        return dict(status="missing_rank", supported=False)
    result = {}
    good = True
    for name, idx in (
        ("prefix", slice(0, k)),
        ("local", slice(k - 1, k + 2)),
        ("guard", slice(k + 1, k + 2)),
    ):
        a, b = left[:, idx], right[:, idx]
        p = principal(a, b)
        result[name] = p
        good &= p["ranks"] == [a.shape[1]] * 2 and min(p["cosines"]) >= cut
    overlap = abs(np.vdot(left[:, k], right[:, k])) ** 2
    matched = bool(good and overlap >= 0.9)
    good = matched and count_supported
    return dict(
        **result,
        overlap=float(overlap),
        geometric_match=matched,
        count_supported=count_supported,
        supported=good,
        status="empirical" if good else "identity_unresolved",
    )


def widths(levels, sigma, k):
    values = np.array(levels)
    errors = np.array(sigma)
    if (
        values.ndim != 1
        or values.shape != errors.shape
        or not np.isfinite(values).all()
        or not np.isfinite(errors).all()
        or len(values) < k + 2
        or k < 1
        or (np.diff(values) < 0).any()
        or (errors < 0).any()
    ):
        raise ValueError("incomplete or unordered projected spectrum")
    pad = max(1e-8, 0.05 * (values[k] - values[k - 1]))
    lower = values - 2 * errors
    upper = values + 2 * errors
    return dict(
        pad=float(pad),
        lower=lower.tolist(),
        upper=upper.tolist(),
        below=float(lower[k] - upper[k - 1] - 2 * pad),
        above=float(lower[k + 1] - upper[k] - 2 * pad),
        unilateral=float(lower[k] - values[k - 1] - 2 * pad),
    )


def priority(values, sigma, mode, k, previous=None):
    """Select whole overlapping clusters. Only gaps outside a cluster enter its score."""
    if mode == "diag_pair":
        return [k - 1, k]
    if mode == "local":
        return [k - 1, k, k + 1]
    if mode == "protected":
        return list(range(k + 2))
    if mode != "adaptive":
        raise ValueError("unknown column schedule")
    p = max(1e-8, 0.05 * (values[k] - values[k - 1]))
    clusters = [[0]]
    for i, g in enumerate(np.diff(values)):
        if g <= p + 2 * (sigma[i] + sigma[i + 1]):
            clusters[-1].append(i + 1)
        else:
            clusters.append([i + 1])

    def score(ids):
        a, b = ids[0], ids[-1]
        gaps = [values[a] - values[a - 1]] if a else []
        if b + 1 < len(values):
            gaps.append(values[b + 1] - values[b])
        divisor = max(p, min(gaps, default=p))
        drift = 0 if previous is None else max(abs(previous[ids] - values[ids]))
        return max(max(sigma[ids]), drift) / divisor

    return max(clusters, key=score)


def project_roots(h, initial, k, two_s, budget, mode):
    search = Support(h, budget, two_s)
    output = SpectrumProposal("budget_exhausted", root=k, costs=search.cost)
    try:
        groups = sorted(set(map(group, initial)))
        search.append(search.explicit_basis(groups, budget.columns))
        if set(groups) != search.explicit:
            raise Exhausted("seed_columns")
        previous = None
        for _ in range(budget.rounds + 1):
            u, y, hy = search.levels()
            if len(u) < k + 2:
                raise Exhausted("missing_guard")
            levels = u[: k + 2]
            s = np.linalg.norm(hy[:, : k + 2] - y[:, : k + 2] * levels, axis=0)
            next_ids = priority(levels, s, mode, k, previous)
            w = widths(levels, s, k)
            output.history.append(
                dict(
                    columns=len(u),
                    levels=levels.tolist(),
                    sigma=s.tolist(),
                    next_roots=next_ids,
                    window=w,
                    cost=search.cost.copy(),
                )
            )
            output.configurations = tuple(search.rows)
            output.vectors = y[:, : k + 2]
            output.omega = float((levels[k] + levels[k - 1]) / 2)
            if w["below"] > 0 and w["above"] > 0:
                output.status = "ready"
                # Further preconditioning of exhausted Krylov directions can amplify
                # spin leakage. Stop when both protected intervals are separated.
                if max(s[k - 1 : k + 2]) < 0.05 * min(np.diff(levels[k - 1 : k + 2])):
                    break
            else:
                output.status = "window_unresolved"
            room = budget.columns - len(u)
            if not room or len(output.history) > budget.rounds:
                break
            if len(next_ids) > room:
                break
            previous = levels
            search.expand("diag_pair", k, u, y, hy, room, roots=next_ids)
    except Exhausted as exc:
        output.status = str(exc)
    return output


def refine_anchor(h, initial, k, plan, witness, budget):
    """Retry weak references with a deeper pair search and a separate protected subspace."""
    from dataclasses import replace
    from time import perf_counter

    if witness is None or witness.trusted:
        return plan, witness
    t = perf_counter()
    two_s = h.space.fermion_layout[2]
    pair = project_roots(h, initial, k, two_s, budget, "diag_pair")
    remaining = budget.seconds - (perf_counter() - t)
    if remaining <= 0:
        return dict(plan, refinement="timeout"), witness
    guard = project_roots(h, initial, k, two_s, replace(budget, seconds=remaining), "local")
    record: dict = dict(pair=pair.history, guard=guard.history, seconds=perf_counter() - t)
    result = dict(plan, refinement=record)
    if not pair.history or not guard.history or record["seconds"] > budget.seconds:
        return result, witness
    rows, left, right = spaces(pair, guard, k)
    geometry = local_evidence(left, right, k, count_supported=plan["status"] == "ready")
    record.update(geometry=geometry)
    checks = []
    for search in (pair, guard):
        a = search.history[-1]
        checks.append((a["levels"][k - 1], a["levels"][k], a["sigma"][k]))
    if not geometry["supported"] or not all(
        lo < plan["omega"] < hi and sigma < (hi - lo) / 2 for lo, hi, sigma in checks
    ):
        return result, witness

    def column(vec):
        return dict(zip(rows, vec.tolist(), strict=True))

    return result, replace(
        witness,
        trusted=True,
        coefficients=column(left[:, k]),
        second=column(right[:, k]),
        checks=tuple(checks),
        competitors=(column(right[:, k - 1]), column(right[:, k + 1])),
    )
