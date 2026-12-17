"""Opt-in ST refinement. Exploration, labels and committed reports are separate."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from _st_block import whiten
from _st_confirm import confirm
from _st_evidence import affinity
from _st_fusion import check_nested, fusion, reserve
from _st_readout import locked_frame, paired, physical, trial


def pad(c, n):
    if n < len(c):
        raise ValueError("cannot discard features")
    return torch.nn.functional.pad(c, (0, 0, 0, n - len(c)))


def _span(x, c):
    return c @ whiten(x @ c, truncate=True)[0]


def _extend(x, base, heads, cap):
    if heads is None or not heads.size(1) or base.size(1) >= cap:
        return base
    q = x @ base
    norms = (x @ heads).norm(dim=0)
    h = heads / torch.where(norms > 0, norms, 1)
    for _ in range(2):
        h = h - base @ (q.mH @ (x @ h))
    _, s, v = torch.linalg.svd(x @ h, full_matrices=False)
    k = min(int((s > 1e-8).sum()), cap - base.size(1))
    return torch.cat((base, h @ (v[:k].mH / s[:k])), 1)


def _summary(info):
    return {
        k: info.get(k)
        for k in (
            "dimension",
            "count",
            "near_edge",
            "margin",
            "next_margin",
            "st_margin",
            "st_count",
            "status",
            "skew",
            "exterior",
            "physical_singular",
            "pole_singular",
        )
    }


def _damp(x, c, target, radius):
    # Align the proposal's gauge to that of the incumbent before interpolation.
    base = c @ whiten(x @ c)[0]
    u, s, v = torch.linalg.svd((x @ target).mH @ (x @ base))
    delta = target @ (u @ v) - base
    t = radius / torch.linalg.matrix_norm(x @ delta, ord=2).clamp_min(radius)
    return base + t * delta, s


@dataclass(frozen=True)
class Frame:
    active: torch.Tensor
    report: torch.Tensor
    guards: tuple[torch.Tensor, torch.Tensor]
    source: str = "locator"
    stalls: int = 0

    def embed(self, n):
        lo, hi = self.guards
        return Frame(
            pad(self.active, n),
            pad(self.report, n),
            (pad(lo, n), pad(hi, n)),
            self.source,
            self.stalls,
        )


def labels(data, frame, window, *, switch=False):
    """Choose a proposal source on training rows. Never choose the report here."""
    a = frame.active
    q = frame.report.size(1)
    info = fusion(*(data @ a), window=window, q=q)
    p = a @ info["physical"]
    i = frame.guards[0].size(1)
    if p.size(1) <= i + q:
        raise ArithmeticError("missing upper competitor")
    c = p[:, i : i + q]
    status = info["status"]
    if info["st"] is None:
        match = 0.0
    else:
        st = a @ info["st"]["coeff"]
        match = affinity(data[0] @ c, data[0] @ st)
    discover = frame.stalls >= 2 or match < 0.9 or status != "projected_count_matches"
    source = "physical"
    if switch and discover and info["st"] is not None:
        fold = a @ info["fold"]["coeff"]
        # Prefer labels representing disagreement; no implicit root reassignment.
        if affinity(data[0] @ c, data[0] @ fold) < 0.90:
            c = fold
            source = "fold"
        elif match < 0.90:
            c = a @ info["st"]["coeff"]
            source = "st"
    return torch.cat([p[:, :i], c, p[:, i + q : i + q + 1]], 1), dict(
        label_source=source, discovery=discover, match=match, search=_summary(info)
    )


def _assess(data, readout, old, window):
    e, q, r = physical(data, readout)
    match = affinity(data[0] @ old, q)
    inside = bool(window[0] < e.min() and e.max() < window[1])
    return dict(energy=e, match=match, residual=float(r), inside=inside)


def _margin(data, frame, window, q):
    result = fusion(*(data @ frame), window=window, q=q)
    return result["margin"]


def restart(data, space, keep, explore, recent, window, *, limit, folded=None, checks=()):
    """Construct a restart without mutating any of the incoming parameters."""
    x = data[0]
    q = keep.report.size(1)
    all_locked = torch.cat([keep.report, *keep.guards], 1)
    base = all_locked @ whiten(x @ all_locked)[0]
    if limit < base.size(1):
        raise ArithmeticError("insufficient protected capacity")
    counts = {"protected": base.size(1)}
    for name, heads in (("exploration", explore), ("recent", recent)):
        n = base.size(1)
        base = _extend(x, base, heads, limit)
        counts[name] = base.size(1) - n

    def fill(start):
        # Prefix ordering matters. Do not mix a high-energy buffer into a
        # low-energy competitor merely because both are independent.
        for h in space.split(1, 1):
            if start.size(1) == limit:
                break
            start = _extend(x, start, h, limit)
        return start

    plain = fill(base)
    after = plain
    extra = {}
    if folded is not None and len(checks) >= 2 and base.size(1) < limit:
        test, sv = reserve(x, base, folded, limit)
        if test.size(1) > base.size(1):
            richer = fill(test)
            gains = torch.stack(
                [_margin(d, richer, window, q) - _margin(d, plain, window, q) for d in checks]
            )
            extra.update(difference_singular=sv, gains=gains)
            if gains.min() > 1e-8 and gains.min() > gains.std():
                after = richer
                counts["folded"] = test.size(1) - base.size(1)
    counts["physical"] = after.size(1) - sum(counts.values())
    pre = fusion(*(data @ space), window=window, q=q)
    post = fusion(*(data @ after), window=window, q=q)
    check_nested(post, pre)
    for d in (data, *checks):
        locked = d[0] @ all_locked
        qa = d[0] @ after
        qa = qa @ whiten(qa)[0]
        if (locked - qa @ (qa.mH @ locked)).norm() > 1e-7 * locked.norm():
            raise ArithmeticError("lost a protected direction")
    return after, dict(restart_sources=counts, pre=_summary(pre), post=_summary(post), **extra)


def cycle(
    train,
    frame,
    window,
    draw,
    *,
    directions=None,
    explore=None,
    corrections=None,
    mode="st",
    limit=32,
    protect_fold=False,
    lower=None,
):
    """One transactional readout and restart on an immutable bank.

    draw(role) supplies fresh (physical pair, core size) in the same feature
    gauge. Only a separately confirmed lower space may be locked. A rejected
    attempt cannot overwrite the incumbent or rewind any draws.
    """
    if mode not in ("st", "physical", "fold", "greedy"):
        raise ValueError("unknown proposal")
    x = train[0]
    i = frame.guards[0].size(1)
    old = frame.report
    q = old.size(1)
    a, b = window
    parent = _span(x, frame.active)
    span = _extend(x, parent, directions, x.size(1))
    span = _extend(x, span, explore, x.size(1))
    if lower is not None:
        span = span @ locked_frame(x @ span, (x @ span).mH @ (x @ lower))
        i -= lower.size(1)
        if i < 0:
            raise ValueError("too many locks")
    pre = fusion(*(train @ span), window=window, q=q, interior=True)
    if lower is None:
        check_nested(fusion(*(train @ parent), window=window, q=q), pre)
    space = span @ pre["physical"]
    if space.size(1) <= i + q:
        raise ArithmeticError("insufficient prefix")
    options = {"physical": space[:, i : i + q], "fold": span @ pre["fold"]["coeff"]}
    if pre["st"] is not None:
        options["st"] = span @ pre["st"]["coeff"]
    if mode not in options and mode != "greedy":
        raise ArithmeticError("pole at lower boundary")
    if mode == "greedy":
        mode = min(options, key=lambda k: float(physical(train, options[k])[2]))
    prop = options[mode]
    small, s = _damp(x, old, prop, 0.08)
    proposals = {mode: prop, mode + "_damped": small}
    if corrections:
        proposals.update(corrections)
    screen, _ = draw("screen")
    reports = {name: _assess(screen, c, old, window) for name, c in proposals.items()}
    allowed = [k for k, r in reports.items() if r["inside"] and r["match"] >= 0.9]
    info: dict = dict(
        before=_summary(pre),
        screen=reports,
        angles=s,
        report_source=frame.source,
        status="no_screen_winner",
    )
    new = old
    source = frame.source
    checks = []
    if allowed:
        name = min(allowed, key=lambda k: reports[k]["residual"])
        candidate = proposals[name]
        info["winner"] = name
        for role in ("confirm", "monitor"):
            d, n = draw(role)
            checks.append(d)
            result = confirm(d, n, old, candidate, guards=frame.guards, window=window)
            info[role] = result
            info["status"] = result["status"]
            if result["status"] != "accepted":
                break
            if name.startswith(("st", "fold")):
                objective = "fold" if name.startswith("fold") else "st"
                audit = paired(
                    d,
                    n,
                    old,
                    candidate,
                    objective,
                    (a + b) * 0.5 if objective == "fold" else a,
                    critical=4.0,
                )
                info[role + "_objective"] = audit
                if audit["status"] != "accepted":
                    info["status"] = "objective_" + str(audit["status"])
                    break
        else:
            new = candidate
            source = name
    if protect_fold:
        # These fresh rows decide only on the reservation. Never repurpose
        # the report's confirmation or monitor after seeing their verdicts.
        checks = [draw(role)[0] for role in ("reserve_1", "reserve_2")]
    incumbent = Frame(
        frame.active, new, frame.guards, source, 0 if new is not old else frame.stalls + 1
    )
    if lower is not None:
        space = torch.cat([lower, space], 1)
    # Include all unconfirmed boundary competitors before low-priority fillers.
    width = frame.guards[0].size(1) + q + 2
    watch = space[:, :width]
    high = torch.cat([watch, explore], 1) if explore is not None else watch
    active, meta = restart(
        train,
        space,
        incumbent,
        high,
        directions,
        window,
        limit=limit,
        folded=options["fold"] if protect_fold else None,
        checks=checks,
    )
    info.update(meta, report_source=source)
    return Frame(active, new, frame.guards, source, incumbent.stalls), info


def fixed_readouts(data, frame, window):
    """Development comparison on identical input rows and a single active span."""
    x = data[0]
    a = frame.active
    c = frame.report
    a = a @ whiten(x @ a)[0]
    z = (x @ a).mH @ (x @ c)
    if not torch.allclose(x @ a @ z, x @ c, atol=1e-8, rtol=1e-8):
        raise ArithmeticError("inactive incumbent")
    info = fusion(*(data @ a), window=window, q=c.size(1), interior=True)
    ans = {}
    for k in ("fold", "st"):
        omega = window[0] if k == "st" else sum(window) * 0.5
        sr, desc = trial(
            data @ a,
            z,
            mode=k,
            shift=omega,
            metric="shifted" if k == "st" else "center",
            radius=0.08,
        )
        if sr is not None:
            ans[k + "_sr"] = a @ sr
        if info[k] is not None:
            ans[k] = a @ info[k]["coeff"]
            ans[k + "_limited"] = _damp(x, c, ans[k], 0.08)[0]
    ans["bridge"] = a @ info["bridge"]["coeff"]
    return ans


def joint_step(
    data, frame, window, draw, *, new_index, probe_index, mode="st", protect_fold=False, limit=32
):
    """Use the complete dormant bank for projection, then a bounded search.

    The immutable new bank is [old, prediction, independent probes]. Only
    physical training rows determine projections and trust-region proposals.
    """
    from _st_block import herm
    from _st_correction import fit_correction, fixed_gain
    from _st_residual import fit_extension, ritz_coupling

    if not 0 < new_index < probe_index <= data.size(-1) or len(frame.report) != new_index:
        raise ValueError("unexpected innovation layout")
    bank = data[:, :, :new_index]
    extra = data[:, :, new_index:probe_index]
    anchor = frame.report @ whiten(bank[0] @ frame.report)[0]
    q, hq = bank @ anchor
    theta = herm(q.mH @ hq)
    residual = hq - q @ theta
    ext = fit_extension(bank[0], extra[0], residual)
    coupling = ritz_coupling(bank[0], bank[1], extra[0], extra[1], origin=window[0])
    fit = fit_correction(bank, extra, anchor, theta, mu=1e-3)
    n = data.size(-1)
    embedding = frame.embed(n)
    proposals = {}
    diagnostics: dict = dict(
        innovation=ext[2],
        coupling=coupling["forward"],
        reverse=coupling["reverse"],
        projection_before=ext[0],
        projection_after=ext[1],
        anchor=anchor,
        theta=theta,
    )
    directions = None
    if fit is not None:
        directions = pad(fit.direction, n)
        for step in (0.25, 0.5, 1.0):
            proposals[f"anchored_{step}"] = pad(fit.readout(anchor, step), n)
        diagnostics.update(
            direction=fit.direction,
            step=fit.step,
            singular=fit.singular,
            training_gain=fixed_gain(bank, extra, anchor, theta, fit),
        )
    explore = None
    if probe_index < n:
        # Reveal rank against ALL columns, including the proposed correction.
        z = data[0]
        from _st_block import thin_factor
        from _st_residual import _increment

        r = thin_factor(z)
        explore = _increment(r[:, :probe_index], r[:, probe_index:], 1e-9)[2]
        diagnostics.update(discovery_rank=explore.size(1), explore=explore)
    candidate, details = cycle(
        data,
        embedding,
        window,
        draw,
        directions=directions,
        explore=explore,
        corrections=proposals,
        mode=mode,
        protect_fold=protect_fold,
        limit=limit,
    )
    details.update(diagnostics)
    return candidate, details
