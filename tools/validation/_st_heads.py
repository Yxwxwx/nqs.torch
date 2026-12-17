"""Residual-driven neural features with bounded active rank and ket replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from _st_block import extract, whiten
from _st_radial import fit_targets, response_labels


def residual_pivots(priority, used, count):
    """Retain room for new centers while revisiting unresolved residuals.

    Reserve half of the block for the strongest unused centers, if available.
    The rest competes on current priority alone. The caller owns the history
    mask and updates it only after accepting the selected features.
    """
    if (
        priority.ndim != 1
        or used.shape != priority.shape
        or used.dtype != torch.bool
        or not 0 < count <= len(priority)
        or not priority.is_floating_point()
        or not torch.isfinite(priority).all()
    ):
        raise ValueError("expected finite priorities, a boolean history and a valid block size")
    reserve = count // 2
    candidates = priority.masked_fill(used, -torch.inf).topk(reserve)
    fresh = candidates.indices[candidates.values.isfinite()]
    other = priority.index_fill(0, fresh, -torch.inf).topk(count - len(fresh))
    return torch.cat((fresh, other.indices))


def _independent_units(x, hidden, count, core, rtol):
    """Probe a stationary span using normalized hidden units on the same rows.

    Pivot on the mass outside the current span. Limit the total leverage
    of each stochastic row as in the signed fit. This is a training
    heuristic only. Every chosen unit is replayed through the full H.
    """
    if not 0 < rtol < 1 or (core is not None and not 0 <= core <= len(x)):
        raise ValueError("invalid rank tolerance or core size")
    if not hidden.shape[1]:
        return hidden.new_empty((0, 0)), []
    scale = hidden.norm(dim=0)
    if not torch.isfinite(scale).all():
        raise ArithmeticError("nonfinite hidden feature norm")
    p = hidden / torch.where(scale > 0, scale, 1.0)
    for _ in range(2):
        p -= x @ (x.mH @ p)
    indices = []
    tail = len(x) if core is None else core
    budget = (1 / 16 - x[tail:].abs().square().sum(1)).clamp_min(0)
    for _ in range(min(count, hidden.shape[1])):
        mass = p.norm(dim=0).square()
        if len(budget):
            unsafe = p[tail:].abs().square() > (budget[:, None] + 1.0e-12) * mass
            mass = mass.masked_fill(unsafe.any(0), 0)
        i = int(mass.argmax())
        if not mass[i] > rtol**2:
            break
        indices.append(i)
        unit = p[:, i : i + 1] / mass[i].sqrt()
        budget = (budget - unit[tail:, 0].abs().square()).clamp_min(0)
        p.addmm_(unit, unit.mH @ p, alpha=-1)
    w = hidden.new_zeros((hidden.shape[1], len(indices)))
    if indices:
        cols = torch.arange(len(indices), device=w.device)
        w[indices, cols] = scale[indices].reciprocal().to(w.dtype)
    return w, indices


@dataclass
class ResidualSpace:
    """Each pair is a frozen feature function and its *current* readout.

    Previous residual labels and Hamiltonian rows are unnecessary at
    inference. Truncation changes only small coefficient matrices.
    """

    parts: list[tuple[Callable, torch.Tensor]]

    def __call__(self, x):
        first, *rest = self.parts
        y = first[0](x) @ first[1]
        for fn, coeff in rest:
            y = y + fn(x) @ coeff
        return y

    def transform(self, t):
        return ResidualSpace([(fn, c @ t) for fn, c in self.parts])


def learn_columns(
    data,
    initial,
    request,
    *,
    features,
    measure,
    diagonal,
    rounds,
    limit,
    damping=0.02,
    fit_rtol=1.0e-8,
    core=None,
    ridge=0.0,
    include_raw=False,
    save_maps=False,
    stop_before_growth=None,
):
    """Grow an active space from fresh, replayable signed predictions.

    features(priority) creates new hidden units and returns their weighted
    values on the current centers. measure(fn) evaluates the learned heads
    on full bra rows. Both callbacks use the same immutable quadrature.
    Calls to measure never receive Hamiltonian-applied labels. fit_rtol is
    the relative resolution of the hidden feature fit. A finite quadrature
    may require a coarser resolution than a full sum. If core is given,
    rows before core are deterministic and the remainder are IID draws.
    Restrict new readouts before fitting to prevent one draw from dominating.
    A positive ridge uses a regularized wide feature fit in normalized
    coordinates. The default retains the rank-truncated SVD.
    With request=None only the lowest variational state supplies labels,
    so an independent ground run can start from a single neural column.
    To continue after changing the row measure, pass the previous
    ResidualSpace and its two channels on the new measure. Fold the new
    whitening into the saved readouts without nesting the networks.
    With include_raw, fit the unscaled and damped residuals simultaneously.
    stop_before_growth may stop at a complete, replayable Ritz frame.
    With save_maps, retain the input whitening and per-step maps from the
    untruncated bank for offline replay. No ket table or image is copied.
    They share the feature budget, quadrature and active rank cap.
    If all labels vanish, probe independent hidden units before stopping.
    The callback receives uniform priority in that case.
    """
    if damping <= 0 or rounds < 0 or limit < 2:
        raise ValueError("invalid response budget")
    t, _ = whiten(data[0], truncate=True)
    if t.shape[1] > limit:
        raise ValueError("initial rank exceeds budget")
    space = (
        initial.transform(t)
        if isinstance(initial, ResidualSpace)
        else ResidualSpace([(initial, t)])
    )
    block = data @ t
    history = []
    for k in range(rounds + 1):
        spec = extract(*block)
        space = space.transform(spec.coeff)
        block = block @ spec.coeff
        x, hx = block
        e = spec.energy
        first, last = (0, 0) if request is None else request.interval(e)
        stop = 1 if request is None else last + 2
        if last < first or stop > len(e):
            raise ArithmeticError("missing response guard")
        r = hx - x * e
        record: dict = dict(iteration=k, energy=e, residual=r.norm(dim=0), rank=len(e))
        if save_maps:
            record["ritz_map"] = spec.coeff
            if k == 0:
                record["input_map"] = t
        history.append(record)
        if k == rounds:
            break
        if stop_before_growth is not None and stop_before_growth(k):
            record["stop"] = "growth budget"
            break
        if stop >= limit:
            record["stop"] = "no room beyond the guard"
            break
        focus = slice(max(0, first - 1), stop)
        labels = response_labels(r[:, focus], e[focus], diagonal, damping, include_raw=include_raw)
        target = labels - x @ (x.mH @ labels)
        norms = target.norm(dim=0)
        if norms.amax() <= 1.0e-12:
            # A zero diagonal filter can hide a nonzero raw direction.
            labels = r[:, focus]
            target = labels - x @ (x.mH @ labels)
            norms = target.norm(dim=0)
            record["raw_fallback"] = True
        if not torch.isfinite(norms).all():
            raise ArithmeticError("nonfinite response norm")
        stationary = bool(norms.amax() <= 1.0e-12)
        priority = (
            norms.new_ones(len(x))
            if stationary
            else (target / norms.clamp_min(1.0e-12)).norm(dim=1)
        )
        fn, hidden = features(priority)
        if stationary:
            w, ids = _independent_units(x, hidden, min(stop, limit - stop), core, fit_rtol)
            record["independent_units"] = ids
            if not ids:
                record["stop"] = "no supported independent feature"
                break
            against = -x.mH @ (hidden @ w)
        else:
            try:
                against, w, error = fit_targets(
                    x,
                    hidden,
                    labels,
                    rtol=fit_rtol,
                    core=core,
                    ridge=ridge,
                )
            except ArithmeticError:
                record["stop"] = "no independent hidden feature"
                break
            record["prediction_error"] = error
        # Train on centers; apply H only to the frozen prediction.
        new = measure(lambda z: fn(z) @ w)
        if not torch.allclose(new[0], hidden @ w, rtol=1.0e-8, atol=1.0e-10):
            raise ArithmeticError("neural prediction did not replay on centers")
        for _ in range(2):
            against = against - x.mH @ (x @ against + new[0])
        pred = x @ against + new[0]
        _, s, vh = torch.linalg.svd(pred, full_matrices=False)
        rank = min(int((s > 1.0e-10 * s[0].clamp_min(1.0)).sum()), limit - stop)
        if rank <= 0:
            record["stop"] = "no independent residual direction"
            break
        z = vh[:rank].mH / s[:rank]
        keep = min(len(e), limit - rank)
        t = torch.cat([torch.eye(len(e), device=x.device, dtype=x.dtype)[:, :keep], against @ z], 1)
        if save_maps:
            record.update(hidden_map=w, projected=against, innovation_map=z)
        space = space.transform(t)
        space.parts.append((fn, torch.nn.functional.pad(w @ z, (keep, 0))))
        block = block @ t + torch.nn.functional.pad(new @ z, (keep, 0))
        record.update(
            hidden=hidden.shape[1],
            added=rank,
            retained=keep,
            fit_rtol=fit_rtol,
            readout_norm=torch.linalg.matrix_norm(w @ z),
        )
    return space, block, history


def growth_maps(history):
    """Yield pre/post restart readouts in the cumulative bare prediction basis.

    Rows of these maps address [initial, hidden_1 @ w_1, ...]. Thus even
    directions later removed by truncation can be re-evaluated on unseen
    kets without rerunning a fit or using sampled rows as wavefunctions.
    """
    if not history or "input_map" not in history[0]:
        raise ValueError("learn_columns(..., save_maps=True) required")
    current = history[0]["input_map"]
    for record in history:
        current = current @ record["ritz_map"]
        if "hidden_map" not in record:
            yield current, current
            return
        k = record["hidden_map"].size(1)
        keep = record["retained"]
        extended = torch.nn.functional.pad(current, (0, 0, 0, k))
        pred = torch.eye(k, device=current.device, dtype=current.dtype)
        augmented = torch.cat([current @ record["projected"], pred], 0)
        increment = augmented @ record["innovation_map"]
        before = torch.cat([extended, increment], 1)
        current = torch.cat([extended[:, :keep], increment], 1)
        yield before, current
