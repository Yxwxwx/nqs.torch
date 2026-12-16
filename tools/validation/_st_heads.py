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
    They share the feature budget, quadrature and active rank cap.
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
        history.append(record)
        if k == rounds:
            break
        focus = slice(max(0, first - 1), stop)
        labels = response_labels(r[:, focus], e[focus], diagonal, damping, include_raw=include_raw)
        target = labels - x @ (x.mH @ labels)
        norms = target.norm(dim=0)
        if not (norms > 1.0e-12).any():
            # A zero diagonal filter can hide a nonzero raw direction.
            labels = r[:, focus]
            target = labels - x @ (x.mH @ labels)
            norms = target.norm(dim=0)
            if not (norms > 1.0e-12).any():
                record["stop"] = "stationary"
                break
            record["raw_fallback"] = True
        priority = (target / norms.clamp_min(1.0e-12)).norm(dim=1)
        fn, hidden = features(priority)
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
        space = space.transform(t)
        space.parts.append((fn, torch.nn.functional.pad(w @ z, (keep, 0))))
        block = block @ t + torch.nn.functional.pad(new @ z, (keep, 0))
        record.update(
            prediction_error=error,
            hidden=hidden.shape[1],
            added=rank,
            retained=keep,
            fit_rtol=fit_rtol,
            readout_norm=torch.linalg.matrix_norm(w @ z),
        )
    return space, block, history
