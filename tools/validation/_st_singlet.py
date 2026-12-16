"""Spin inversion for spin-pure singlets in the spatial electron basis."""

from __future__ import annotations

import torch

from nqs_torch.local_energy._api import _unique_state_rows


def singlet_orbits(x):
    """Return observed representatives, inverse indices and relative signs.

    A pi rotation about y interchanges alpha and beta with a minus on one
    spin. Pairs are invariant. A singlet with 2n singles therefore changes
    by (-1)**n under exchange of all single occupations, without conjugation.
    Ms=0 alone does not imply this relation. The caller must establish S=0.
    """
    if x.ndim != 2 or not x.numel() or x.dtype != torch.long:
        raise ValueError("expected nonempty int64 spatial occupations")
    single = (x == 1) | (x == 2)
    if not ((x >= 0) & (x <= 3)).all() or ((x == 1).sum(1) != (x == 2).sum(1)).any():
        raise ValueError("expected spatial rows in the Ms=0 sector")
    first = single.long().argmax(1, keepdim=True)
    flip = x.gather(1, first).flatten() == 2
    canonical = torch.where(flip[:, None] & single, 3 - x, x)
    keys, inverse = _unique_state_rows(canonical, (4,) * x.shape[1], "auto")
    inverse = inverse.flatten()
    # Prefer the canonical row if present, but never invent an observation.
    priority = torch.arange(len(x), device=x.device) + len(x) * flip.long()
    best = priority.new_full((len(keys),), 2 * len(x))
    reps = best.scatter_reduce_(0, inverse, priority, "amin") % len(x)
    odd = (single.sum(1) & 2) != 0
    sign = torch.where(odd & (flip != flip[reps[inverse]]), -1, 1)
    return reps, inverse, sign


def singlet_pivots(x, priority, used, count):
    """Spend the feature budget on distinct local spin rays first.

    Inverted singlet prototypes are collinear at fixed charge. Their radial
    extensions to *other* charges can differ. This is a selection heuristic,
    not an identity for discarding already trained features.
    """
    from _st_heads import residual_pivots

    if (
        priority.shape != (len(x),)
        or not priority.is_floating_point()
        or not torch.isfinite(priority).all()
        or used.shape != priority.shape
        or used.dtype != torch.bool
        or not 0 < count <= len(x)
    ):
        raise ValueError("invalid singlet pivot budget or history")
    reps, inverse, _ = singlet_orbits(x)
    peak = priority.new_full((len(reps),), -torch.inf).scatter_reduce_(0, inverse, priority, "amax")
    seen = inverse.new_zeros(len(reps)).scatter_reduce_(0, inverse, used.long(), "amax")
    selected = reps[residual_pivots(peak, seen.bool(), min(count, len(reps)))]
    if len(selected) == count:
        return selected
    extra = priority.index_fill(0, selected, -torch.inf).topk(count - len(selected)).indices
    return torch.cat((selected, extra))
