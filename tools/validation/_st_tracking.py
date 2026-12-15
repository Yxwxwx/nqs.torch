"""Root competition in a common orbital frame. No spectrum or molecule-specific labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def normalized(columns):
    x = np.asarray(columns)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected finite columns")
    norms = np.linalg.norm(x, axis=0)
    if (norms == 0).any():
        raise ValueError("empty reference or candidate")
    return x / norms


def orthogonal(columns, rtol=1e-10):
    u, s, _ = np.linalg.svd(normalized(columns), full_matrices=False)
    keep = s > s[0] * rtol
    return u[:, keep], float(s[0] / s[keep][-1])


def principal(left, right):
    a, _ = orthogonal(left)
    b, _ = orthogonal(right)
    return dict(
        ranks=[a.shape[1], b.shape[1]],
        cosines=np.linalg.svd(a.conj().T @ b, compute_uv=False).tolist(),
    )


def match(left, right):
    scores = abs(normalized(left).conj().T @ normalized(right)) ** 2
    i, j = linear_sum_assignment(-scores)
    return dict(assignment=dict(zip(i.tolist(), j.tolist(), strict=True)), scores=scores.tolist())


@dataclass(frozen=True)
class RootEvidence:
    status: str
    selected: int | None
    rank: int
    condition: float
    scores: list[float]
    gap: float | None


def compete(reference, candidates, allowed, *, ordinal=None, uncertainty=None):
    """Projection onto a subspace. A CI superposition must arrive as one column."""
    basis, condition = orthogonal(reference)
    scores = (abs(basis.conj().T @ normalized(candidates)) ** 2).sum(0)
    mask = np.asarray(allowed, dtype=bool)
    error = np.zeros_like(scores) if uncertainty is None else np.asarray(uncertainty)
    if (
        mask.shape != scores.shape
        or error.shape != scores.shape
        or not np.isfinite(error).all()
        or (error < 0).any()
    ):
        raise ValueError("invalid candidate mask or independent half widths")
    indices = np.flatnonzero(mask)
    gap = None
    winner = None
    if len(indices) >= 2:
        best = int(indices[np.argmax(scores[indices])])
        others = indices[indices != best]
        lo = scores[best] - error[best]
        gap = float(lo - max(scores[others] + error[others]))
        if lo >= 0.60 and gap >= 0.15:
            winner = best
    if ordinal is not None:
        if ordinal not in indices:
            raise ValueError("ordinal outside candidates")
        status = (
            "weak_anchor"
            if winner is None
            else "consistent"
            if winner == ordinal
            else "anchor_conflict"
        )
        winner = ordinal
    else:
        status = "character_unresolved" if winner is None else "character_matched"
    return RootEvidence(status, winner, basis.shape[1], condition, scores.tolist(), gap)


def ritz(columns, images, *, rtol=1e-10):
    """Ritz rotation of frozen amplitudes and their H images, never parameters."""
    scale = np.linalg.norm(columns, axis=0)
    u, s, vh = np.linalg.svd(normalized(columns), full_matrices=False)
    keep = s > rtol * s[0]
    q = u[:, keep]
    coeff = (vh[keep].conj().T / scale[:, None]) / s[keep]
    hq = images @ coeff
    small = q.conj().T @ hq
    skew = np.linalg.norm(small - small.conj().T)
    if not np.isfinite(skew) or skew > 1e-9 * max(1.0, np.linalg.norm(small)):
        raise ValueError("non-Hermitian projected operator")
    levels, v = np.linalg.eigh((small + small.conj().T) / 2)
    return levels, q @ v, np.linalg.norm(hq @ v - (q @ v) * levels, axis=0), float(skew)
