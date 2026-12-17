"""Reference-free validation policies for the horizontal Block ST force."""

from dataclasses import dataclass
from math import isfinite

import torch

if __package__:
    from ._st_block import paired_change
else:
    from _st_block import paired_change


def pole_limited_rate(rate: float, poles: torch.Tensor) -> float:
    """Cap the step using the inverse-trace curvature scale, before the L2 cap.

    The smallest singular value of (omega-H) on a physically orthonormal
    frame is invariant to nonsingular mixing of the head columns. It is an
    empirical local scale, not an estimate of a certified spectral gap.
    """
    if (
        not isfinite(rate)
        or rate <= 0
        or not poles.numel()
        or not poles.isfinite().all()
        or poles.min() <= 0
    ):
        raise ValueError("positive finite rate and resolved poles required")
    return min(rate, 0.5 * float(poles.min()))


@dataclass(frozen=True)
class Comparison:
    raw: float
    horizontal: float
    overlap: torch.Tensor


@torch.no_grad()
def paired_trial(evaluate, draw, *, group=None, epsilon=1e-10):
    """Screen full and half steps without mutating training state.

    draw(role, index) returns an independent frozen physical quadrature.
    evaluate(fraction, batch) returns (X, Y) on that very quadrature, with
    any parameter substitution scoped to that call. A zero fraction in the
    result denotes an unresolved comparison, never convergence. This
    experimental unanimity screen is not a calibrated confidence interval.
    """
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("invalid descent threshold")

    def compare(batch, fractions):
        old = evaluate(0.0, batch)
        pairs = []
        for fraction in fractions:
            raw, h, s = paired_change(old, evaluate(fraction, batch), group=group)
            pairs.append(Comparison(float(raw), float(h), s.detach()))
        return pairs

    choices = (1.0, 0.5)
    selection = compare(draw("select", 0), choices)
    selected = min(range(2), key=lambda i: selection[i].horizontal)
    fraction = choices[selected]
    checks = [compare(draw("confirm", i), [fraction])[0] for i in range(4)]
    accepted = all(
        r.horizontal < -epsilon and float(r.overlap[-1]) >= 0.5
        for r in (selection[selected], *checks)
    )
    return fraction if accepted else 0.0, selection, checks
