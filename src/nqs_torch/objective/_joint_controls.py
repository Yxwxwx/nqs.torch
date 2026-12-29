"""Energy-gap penalties and the two-sided Wheeler stability threshold."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from typing import SupportsFloat

import torch

type _Moments = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _energies(energies):
    e = tuple(map(float, energies))
    if len(e) < 2 or not all(map(isfinite, e)) or tuple(sorted(e)) != e or e[0] == e[-1]:
        raise ValueError("expected sorted finite energies with at least one positive gap")
    return e


def wheeler_lambda_c(energies: Iterable[SupportsFloat], weights: Iterable[SupportsFloat]) -> float:
    """Critical uniform two-sided penalty in the units of the input energies."""
    e = _energies(energies)
    w = tuple(map(float, weights))
    if len(w) != len(e) or not all(isfinite(x) and x > 0 for x in w):
        raise ValueError("expected one finite positive weight per energy")
    pairs = [(i, j) for j in range(len(e)) for i in range(j) if e[j] > e[i]]
    if any(w[i] <= w[j] for i, j in pairs):
        raise ValueError("distinct energies need strictly decreasing weights")
    return max((e[j] - e[i]) * w[i] * w[j] / (w[i] - w[j]) for i, j in pairs)


def wheeler_weights_from_lambda_c(
    energies: Iterable[SupportsFloat], lambda_c: float
) -> tuple[float, ...]:
    """Normalized positive weights attaining a prescribed two-sided threshold."""
    e = _energies(energies)
    if not isfinite(lambda_c) or lambda_c <= 0:
        raise ValueError("lambda_c must be finite and positive")
    low, high = 0.0, 1.0
    w = ()
    for _ in range(64):
        w0 = (low + high) / 2
        w = tuple(w0 / (1 + (energy - e[0]) * w0 / lambda_c) for energy in e)
        if sum(w) < 1:
            low = w0
        else:
            high = w0
    wheeler_lambda_c(e, w)
    return w


@dataclass(frozen=True)
class AdaptiveAlpha:
    """EMA of globally reduced energies and standard deviations, updated on commit."""

    rate: float = 0.05
    factor: float = 4.0
    floor: float = 1e-3
    alpha_init: float | None = None

    def __post_init__(self) -> None:
        values = (self.rate, self.factor, self.floor)
        if self.alpha_init is not None:
            values += (self.alpha_init,)
        if not all(isfinite(v) and v > 0 for v in values) or self.rate > 1 or self.factor <= 1:
            raise ValueError(
                "AdaptiveAlpha needs positive finite controls, factor > 1 and rate <= 1"
            )

    def update(
        self, energy: torch.Tensor, std: torch.Tensor, previous: _Moments | None = None
    ) -> _Moments:
        """Return the new mean energy, mean deviation and symmetric pair coefficients."""
        if not bool((energy.isfinite() & std.isfinite() & (std >= 0)).all()):
            raise ValueError("invalid energy statistics for AdaptiveAlpha")
        last = None
        if previous is not None:
            mean, sigma, last = (t.to(energy) for t in previous)
            energy = mean.lerp(energy, self.rate)
            std = sigma.lerp(std, self.rate)
        gap = (energy[:, None] - energy).abs()
        upper = torch.triu(self.factor * torch.maximum(gap, std[:, None]).clamp_min(self.floor), 1)
        alpha = upper + upper.T
        if self.alpha_init is not None:
            alpha = (
                torch.full_like(alpha, self.alpha_init).fill_diagonal_(0)
                if last is None
                else last.lerp(alpha, self.rate)
            )
        return energy, std, alpha
