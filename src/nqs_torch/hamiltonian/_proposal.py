"""Shared event representation and sampling primitives for connection proposals."""

from math import log
from typing import NamedTuple, Protocol

import numpy as np
import torch

RNG_STEPS = 1 << 52


class ConnectionEvents(NamedTuple):
    """Flat valid events: center indices [N], targets [N,L], actual coefficients [N].

    Random events add log_probability[N], including the probability mass of null
    attempts in its normalization. Optional count[N] combines identical attempts.
    """

    rows: torch.Tensor
    states: torch.Tensor
    values: torch.Tensor
    log_probability: torch.Tensor | None = None
    # NamedTuple field shadows tuple.count to preserve the public count payload.
    count: torch.Tensor | None = None  # pyright: ignore[reportIncompatibleMethodOverride]


class _DirectProposal(Protocol):
    """The direct-sampling interface shared by custom and built-in operators."""

    def deterministic(self, x: torch.Tensor, /) -> tuple[torch.Tensor, ConnectionEvents]: ...

    def draw(
        self, x: torch.Tensor, /, *, n_draws: int, generator: torch.Generator
    ) -> ConnectionEvents | None: ...


class _PackedProposal(_DirectProposal, Protocol):
    """Optional device layout of a validated packed draw provider."""

    packed_slots: int
    bits: int


def log_magnitude(values):
    if not values.is_complex():
        return values.abs().log()
    scale = torch.maximum(values.real.abs(), values.imag.abs())
    safe = torch.where(scale > 0, scale, 1)
    return scale.log() + torch.hypot(values.real / safe, values.imag / safe).log()


def static_cdf(log_weights):
    """Reserve one RNG level per nonzero event, then apportion the rest by weight."""
    if not len(log_weights):
        return np.empty(0, dtype=np.int64)
    mass = np.exp(log_weights - np.max(log_weights))
    cdf = mass.cumsum()
    levels = np.rint((cdf / cdf[-1]) * (RNG_STEPS - len(cdf))).astype(np.int64)
    return levels + np.arange(1, len(cdf) + 1, dtype=np.int64)


def quantile_levels(mass, valid):
    """Build row CDFs on the integer RNG grid, with positive mass only at valid slots."""
    cdf = mass.cumsum(dim=-1)
    positions = valid.cumsum(dim=-1)
    total = cdf[..., -1:]
    count = positions[..., -1:]
    fraction = torch.where(total > 0, cdf / total, positions.to(torch.float64) / count)
    return (fraction * (RNG_STEPS - count)).round().to(torch.int64) + positions


def categorical(cdf, levels):
    """Draw from integer CDFs and use the actual probability induced by the RNG."""
    k = torch.searchsorted(cdf, levels, right=True)
    hi = cdf.gather(-1, k)
    lo = cdf.gather(-1, (k - 1).clamp_min(0)).masked_fill(k == 0, 0)
    return k, level_log_probability(hi - lo)


def level_log_probability(levels):
    return levels.to(torch.float64).log() - log(RNG_STEPS)
