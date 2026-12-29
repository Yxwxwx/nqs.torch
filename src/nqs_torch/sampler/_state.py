"""Rank-local samples and their unnormalized measure."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch

from nqs_torch.distributed import SampleParallel

type _Wavefunction = Callable[[torch.Tensor], torch.Tensor]


def _generator_device(generator: torch.Generator) -> torch.device:
    """Resolve an unindexed accelerator before comparing with a sample's device."""
    device = generator.device
    if device.type != "cpu" and device.index is None:
        return torch.empty(0, device=device).device
    return device


class Sampler[State](Protocol):
    """Wavefunction sampler with a caller-owned RNG and optional persistent state."""

    def sample(
        self,
        model: _Wavefunction,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: State | None = None,
    ) -> tuple["SampleBatch", State | None]: ...


@dataclass(frozen=True)
class SampleBatch:
    """Rank-local [B,L] int64 states with optional weights and multiplicities.

    Separate repeated rows retain independent draws. For coalesced rows supply
    counts, per-occurrence weights, or both. Chain and time IDs describe original
    uncoalesced rows. No rank normalizes its weights before combining globally.
    """

    configurations: torch.Tensor
    weights: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    chain_ids: torch.Tensor | None = None
    time_ids: torch.Tensor | None = None
    log_psi: torch.Tensor | None = None

    def __post_init__(self) -> None:
        x = self.configurations
        if not isinstance(x, torch.Tensor) or x.dtype != torch.int64 or x.ndim != 2:
            raise TypeError("configurations must be an int64 tensor [B,L]")
        for name in ("weights", "counts", "chain_ids", "time_ids", "log_psi"):
            values = getattr(self, name)
            if values is not None and (
                not isinstance(values, torch.Tensor)
                or values.shape != (len(x),)
                or x.device != values.device
            ):
                raise ValueError(f"{name} must have shape [B] on the configuration device")
        if self.counts is not None and (self.chain_ids is not None or self.time_ids is not None):
            raise ValueError("counts cannot replace ordered chain observations")
        if self.weights is not None and not self.weights.is_floating_point():
            raise TypeError("sample weights must be real floating point")
        for name in ("counts", "chain_ids", "time_ids"):
            values = getattr(self, name)
            if values is not None and values.dtype != torch.int64:
                raise TypeError(f"{name} must be int64")

    def normalized_weights(self, parallel: SampleParallel = SampleParallel()) -> torch.Tensor:
        """Return local FP64 weights whose sum over the supplied group is one."""
        x = self.configurations
        weights = torch.ones(len(x), dtype=torch.float64, device=x.device)
        if self.weights is not None:
            weights.mul_(self.weights.detach())
        if self.counts is not None:
            weights.mul_(self.counts)
        valid = torch.isfinite(weights) & (weights >= 0)
        if self.weights is not None:
            valid &= (self.weights >= 0) & torch.isfinite(self.weights)
        if self.counts is not None:
            valid &= self.counts >= 0
        mass, invalid = parallel.sum_(torch.stack((weights.sum(), (~valid).sum())))
        if invalid or not torch.isfinite(mass) or mass <= 0:
            raise ValueError("samples need finite nonnegative weights with positive global mass")
        return weights / mass
