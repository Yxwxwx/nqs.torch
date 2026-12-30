"""Energy uncertainty from independent draws or ordered persistent chains."""

from dataclasses import dataclass

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import SampleBatch

from ._autocorrelation import _autocorrelation
from ._sampling import SamplingStats, sampling_statistics
from ._sr import SRComparison, compare_sr_updates

__all__ = [
    "EnergyStats",
    "SRComparison",
    "compare_sr_updates",
    "SamplingStats",
    "energy_statistics",
    "sampling_statistics",
]


@dataclass(frozen=True)
class EnergyStats:
    """Observation variance includes any stochastic local-energy noise."""

    real: float
    imag: float
    standard_error: float
    observation_variance: float
    autocorrelation_time: float
    effective_samples: float


def energy_statistics(
    samples: SampleBatch,
    values: torch.Tensor,
    weights: torch.Tensor,
    mean: torch.Tensor,
    *,
    parallel: SampleParallel = SampleParallel(),
    max_lag: int = 32,
    m2_real: torch.Tensor | None = None,
    m2_abs: torch.Tensor | None = None,
) -> EnergyStats:
    """Estimate real-energy SE using Geyer's initial positive autocorrelation sequence.

    Chain IDs and time IDs describe uncompressed observations. Floor the
    correlation time at one to cap ESS at the independent-draw estimate.
    """
    residual = torch.where(weights == 0, 0.0, values - mean)
    score = weights * residual.real
    # Scale before squaring so rare rows can contribute even when |E|² overflows.
    count = samples.counts
    if count is None:
        per_draw = weights
        squared_score = score.square().sum()
    else:
        per_draw = weights / count.clamp_min(1)
        squared_score = (score * (per_draw * residual.real)).sum()
    magnitude = residual.abs()
    variance = (weights * magnitude * magnitude).sum()
    if m2_real is not None and m2_abs is not None:
        squared_score += (per_draw * m2_real * per_draw).sum()
        variance += (per_draw * m2_abs).sum()
    # Report missing moments on every rank before the lag reduction.
    incomplete = (m2_real is None) != (m2_abs is None)
    totals = torch.stack(
        ((weights * per_draw).sum(), variance, squared_score, variance.new_full((), incomplete))
    )
    mass_sq, variance, zero_lag, invalid = parallel.sum_(totals).cpu().tolist()
    if invalid:
        raise ValueError("provide both real and absolute centered moments")
    if max_lag < 1:
        raise ValueError("max_lag must be positive")
    tau = _autocorrelation(score, samples, zero_lag, parallel, max_lag)
    n_eff = 1 / mass_sq
    dof = max(n_eff - 1, 1) if samples.chain_ids is not None else n_eff - 1
    error = (zero_lag * tau * n_eff / dof) ** 0.5 if n_eff > 1 else float("nan")
    energy = mean.item()
    return EnergyStats(energy.real, energy.imag, error, variance, tau, max(1.0, n_eff / tau))
