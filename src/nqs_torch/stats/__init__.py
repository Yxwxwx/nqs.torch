"""Energy uncertainty from independent draws or ordered persistent chains."""

from dataclasses import dataclass

import torch

from nqs_torch.distributed import SampleParallel

from ._autocorrelation import _autocorrelation
from ._sampling import SamplingStats, sampling_statistics

__all__ = ["EnergyStats", "SamplingStats", "energy_statistics", "sampling_statistics"]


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
    samples,
    values,
    weights,
    mean,
    *,
    parallel=SampleParallel(),
    max_lag=32,
    m2_real=None,
    m2_abs=None,
):
    """Estimate real-energy SE using Geyer's initial positive autocorrelation sequence.

    Chain IDs and time IDs describe uncompressed observations. Floor the
    correlation time at one to cap ESS at the independent-draw estimate.
    """
    residual = values - mean
    score = weights * residual.real
    count = samples.counts
    if count is None:
        per_draw = weights
        squared_score = score.square().sum()
    else:
        per_draw = weights / count.clamp_min(1)
        squared_score = (per_draw * weights * residual.real.square()).sum()
    variance = (weights * residual.abs().square()).sum()
    if m2_real is not None:
        squared_score += (per_draw.square() * m2_real).sum()
        variance += (per_draw * m2_abs).sum()
    mass_sq, variance, zero_lag = (
        parallel.sum_(torch.stack(((weights * per_draw).sum(), variance, squared_score)))
        .cpu()
        .tolist()
    )
    if max_lag < 1:
        raise ValueError("max_lag must be positive")
    tau = _autocorrelation(score, samples, zero_lag, parallel, max_lag)
    n_eff = 1 / mass_sq
    dof = max(n_eff - 1, 1) if samples.chain_ids is not None else n_eff - 1
    error = (zero_lag * tau * n_eff / dof) ** 0.5 if n_eff > 1 else float("nan")
    energy = mean.item()
    return EnergyStats(energy.real, energy.imag, error, variance, tau, max(1.0, n_eff / tau))
