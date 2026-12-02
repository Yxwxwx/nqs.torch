"""Energy uncertainty from independent draws or ordered persistent chains."""

from dataclasses import dataclass

import torch

from nqs_torch.distributed import SampleParallel


@dataclass(frozen=True)
class EnergyStats:
    """Observation variance includes any stochastic local-energy noise."""

    real: float
    imag: float
    standard_error: float
    observation_variance: float
    autocorrelation_time: float
    effective_samples: float


def _sparse_lags(score, chain, times, lagged, pairs):
    """Match only observed times, preserving every gap that can contain a tested lag."""
    stamps, observed = torch.unique(times, return_inverse=True)
    gap = stamps.diff()
    cap = len(lagged) + 1
    # A negative difference between sorted int64 stamps can only be overflow.
    gap = torch.where(gap < 0, cap, gap.clamp_max(cap))
    time = torch.cat((gap.new_zeros(1), gap.cumsum(0)))
    keys, order = (chain * (time[-1] + cap) + time[observed]).sort()
    score = score[order]
    for lag in range(1, len(lagged) + 1):
        target = keys + lag
        index = torch.searchsorted(keys, target).clamp_max_(len(keys) - 1)
        matched = keys[index] == target
        lagged[lag - 1] = torch.where(matched, score * score[index], 0).sum()
        pairs[lag - 1] = matched.sum()


def _autocorrelation(score, samples, zero_lag, parallel, max_lag):
    lagged = score.new_zeros(max_lag)
    pairs = score.new_zeros(max_lag)
    if samples.chain_ids is not None and samples.time_ids is not None and len(score):
        chains, chain = torch.unique(samples.chain_ids, return_inverse=True)
        earliest = samples.time_ids.min()
        width, height = len(chains), int(samples.time_ids.max() - earliest) + 1
        if 0 < height and height * width <= 4 * len(score):
            time = samples.time_ids - earliest
            sequence = score.new_zeros((height, width))
            valid = torch.zeros_like(sequence, dtype=torch.bool)
            sequence[time, chain] = score
            valid[time, chain] = True
            for offset in range(1, min(height, max_lag + 1)):
                lagged[offset - 1] = (sequence[:-offset] * sequence[offset:]).sum()
                pairs[offset - 1] = (valid[:-offset] & valid[offset:]).sum()
        else:
            _sparse_lags(score, chain, samples.time_ids, lagged, pairs)
    # Include one common denominator so the result is independent of rank sizes.
    covariances = parallel.sum_(torch.cat((lagged, pairs))).cpu().tolist()
    if zero_lag == 0:
        return 1.0
    numerator, counts = covariances[:max_lag], covariances[max_lag:]
    correlations = [1.0, *(num / zero_lag for num in numerator)]
    valid_lags = [True, *(count > 1 for count in counts)]
    total = 0.0
    for lag in range(0, max_lag, 2):
        pair = correlations[lag] + correlations[lag + 1]
        if not (valid_lags[lag] and valid_lags[lag + 1]) or pair <= 0:
            break
        total += pair
    return max(1.0, 2.0 * total - 1.0)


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
