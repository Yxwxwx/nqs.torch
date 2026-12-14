"""Geyer initial-positive-sequence estimates on dense or irregular chain histories."""

import torch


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
