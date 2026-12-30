"""Opt-in diagnostics on a frozen, uncompressed sample stream."""

from dataclasses import dataclass
from math import sqrt
from operator import index

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import SampleBatch

from ._autocorrelation import _autocorrelation


@dataclass(frozen=True)
class SamplingStats:
    """Global observed coverage, chain motion and scalar-observable diagnostics."""

    draws: int
    distinct_configurations: int
    effective_configurations: float
    weight_ess: float
    chains: int
    repeated_chains: int
    static_chains: int
    acceptance_rate: float | None
    split_r_hat: float | None
    autocorrelation_time: float | None
    effective_samples: float | None
    status: str


def _configuration_masses(x, mass, parallel):
    def merge(rows, weights):
        unique, group = torch.unique(rows, dim=0, return_inverse=True)
        return unique, weights.new_zeros(len(unique)).scatter_add_(0, group, weights)

    rows, weights = before_collective(merge, x, mass)
    if parallel.size > 1:
        # Gather distinct rows, not draws. Merge equal configurations from different ranks.
        counts = parallel.row_counts(len(rows), x.device)
        rows = parallel.gather_vector(rows.flatten(), tuple(n * x.shape[1] for n in counts))
        weights = parallel.gather_vector(weights, counts)
        rows, weights = before_collective(merge, rows.view(-1, x.shape[1]), weights)
    return weights


def _coverage(x, mass, parallel):
    weights = _configuration_masses(x, mass, parallel)
    return len(weights), 1.0 / weights.square().sum().item()


def _ordered(samples, observations):
    x, chain, time = samples.configurations, samples.chain_ids, samples.time_ids
    for values in observations:
        if (
            values.shape != (len(x),)
            or values.device != x.device
            or values.is_complex()
            or not values.isfinite().all()
        ):
            raise ValueError("provide one finite real observable per sample row")
    if not len(x):
        return x.new_empty(0), x.new_empty(0), 0
    if (chain is None) != (time is None):
        raise ValueError("chain_ids and time_ids must be supplied together")
    if chain is None:
        return x.new_empty(0), x.new_empty(0), 0
    order = time.argsort()
    order = order[chain[order].argsort(stable=True)]
    _, group, lengths = torch.unique_consecutive(
        chain[order], return_inverse=True, return_counts=True
    )
    adjacent = group[1:] == group[:-1]
    if (adjacent & (time[order].diff() == 0)).any():
        raise ValueError("a chain cannot have two observations at the same time")
    moved = (x[order[1:]] != x[order[:-1]]).any(1) & adjacent
    moves = lengths.new_zeros(len(lengths)).scatter_add_(0, group[1:], moved.long())
    static = ((moves == 0) & (lengths > 1)).sum()
    return order, lengths, int(static)


def _split(values, order, lengths, half, parallel):
    # Classical split R-hat of the observable under the sampling law.
    # Trim unequal chains to the same even length, skipping the middle if odd.
    end = lengths.cumsum(0)
    starts = torch.cat((end - lengths, end - half))
    idx = starts[:, None] + torch.arange(half, device=values.device)
    halves = values[order[idx]]
    means = halves.mean(1)
    variances = halves.var(1).sum() if len(halves) else values.new_zeros(())
    n, total, within = parallel.sum_(
        torch.stack((values.new_tensor(len(means)), means.sum(), variances))
    )
    between = parallel.sum_((means - total / n).square().sum()) / (n - 1)
    w, b = (within / n).item(), between.item()
    if w == 0:
        return float("inf") if b > 0 else None
    return sqrt((half - 1) / half + b / w)


@torch.no_grad()
def sampling_statistics(
    samples: SampleBatch,
    values: torch.Tensor | None = None,
    *,
    state: object | None = None,
    parallel: SampleParallel = SampleParallel(),
    max_lag: int = 32,
) -> SamplingStats:
    """Diagnose one batch at fixed parameters. All ranks participate.

    Supply a real observable (for example local energy.real) for time ESS and
    classical split R-hat. Pass the matching SamplerState for move acceptance.
    Raw observations without chain IDs are assumed independent.
    """
    observations = () if values is None else (values,)
    panel = _sampling_panel(samples, observations, state=state, parallel=parallel, max_lag=max_lag)
    return panel[0]


@torch.no_grad()
def _sampling_panel(samples, observations, *, state=None, parallel, max_lag=32, pairwise=False):
    """Share configuration grouping and chain order across real observables."""
    max_lag = index(max_lag)
    if max_lag < 1:
        raise ValueError("max_lag must be positive")
    x = samples.configurations
    with coordination_scope(parallel, x.device):
        order, lengths, static = before_collective(_ordered, samples, observations)
        # Empty ranks need no local metadata, but must join every reduction.
        flags = parallel.max_(
            x.new_tensor(
                [
                    int(len(x) > 0 and samples.chain_ids is not None),
                    int(len(x) > 0 and samples.chain_ids is None),
                    len(observations),
                    -len(observations),
                    -int(lengths.min()) if len(lengths) else -torch.iinfo(torch.int64).max,
                ]
            )
        ).tolist()
        chained, iid, largest, neg_smallest, shortest = flags
        if (chained and iid) or largest != -neg_smallest:
            raise ValueError("inconsistent chain or observable metadata across ranks")
        weights = samples.normalized_weights(parallel)
        counts = samples.counts
        draws = len(x) if counts is None else int(counts.sum())
        live = x if counts is None else x[counts > 0]
        mass = weights if counts is None else weights[counts > 0]
        unique, effective = _coverage(live, mass, parallel)
        per_draw = weights if counts is None else weights / counts.clamp_min(1)
        weight_ess = 1.0 / parallel.sum_((weights * per_draw).sum()).item()
        draws, chains, repeated, static, accepted, attempts = parallel.sum_(
            x.new_tensor(
                [
                    draws,
                    len(lengths),
                    int((lengths > 1).sum()),
                    static,
                    getattr(state, "accepted", 0) if len(x) else 0,
                    getattr(state, "attempts", 0) if len(x) else 0,
                ]
            )
        ).tolist()
        rate = accepted / attempts if attempts else None
        half = (-shortest) // 2
        if not chained:
            status = "independent"
        elif repeated and repeated == static:
            status = "frozen"
        elif half < 2:
            status = "insufficient_history"
        else:
            status = "observed"

        def measure(values=None):
            r_hat = tau = ess = None
            label = status
            if not chained:
                tau, ess = 1.0, weight_ess
            elif values is not None and half >= 2:
                # Both diagnostics are invariant under affine rescaling. Align the
                # offset across ranks before computing variances of large energies.
                v = values.double()
                bounds = parallel.max_(
                    torch.stack((v.max(), -v.min())) if len(v) else v.new_full((2,), -torch.inf)
                )
                midpoint = 0.5 * bounds[0] - 0.5 * bounds[1]
                radius = torch.maximum(bounds[0] - midpoint, bounds[1] + midpoint)
                v = (v - midpoint) / torch.where(radius > 0, radius, 1)
                r_hat = _split(v, order, lengths, half, parallel)
                score = weights * (v - parallel.sum_((weights * v).sum()))
                zero = parallel.sum_(score.square().sum()).item()
                if status == "observed":
                    if zero == 0 or r_hat is None:
                        label = "constant"
                    else:
                        tau = _autocorrelation(score, samples, zero, parallel, max_lag)
                        ess = max(1.0, weight_ess / tau)
            return SamplingStats(
                draws,
                unique,
                effective,
                weight_ess,
                chains,
                repeated,
                static,
                rate,
                r_hat,
                tau,
                ess,
                label,
            )

        stats = tuple(map(measure, observations)) if observations else (measure(),)
        if pairwise:
            # Stream the lower triangle. A full [draws, K, K] panel may exceed device memory.
            stats += tuple(
                measure(0.5 * high - 0.5 * low)
                for i, high in enumerate(observations)
                for low in observations[:i]
            )
        return stats
