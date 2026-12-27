"""Event-based proposals for exact matrix rows and direct connection providers."""

from itertools import repeat
from math import log

import torch

from .._dispatch import use_triton_draw_counts
from ..hamiltonian._proposal import (
    RNG_STEPS,
    ConnectionEvents,
    categorical,
    level_log_probability,
    log_magnitude,
    quantile_levels,
)


def check_generator(generator, device):
    if generator is None:
        return
    if not isinstance(generator, torch.Generator):
        raise ValueError("generator must be a torch.Generator on the input device")
    source = generator.device
    if source.type != device.type or (source.index is not None and source.index != device.index):
        raise ValueError("generator must be a torch.Generator on the input device")


def _weak_groups(active, counts, n_draws, generator, draw_rows):
    """Keep each original (window, count bucket) RNG call, then batch equal-width CDFs."""
    if draw_rows is None:
        sizes = zip(repeat(0), counts.tolist())
    else:
        sizes = torch.stack((active // draw_rows, counts), 1).tolist()
    buckets, totals = {}, {}
    for i, (window, size) in enumerate(sizes):
        # A floating-point log2 rounded down at a power of two loses the last event.
        buckets.setdefault((window, size.bit_length()), []).append(i)
        totals[window] = totals.get(window, 0) + size
    pooled, calls = {}, []
    for (window, bits), indices in sorted(buckets.items()):
        width = min((1 << bits) - 1, totals[window])
        if draw_rows is None:
            rows = slice(None) if len(indices) == len(active) else active.new_tensor(indices)
            yield (
                rows,
                width,
                torch.randint(
                    RNG_STEPS, (len(indices), n_draws), device=active.device, generator=generator
                ),
            )
            continue
        # A one-row cumulative sum can use a different CUDA reduction order.
        key = (width, window if len(indices) == 1 else None)
        group = pooled.setdefault(key, [])
        calls.append((key, len(group), len(indices)))
        group.extend(indices)
    buffers = {key: active.new_empty((len(group), n_draws)) for key, group in pooled.items()}
    for key, start, count in calls:
        out = buffers[key].narrow(0, start, count)
        torch.randint(RNG_STEPS, out.shape, out=out, device=active.device, generator=generator)
    for key, group in pooled.items():
        rows = slice(None) if len(group) == len(active) else active.new_tensor(group)
        yield rows, key[0], buffers.pop(key)


def _systematic_counts(cdf, start, draws):
    """Count grid points strictly below each endpoint, including one possible wrap."""
    stride = RNG_STEPS // draws

    def below(end):
        return ((end - start + (stride - 1)) // stride).clamp_(0, draws)

    prefix = below(cdf) + below(cdf + RNG_STEPS) - below(RNG_STEPS)
    return torch.diff(prefix, prepend=torch.zeros_like(start))


def row_events(
    connections, threshold, n_draws, generator, *, systematic=False, draw_rows=None, compress=False
):
    """Sample only the weak elements of already coalesced bra rows."""
    diagonal, offsets, states, values = connections
    bra = torch.repeat_interleave(
        torch.arange(len(diagonal), device=diagonal.device),
        offsets.diff(),
        output_size=len(values),
    )
    strong = values.abs() >= threshold
    weak = ~strong & (values != 0)
    fixed = strong.nonzero().flatten()
    deterministic = ConnectionEvents(bra[fixed], states[fixed], values[fixed])
    weak_ids = weak.nonzero().flatten()
    if not len(weak_ids):
        return diagonal, deterministic, None
    if not n_draws:
        raise ValueError("n_draws must be positive when the proposal has a weak tail")
    magnitude = log_magnitude(values[weak_ids])
    weak_rows = bra[weak_ids]
    active, counts = torch.unique_consecutive(weak_rows, return_counts=True)
    starts = counts.cumsum(0) - counts
    out_rows, out_ids, log_probabilities, multiplicities = [], [], [], []
    for group, width, u in _weak_groups(active, counts, n_draws, generator, draw_rows):
        length = counts[group]
        rank = torch.arange(width, device=bra.device)
        valid = rank < length[:, None]
        ids = (starts[group, None] + rank).clamp_max_(len(weak_ids) - 1)
        logs = magnitude[ids].masked_fill(~valid, -torch.inf)
        mass = (logs - logs.amax(dim=1, keepdim=True)).exp()
        cdf = quantile_levels(mass, valid)
        if compress:
            # Count actual attempts before materializing repeated states and log weights.
            if systematic:
                freq = _systematic_counts(cdf, u[:, :1], n_draws)
            elif use_triton_draw_counts(u, width):
                from .._kernels.triton.local_energy.sample import draw_counts

                freq = draw_counts(cdf, u)
            else:
                freq = torch.zeros_like(cdf)
                k = torch.searchsorted(cdf, u, right=True)
                freq.scatter_add_(1, k, u.fill_(1))
                del k
            row, col = torch.where(freq)
            multiplicities.append(freq[row, col])
            out_rows.append(active[group][row])
            out_ids.append(weak_ids[ids[row, col]])
            prior = cdf[row, (col - 1).clamp_min(0)].masked_fill_(col == 0, 0)
            log_p = level_log_probability(cdf[row, col] - prior)
        else:
            if systematic:
                grid = torch.arange(n_draws, device=u.device) * (RNG_STEPS // n_draws)
                u = (u[:, :1] + grid) & (RNG_STEPS - 1)
            k, log_p = categorical(cdf, u)
            out_rows.append(active[group, None].expand_as(k).flatten())
            out_ids.append(weak_ids[ids.gather(1, k).flatten()])
        log_probabilities.append(log_p.flatten())
        del u

    def join(parts):
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    selected = join(out_ids)
    sampled = ConnectionEvents(
        join(out_rows),
        states[selected],
        values[selected],
        join(log_probabilities),
        join(multiplicities) if compress else None,
    )
    return diagonal, deterministic, sampled


def direct_events(plan, batch, n_draws, generator):
    """Allow one occupation pass without coupling the estimator to a proposal family."""
    sample = getattr(plan, "sample_events", None)
    if sample is not None:
        return sample(batch, n_draws=n_draws, generator=generator)
    diagonal, strong = plan.deterministic(batch)
    return diagonal, strong, plan.draw(batch, n_draws=n_draws, generator=generator)


def event_terms(strong, weak, draws):
    """Apply inverse-probability weights once, including compressed draws."""
    if weak is None or not len(weak.values):
        return strong.rows, strong.states, strong.values, None
    if weak.log_probability is None or draws <= 0:
        raise ValueError("sampled events require log_probability and positive n_draws")
    multiplier = -weak.log_probability.to(torch.float64) - log(draws)
    if weak.count is not None:
        multiplier += weak.count.to(torch.float64).log()
    return (
        torch.cat((strong.rows, weak.rows)),
        torch.cat((strong.states, weak.states)),
        torch.cat((strong.values, weak.values)),
        torch.cat((multiplier.new_zeros(len(strong.values)), multiplier)),
    )
