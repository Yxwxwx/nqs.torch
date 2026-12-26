"""Event-based proposals for exact matrix rows and direct connection providers."""

from math import log

import torch

from ..hamiltonian._proposal import (
    RNG_STEPS,
    ConnectionEvents,
    categorical,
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


def row_events(connections, threshold, n_draws, generator, *, systematic=False):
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
    out_rows, out_ids, log_probabilities = [], [], []
    # Bucket by count so a single dense row cannot pad every other row to its length.
    # Rounding log2(2**m) down even one ulp loses the final weak event.
    buckets = [count.bit_length() - 1 for count in counts.tolist()]
    for bucket in sorted(set(buckets)):
        group = [i for i, value in enumerate(buckets) if value == bucket]
        group = counts.new_tensor(group)
        length = counts[group]
        width = min(2 ** (bucket + 1) - 1, len(weak_ids))
        rank = torch.arange(width, device=bra.device)
        valid = rank < length[:, None]
        ids = (starts[group, None] + rank).clamp_max_(len(weak_ids) - 1)
        logs = magnitude[ids].masked_fill(~valid, -torch.inf)
        mass = (logs - logs.amax(dim=1, keepdim=True)).exp()
        cdf = quantile_levels(mass, valid)
        u = torch.randint(RNG_STEPS, (len(group), n_draws), device=bra.device, generator=generator)
        if systematic:
            grid = torch.arange(n_draws, device=u.device) * (RNG_STEPS // n_draws)
            u = (u[:, :1] + grid) & (RNG_STEPS - 1)
        k, log_p = categorical(cdf, u)
        out_rows.append(active[group, None].expand_as(k).flatten())
        out_ids.append(weak_ids[ids.gather(1, k).flatten()])
        log_probabilities.append(log_p.flatten())
    selected = torch.cat(out_ids)
    sampled = ConnectionEvents(
        torch.cat(out_rows), states[selected], values[selected], torch.cat(log_probabilities)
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
