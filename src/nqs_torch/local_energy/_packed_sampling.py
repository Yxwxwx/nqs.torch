"""Bounded direct and semistochastic packed-row windows shared by energy and action."""

from itertools import accumulate

import torch

from ..hamiltonian._proposal import RNG_STEPS

_STOCHASTIC_CANDIDATE_BYTES = 128 << 20


def _join_offsets(offsets, values):
    shifts = accumulate(len(v) for v in values[:-1])
    return torch.cat([offsets[0], *(o[1:] + base for o, base in zip(offsets[1:], shifts))])


def _join_sampled_rows(blocks):
    if len(blocks) == 1:
        return blocks[0]
    centers, diagonal, offsets, keys, values, reweight, capacities = zip(*blocks)
    return (
        torch.cat(centers, dim=-1),
        torch.cat(diagonal),
        _join_offsets(offsets, values),
        torch.cat(keys, dim=-1),
        torch.cat(values),
        torch.cat(reweight),
        max(capacities),
    )


def _site_amplitudes(x, bits):
    """Square roots of smoothed one-site frequencies, conditional on the bra batch."""
    labels = torch.arange(1 << bits, device=x.device)
    counts = (x[:, :, None] == labels).sum(dim=0, dtype=torch.float64)
    # The per-site denominator cancels between kets in the same row.
    return ((counts + 0.5) / (len(x) + 0.5)).sqrt()


def _occupation_prior(provider, x, budget):
    """Freeze one proposal across all candidate and evaluation chunks."""
    if (
        provider.bits in (1, 2)
        and provider.bits * x.shape[1] <= 64
        and provider.slots <= 16384
        and 1 < len(x) <= 65536
        and (budget is None or x.numel() * (1 << provider.bits) <= budget // 8)
    ):
        return _site_amplitudes(x, provider.bits)
    return None


def _sample_occupation_block(
    provider,
    batch,
    threshold,
    n_draws,
    generator,
    site_amplitudes,
    width,
    max_events,
    levels,
    systematic,
):
    from .._kernels.triton.local_energy.sample import occupation_mass, sample_rows

    # Partition candidate storage only. A separate CUDA RNG call per slice
    # would change the draws and the generator offset for the next block.
    if levels is None and len(batch) > width:
        levels = torch.randint(
            RNG_STEPS, (len(batch), 2, n_draws), device=batch.device, generator=generator
        )
    blocks = []
    for start in range(0, len(batch), width):
        rows = batch[start : start + width]
        centers, padded = provider.rows(rows, True, padded=True)
        proposal = occupation_mass(
            padded.values,
            padded.states,
            site_amplitudes,
            threshold,
            systematic_draws=n_draws if systematic else 0,
        )
        offsets, keys, values, reweight, capacity = sample_rows(
            padded.values,
            threshold,
            n_draws,
            generator,
            RNG_STEPS,
            max_events=max_events,
            proposal=proposal,
            packed=(centers, padded.states),
            systematic=systematic,
            levels=None if levels is None else levels[start : start + len(rows)],
        )
        blocks.append((centers, padded.diagonal, offsets, keys, values, reweight, capacity))
        if max_events is not None:
            max_events -= len(values)
        del padded, proposal
    return _join_sampled_rows(blocks)


def _draw_blocks(x, draw_rows, work_rows, draws, generator):
    """Keep CUDA random draws together when the event workspace splits a batch."""
    for rows in x.split(draw_rows):
        if len(rows) <= work_rows:
            yield rows, None
            continue
        levels = torch.randint(
            RNG_STEPS, (len(rows), 2, draws), device=x.device, generator=generator
        )
        for start in range(0, len(rows), work_rows):
            part = slice(start, start + work_rows)
            yield rows[part], levels[part]
        del levels


def _sample_packed_block(
    provider,
    batch,
    threshold,
    n_draws,
    generator,
    *,
    direct=False,
    max_events=None,
    candidate_budget=None,
    site_amplitudes=None,
    levels=None,
    systematic=False,
):
    from .._kernels.triton.local_energy.sample import sample_rows, sample_segments

    if direct:
        return provider.sample_packed(
            batch, n_draws=n_draws, generator=generator, max_events=max_events
        )
    limit = _STOCHASTIC_CANDIDATE_BYTES
    if candidate_budget is not None:
        limit = min(limit, candidate_budget)
    if site_amplitudes is not None:
        # Coefficients, CDF, packed ket and FP64 proposal mass per candidate.
        width = limit // (provider.slots * 40)
        if width:
            return _sample_occupation_block(
                provider,
                batch,
                threshold,
                n_draws,
                generator,
                site_amplitudes,
                width,
                max_events,
                levels,
                systematic,
            )

    # The coefficient and CDF buffers hold up to 24 bytes per slot.
    segmented = None
    if len(batch) * provider.slots * 24 > limit:
        segmented = getattr(provider, "sample_segments", None)
    if segmented is None:
        centers, diagonal, orbital, dense_values = provider.sample_data(batch)
        offsets, selected, values, reweight, capacity = sample_rows(
            dense_values,
            threshold,
            n_draws,
            generator,
            RNG_STEPS,
            max_events=max_events,
            levels=levels,
            systematic=systematic,
        )
    else:
        centers, prototype, diagonal, orbital, fill = segmented(batch)
        offsets, selected, values, reweight, capacity = sample_segments(
            prototype,
            len(batch),
            provider.slots,
            fill,
            threshold,
            n_draws,
            generator,
            RNG_STEPS,
            max_events=max_events,
            levels=levels,
            systematic=systematic,
        )
    keys = provider.sample_states(centers, orbital, selected)
    return centers, diagonal, offsets, keys, values, reweight, capacity
