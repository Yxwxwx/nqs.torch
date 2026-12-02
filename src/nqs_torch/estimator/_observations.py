"""Bounded independent observations for compressed IID rows."""

from typing import NamedTuple

import torch


class Observations(NamedTuple):
    """Per-row means and unnormalized within-row real and absolute squared deviations."""

    values: torch.Tensor
    m2_real: torch.Tensor | None = None
    m2_abs: torch.Tensor | None = None


def observe_counts(estimator, H, model, samples, generator, chunk_size):
    counts, x = samples.counts, samples.configurations
    ends = counts.cumsum(0)
    total = int(ends[-1]) if len(ends) else 0
    mean = torch.zeros(len(x), dtype=torch.complex128, device=x.device)
    m2_abs = torch.zeros_like(mean.real)
    m2_real = torch.zeros_like(m2_abs)
    used = torch.zeros_like(counts)
    for start in range(0, total, chunk_size):
        occurrence = torch.arange(start, min(total, start + chunk_size), device=x.device)
        parent = torch.searchsorted(ends, occurrence, right=True)
        values = estimator(H, model, x[parent], generator=generator)
        if values.shape != parent.shape or values.device != x.device:
            raise ValueError("estimator must return [B] on the configuration device")
        values = values.to(torch.complex128)
        rows, inverse, n = torch.unique_consecutive(parent, return_inverse=True, return_counts=True)
        anchor = values[n.cumsum(0) - n]
        offset = values - anchor[inverse]
        shift = anchor.new_zeros(len(n)).index_add_(0, inverse, offset) / n
        deviations = offset - shift[inverse]
        batch_mean = anchor + shift
        previous = used[rows]
        combined = previous + n
        delta = batch_mean - mean[rows]
        ratio = n.double() / combined
        cross = previous * ratio
        mean[rows] += delta * ratio
        m2_real[rows] += (
            torch.zeros_like(cross).index_add_(0, inverse, deviations.real.square())
            + cross * delta.real.square()
        )
        m2_abs[rows] += (
            torch.zeros_like(cross).index_add_(0, inverse, deviations.abs().square())
            + cross * delta.abs().square()
        )
        used[rows] = combined
    return Observations(mean, m2_real, m2_abs)
