"""Bounded independent observations for compressed IID rows."""

from collections.abc import Callable
from typing import NamedTuple

import torch

from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.sampler import SampleBatch


class Observations(NamedTuple):
    """Per-row means and unnormalized within-row real and absolute squared deviations."""

    values: torch.Tensor
    m2_real: torch.Tensor | None = None
    m2_abs: torch.Tensor | None = None


def observe_counts(
    estimator: Callable[..., torch.Tensor],
    H: object,
    model: object,
    samples: SampleBatch,
    generator: torch.Generator | None,
    chunk_size: int,
) -> Observations:
    """Estimate each IID occurrence and merge moments in the original row order."""
    counts, x = samples.counts, samples.configurations
    if counts is None or chunk_size < 1:
        raise ValueError("counted observations require counts and a positive chunk_size")
    ends = counts.cumsum(0)
    total = 0
    if len(ends):
        invalid = ((counts < 0) | (ends < 0)).any()
        total = int(torch.where(invalid, -1, ends[-1]))
        if total < 0:
            raise ValueError("counts must be nonnegative with an int64 total")
    mean = torch.zeros(len(x), dtype=torch.complex128, device=x.device)
    m2_abs = torch.zeros_like(mean.real)
    m2_real = torch.zeros_like(m2_abs)
    carry = None
    for start in range(0, total, chunk_size):
        stop = min(total, start + chunk_size)
        occurrence = torch.arange(start, stop, device=x.device)
        parent = torch.searchsorted(ends, occurrence, right=True)
        values = estimator(H, model, x[parent], generator=generator)
        if values.shape != parent.shape or values.device != x.device:
            raise ValueError("estimator must return [B] on the configuration device")
        values = values.to(torch.complex128)
        rows, inverse, n = torch.unique_consecutive(parent, return_inverse=True, return_counts=True)
        anchor = values[n.cumsum(0) - n]
        # Only one row can cross each boundary. Keep its first draw as origin
        # until the final chunk so roundoff in a large common offset never enters M2.
        previous = None
        if carry is not None:
            previous = (start - ends[rows] + counts[rows]).clamp_min_(0)
            anchor = torch.where(previous > 0, carry, anchor)
        offset = values - anchor[inverse]
        shift = anchor.new_zeros(len(n)).index_add_(0, inverse, offset) / n
        deviations = offset - shift[inverse]
        real = torch.zeros_like(shift.real).index_add_(0, inverse, deviations.real.square())
        absolute = torch.zeros_like(real).index_add_(0, inverse, deviations.abs().square())
        if previous is not None:
            old = mean[rows]
            delta = shift - old
            ratio = n.double() / (previous + n)
            cross = previous * ratio
            shift = old + ratio * delta
            real += cross * delta.real.square()
            absolute += cross * delta.abs().square()
        if stop < total:
            carry = anchor[-1].clone()
            anchor = torch.where(ends[rows] <= stop, anchor, 0)
        mean[rows] = anchor + shift
        m2_real[rows] += real
        m2_abs[rows] += absolute
    return Observations(mean, m2_real, m2_abs)


def observe(estimator, H, model, samples, generator, chunk_size, known):
    """Dispatch row or compressed estimators before entering a collective."""
    batch_estimator = getattr(estimator, "estimate_batch", None)
    if samples.counts is None and known is None:
        obs = Observations(estimator(H, model, samples.configurations, generator=generator))
    elif batch_estimator is not None:
        obs = batch_estimator(
            H,
            model,
            samples,
            generator=generator,
            chunk_size=chunk_size,
            **({"known_logs": known} if known is not None else {}),
        )
    else:
        obs = observe_counts(estimator, H, model, samples, generator, chunk_size)
    shape = (len(samples.configurations),)
    device = samples.configurations.device
    if (
        not isinstance(obs.values, torch.Tensor)
        or obs.values.shape != shape
        or obs.values.device != device
    ):
        raise ValueError("estimator must return [B] on the configuration device")
    if (obs.m2_real is None) != (obs.m2_abs is None) or any(
        t.shape != shape or t.device != device or not t.is_floating_point()
        for t in (obs.m2_real, obs.m2_abs)
        if t is not None
    ):
        raise ValueError("both within-row moments must be real [B] on the configuration device")
    return obs


def center_observations(obs, weights, parallel):
    """Globally center weighted observables, including empty ranks."""
    values = obs.values
    # Empty ranks and real/complex model outputs need agreement on collective dtype.
    values = values.to(torch.complex128)
    anchor = (
        torch.view_as_real(values).amax(0)
        if len(values)
        else values.real.new_full((2,), -torch.inf)
    )
    invalid = ~torch.isfinite(values).all()
    if obs.m2_real is not None:
        assert obs.m2_abs is not None
        invalid |= ~(
            torch.isfinite(obs.m2_real)
            & torch.isfinite(obs.m2_abs)
            & (obs.m2_real >= 0)
            & (obs.m2_abs >= 0)
        ).all()
    checks = parallel.max_(torch.cat((anchor, invalid[None])))
    if checks[2]:
        raise NumericalValueError("estimator returned nonfinite sample values")
    # Remove a common offset before the reduction so a constant observable has zero force.
    anchor = torch.complex(checks[0], checks[1])
    offsets = values - anchor
    shift = parallel.sum_((weights * offsets).sum())
    return values, anchor + shift, offsets - shift
