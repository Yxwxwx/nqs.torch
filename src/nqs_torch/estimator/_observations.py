"""Bounded independent observations for compressed IID rows."""

from typing import NamedTuple

import torch

from nqs_torch._precision.failure import NumericalValueError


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
