"""Global log scale and signed amplitudes for a sharded enumeration."""

import math

import torch

from nqs_torch._precision.failure import before_collective, optional_collective
from nqs_torch._wavefunction import (
    amplitude_from_logs,
    check_wavefunction_values,
    wavefunction_logs,
)
from nqs_torch.sampler import SampleBatch


def from_logs(x, logs, scale):
    amplitude = amplitude_from_logs(logs, scale)
    return SampleBatch(x, weights=amplitude.abs().square(), log_psi=logs), amplitude, scale


def _amplitudes(fn, x, chunk_size, scale):
    if not len(x):
        return x.new_empty(0, dtype=torch.complex128)
    parts = [
        check_wavefunction_values(fn(batch, log_scale=scale), batch)
        for batch in x.split(chunk_size)
    ]
    values = torch.cat(parts)
    return values.to(torch.complex128 if values.is_complex() else torch.float64)


def _log_scale(logs, parallel):
    zero = logs.real.isneginf()
    invalid = logs.real.isnan() | logs.real.isposinf()
    if logs.is_complex():
        invalid |= ~logs.imag.isfinite() & ~zero
    peak = logs.real.max() if len(logs) else logs.real.new_full((), -torch.inf)
    if parallel.group is None:
        bad, has_node = torch.stack((invalid.any() | ~peak.isfinite(), zero.any())).tolist()
        return None if bad else peak, has_node, logs.is_complex()
    # A common dtype is required for the ket gather, including empty ranks.
    flags = torch.stack((peak, invalid.any(), zero.any(), peak.new_full((), logs.is_complex())))
    stats = parallel.max_(flags)
    maximum, bad, has_node, is_complex = stats.tolist()
    scale = None if bad or not math.isfinite(maximum) else stats[0]
    return scale, bool(has_node), bool(is_complex)


def evaluate(model, x, chunk_size, parallel):
    fn = getattr(model, "amplitude", None)
    if fn is None:
        logs = before_collective(wavefunction_logs, model, x, chunk_size)
    else:

        def try_logs():
            try:
                return wavefunction_logs(model, x, chunk_size)
            except torch.OutOfMemoryError:
                raise
            except (ValueError, RuntimeError):
                return None

        # Log evaluation may fail on just one shard.
        logs, _ = optional_collective(try_logs, parallel, x.device)

    scale = None
    if logs is not None:
        scale, has_node, is_complex = _log_scale(logs, parallel)
        if scale is not None and (not has_node or fn is None):
            batch, amplitude, scale = from_logs(x, logs, scale)
            if is_complex:
                amplitude = amplitude.to(torch.complex128)
            return batch, amplitude, scale, has_node, False

    if fn is None:
        raise ValueError("enumeration needs a finite, nonzero wavefunction")
    fallback = scale is None
    if scale is None:
        initial = x.new_zeros((), dtype=torch.float64)
        raw = before_collective(_amplitudes, fn, x, chunk_size, initial)
        peak = raw.abs().max() if len(x) else raw.real.new_zeros(())
        stats = parallel.max_(torch.stack((peak, ~torch.isfinite(raw).all())))
        maximum, bad = stats.tolist()
        if bad or not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("enumeration needs a finite, nonzero wavefunction")
        scale = stats[0].log()
        del raw

    amplitude = before_collective(_amplitudes, fn, x, chunk_size, scale.detach())
    zero = amplitude == 0
    flags = torch.stack(
        (
            zero.any(),
            ~torch.isfinite(amplitude).all(),
            (~zero).any(),
            zero.new_full((), amplitude.is_complex()),
        )
    )
    has_node, bad, nonzero, is_complex = parallel.max_(flags.int()).tolist()
    if bad or not nonzero:
        raise ValueError("scaled amplitudes must be finite and nonzero in norm")
    if is_complex:
        amplitude = amplitude.to(torch.complex128)
    if fallback:
        # A negative real amplitude has phase pi, even away from nodes.
        logs = torch.where(zero, -torch.inf, amplitude.to(torch.complex128).log() + scale)
    batch = SampleBatch(x, weights=amplitude.abs().square(), log_psi=logs)
    return batch, amplitude, scale, bool(has_node), fallback
