"""Accumulate scaled log-amplitude ratios with row diagnostics."""

import numpy as np
import torch

from .._dispatch import (
    TRITON_COMPACT_MAX_EDGES_WITHOUT_CAPACITY,
    use_triton_reduction,
)
from .._precision.failure import NumericalValueError
from ..hamiltonian import PaddedConnections
from ..hamiltonian._proposal import log_magnitude


def _restore(scaled, scale):
    # Restore the exponent after reduction so a small prefactor or cancellation
    # can keep the result representable even when an unweighted ratio overflows.
    return torch.sign(scaled) * torch.exp(scale + scaled.abs().log())


def _reduce(rows, centers, neighbors, *, bra=None, log_multiplier=None):
    diagonal, offsets, _, values = rows
    if not len(values):
        return diagonal.to(centers.dtype)
    if bra is None:
        bra = torch.repeat_interleave(
            torch.arange(len(centers), device=centers.device),
            offsets.diff(),
            output_size=len(values),
        )
    delta = neighbors - centers[bra]
    log_abs = delta.real + log_magnitude(values)
    if log_multiplier is not None:
        log_abs += log_multiplier
    scale = torch.zeros_like(diagonal.real)
    scale.scatter_reduce_(0, bra, log_abs, reduce="amax", include_self=False)
    scale.masked_fill_(scale == -torch.inf, 0)
    factors = values.sgn() * (log_abs - scale[bra]).exp()
    if delta.is_complex():
        phase = torch.where(neighbors.real == -torch.inf, 0, delta.imag)
        rotation = torch.polar(torch.ones_like(phase), phase)
        rotation.masked_fill_(phase.abs() == torch.pi, -1)
        factors = factors * rotation
    total = torch.zeros_like(centers).index_add_(0, bra, factors)
    if total.is_complex():
        total = torch.complex(_restore(total.real, scale), _restore(total.imag, scale))
    else:
        total = _restore(total, scale)
    return diagonal + total


def _reduce_cpu(rows, centers, neighbors, *, validate=False, capacity=None):
    """Reduce packed rows by their contiguous segments, skipping empty rows."""
    diagonal, offsets, _, values = rows
    offsets, weights = offsets.numpy(force=True), values.numpy(force=True)
    if validate and (
        offsets.shape != (len(centers) + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(weights)
        or (offsets[1:] < offsets[:-1]).any()
    ):
        raise ValueError("invalid connection offsets")
    if not len(values):
        return diagonal.to(centers.dtype)
    count = np.diff(offsets)
    if validate and capacity is not None and (count > capacity).any():
        raise ValueError("PreparedRows.capacity is too small")
    active = count != 0
    first = offsets[:-1][active]
    bra = np.repeat(np.arange(len(count)), count)
    delta = neighbors.numpy() - centers.numpy()[bra]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        complex_values = np.iscomplexobj(weights)
        if complex_values:
            largest = np.maximum(abs(weights.real), abs(weights.imag))
            safe = np.where(largest > 0, largest, 1)
            r, i = weights.real / safe, weights.imag / safe
            norm = np.hypot(r, i)
            direction = (r + 1j * i) / np.where(largest > 0, norm, 1)
            log_weight = np.log(safe) + np.log(norm)
        else:
            direction = np.sign(weights)
            log_weight = np.log(abs(weights))
        log_abs = delta.real + log_weight
        scale = np.zeros(len(count))
        scale[active] = np.maximum.reduceat(log_abs, first)
        scale[scale == -np.inf] = 0
        terms = direction * np.exp(log_abs - scale[bra])

        def reduce(factor):
            total = np.zeros(len(count))
            total[active] = np.add.reduceat(factor, first)
            return np.copysign(np.exp(scale + np.log(abs(total))), total)

        if delta.dtype.kind != "c":
            return torch.from_numpy(diagonal.numpy(force=True) + reduce(terms))
        phase = np.where(neighbors.numpy().real == -np.inf, 0, delta.imag)
        negative = abs(phase) == np.pi
        data = diagonal.numpy(force=True).astype(np.complex128)
        if complex_values:
            real = np.where(negative, -1, np.cos(phase))
            imag = np.where(negative, 0, np.sin(phase))
            data.real += reduce(terms.real * real - terms.imag * imag)
            data.imag += reduce(terms.imag * real + terms.real * imag)
        elif np.all((phase == 0) | negative):
            data.real += reduce(np.where(negative, -terms, terms))
        else:
            data.real += reduce(terms * np.where(negative, -1, np.cos(phase)))
            data.imag += reduce(terms * np.where(negative, 0, np.sin(phase)))
    return torch.from_numpy(data)


def _torch_rows(rows, n, logs, inverse, dtype, reduce=_reduce, **kwargs):
    bad = torch.isnan(logs.real) | (logs.real == torch.inf)
    if logs.is_complex():
        bad |= ~torch.isfinite(logs.imag) & (logs.real != -torch.inf)
    centers = logs[:n] if inverse is None else logs[inverse[:n]]
    neighbors = logs[n:] if inverse is None else logs[inverse[n:]]
    zero = centers.real == -torch.inf
    code = torch.where(bad.any(), 2, zero.to(torch.uint8))
    centers = torch.where(zero, 0, centers)
    if dtype == torch.complex128 and not logs.is_complex():
        centers, neighbors = centers.to(dtype), neighbors.to(dtype)
    return reduce(rows, centers, neighbors, **kwargs), code


def _reduce_exact(rows, n, logs, inverse, dtype, query, nvidia, execution, packed):
    if query.fused or (packed and nvidia and isinstance(rows, PaddedConnections)):
        from .._kernels.triton.local_energy.reduce import reduce_rows

        return reduce_rows(
            rows.diagonal, rows.row_offsets, rows.values, logs, inverse, query.capacity
        )

    offsets = rows.row_offsets
    compact = (
        not query.compiled
        and execution == "auto"
        and offsets is not None
        and offsets.shape == (n + 1,)
        and offsets.dtype == torch.int64
        and offsets.device == logs.device
        and rows.diagonal.shape == (n,)
        and rows.values.ndim == 1
        and rows.diagonal.device == rows.values.device == logs.device
        and rows.diagonal.dtype in (torch.float64, torch.complex128)
        and rows.values.dtype == dtype
        and dtype in (torch.float64, torch.complex128)
    )
    if compact and nvidia and rows.diagonal.dtype == torch.float64:
        # The edge count bounds a row even without metadata. Keep this case to a small tile.
        capacity = query.capacity if query.capacity is not None else len(rows.values)
        if (
            query.capacity is not None or capacity <= TRITON_COMPACT_MAX_EDGES_WITHOUT_CAPACITY
        ) and use_triton_reduction(nvidia, dtype, capacity, False):
            from .._kernels.triton.local_energy.reduce import reduce_rows

            return reduce_rows(
                rows.diagonal.contiguous(),
                offsets.contiguous(),  # pyright: ignore[reportOptionalMemberAccess]
                rows.values.contiguous(),
                logs,
                inverse,
                capacity,
                validate=True,
            )
    if compact and logs.device.type == "cpu":
        return _torch_rows(
            rows, n, logs, inverse, dtype, _reduce_cpu, validate=True, capacity=query.capacity
        )
    reduce = _reduce_cpu if packed and logs.device.type == "cpu" else _reduce
    return _torch_rows(rows, n, logs, inverse, dtype, reduce)


def _checked_results(energies, statuses):
    codes = statuses[0] if len(statuses) == 1 else torch.cat(statuses)
    status = int(codes.max().item())
    if status == 3:
        raise ValueError("invalid connection offsets or PreparedRows.capacity is too small")
    if status == 2:
        raise NumericalValueError("model returned invalid logψ (NaN, +inf or nonfinite phase)")
    if status == 1:
        raise NumericalValueError(
            f"local energy is undefined at zero-amplitude rows "
            f"{(codes == 1).nonzero().flatten().tolist()}"
        )
    return energies[0] if len(energies) == 1 else torch.cat(energies)
