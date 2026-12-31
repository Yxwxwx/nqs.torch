"""Gauge-preserving multicolumn evaluation and shared polar row reductions."""

from __future__ import annotations

import torch

from nqs_torch._dispatch import (
    spatial_tile_rows,
    use_balanced_spatial_split,
    use_spatial_inference,
)
from nqs_torch._precision.failure import NumericalValueError, before_collective, optional_collective
from nqs_torch._wavefunction import (
    amplitude_from_logs,
    log_scale_axes,
    scaled_wavefunction,
    wavefunction_values,
)
from nqs_torch.hamiltonian._packed import unpack
from nqs_torch.hamiltonian._proposal import log_magnitude
from nqs_torch.memory import _inference_budget, _inference_workspace, _storage_bytes

from ._values import (
    _distinct_packed_codes,
    _ordered_reader,
    _packed_layout,
    _packed_order,
    _unique_state_rows,
)


def _eval_family_polar_no_grad(
    family,
    states: torch.Tensor,
    chunk_size: int,
    *,
    packed: tuple[int, int] | None = None,
    reader=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate all K columns on ``states`` as (unit_amp [N, K], log_scale [N, K]) without overflow.

    Never divides by a center amplitude; exact zeros have unit_amp=0 and log_scale=0.
    """
    n_states = int(getattr(family, "n_states", 1))
    is_multi = hasattr(family, "n_states")
    n = len(states) if packed is None else states.shape[-1]
    if n == 0:
        return (
            torch.empty((0, n_states), dtype=torch.complex128, device=states.device),
            torch.empty((0, n_states), dtype=torch.float64, device=states.device),
        )
    amp_chunks: list[torch.Tensor] = []
    scale_chunks: list[torch.Tensor] = []
    amp_fn = getattr(family, "amplitude", None)
    forward = family if reader is None else reader
    batches = states.split(chunk_size, dim=0 if packed is None else -1)
    # The ordered reader is enabled only for large, frozen Volta tiles.
    signed = (
        reader is not None
        and use_spatial_inference(states, "auto")
        and getattr(family, "real_amplitudes", False) is True
    )
    checks = (
        torch.zeros(len(batches), dtype=torch.int32, device=states.device)
        if signed
        else torch.empty(len(batches), dtype=torch.int8, device=states.device)
    )
    forward_error = None
    for i, batch in enumerate(batches):
        try:
            if packed is not None:
                batch = unpack(batch, *packed)
            logs = forward(batch) if is_multi else wavefunction_values(forward, batch).unsqueeze(1)
        except (MemoryError, torch.OutOfMemoryError):
            raise
        except Exception as error:
            forward_error = error
            break
        if (
            signed
            and logs.dtype == torch.complex128
            and logs.device == states.device
            and logs.shape == (len(batch), n_states)
            and 0 < logs.numel() < 2**30
            and logs.is_contiguous()
            and not logs.is_conj()
            and not logs.is_neg()
        ):
            from .._kernels.triton.local_energy.reduce import signed_polar

            unit, shift = signed_polar(logs, checks[i])
            amp_chunks.append(unit)
            scale_chunks.append(shift)
            continue
        log_real = logs.real.to(torch.float64)
        is_node = log_real.isneginf()
        has_nan = log_real.isnan()
        bad = log_real.isposinf()
        shift = torch.where(is_node, torch.zeros_like(log_real), log_real)
        if logs.is_complex():
            imag = logs.imag
            nonfinite_phase = ~imag.isfinite()
            has_nan |= imag.isnan()
            bad |= nonfinite_phase & ~is_node
            safe_imag = imag.masked_fill(is_node | nonfinite_phase, 0).to(torch.float64)
            if getattr(family, "real_amplitudes", False) is True:
                unit = torch.where(is_node, torch.zeros_like(shift), torch.cos(safe_imag))
            else:
                unit = torch.polar(
                    torch.where(is_node, torch.zeros_like(shift), torch.ones_like(shift)), safe_imag
                )
        else:
            unit = torch.where(is_node, torch.zeros_like(shift), torch.ones_like(shift))
        torch.amax(torch.where(has_nan, 2, bad.to(checks.dtype)), dim=(0, 1), out=checks[i])
        amp_chunks.append(unit)
        scale_chunks.append(shift)

    # Read the flags together so every inference tile can stay on the device stream.
    for i, status in enumerate(checks[: len(amp_chunks)].tolist()):
        if status == 0:
            continue
        if status == 2:
            raise NumericalValueError("wavefunction returned NaN log amplitudes in apply_operator")
        if amp_fn is None:
            raise NumericalValueError(
                "wavefunction returned nonfinite log amplitudes in apply_operator"
            )
        batch = batches[i] if packed is None else unpack(batches[i], *packed)
        raw = amp_fn(batch, log_scale=0.0)
        if not is_multi:
            raw = raw.unsqueeze(1)
        raw = raw.to(torch.complex128 if raw.is_complex() else torch.float64)
        if not bool(torch.isfinite(raw).all()):
            raise NumericalValueError(
                "wavefunction amplitude returned nonfinite values in apply_operator"
            )
        if raw.is_complex():
            component = torch.maximum(raw.real.abs(), raw.imag.abs())
            bound = component.masked_fill(component == 0, 1)
            raw = torch.complex(raw.real / bound, raw.imag / bound)
            component_log = bound.log()
        else:
            component_log = 0.0
        mag = raw.abs()
        nz = mag > 0
        scale_chunks[i] = (mag.log() + component_log).masked_fill(~nz, 0)
        amp_chunks[i] = torch.where(
            nz, raw / torch.where(nz, mag, torch.ones_like(mag)), torch.zeros_like(raw)
        )

    if forward_error is not None:
        raise forward_error
    dtype = amp_chunks[0].dtype
    for c in amp_chunks[1:]:
        dtype = torch.promote_types(dtype, c.dtype)
    amps = torch.cat([c.to(dtype) for c in amp_chunks], dim=0)
    scales = torch.cat(scale_chunks, dim=0)
    return amps, scales


def _eval_family_scaled_grad(
    family, states: torch.Tensor, log_scale: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Differentiable evaluation of exp(-log_scale) * psi_a(states) with shape [N, K]."""
    n_states = int(getattr(family, "n_states", 1))
    is_multi = hasattr(family, "n_states")
    n = len(states)
    if n == 0:
        return torch.empty((0, n_states), dtype=torch.complex128, device=states.device)
    log_scale = log_scale_axes(log_scale, n, n_states, states.device)
    amp_fn = getattr(family, "amplitude", None)
    chunks: list[torch.Tensor] = []
    for start in range(0, n, chunk_size):
        batch = states[start : start + chunk_size]
        s_chunk = (
            log_scale[start : start + len(batch)]
            if log_scale.ndim and log_scale.shape[0] != 1
            else log_scale
        )
        if not is_multi:
            shift = s_chunk.reshape(()) if s_chunk.numel() == 1 else s_chunk[:, 0]
            val = scaled_wavefunction(family, batch, shift).unsqueeze(1)
        elif amp_fn is not None:
            val = amp_fn(batch, log_scale=s_chunk)
        else:
            val = amplitude_from_logs(family(batch), s_chunk)
        chunks.append(val)
    dtype = chunks[0].dtype
    for c in chunks[1:]:
        dtype = torch.promote_types(dtype, c.dtype)
    return torch.cat([c.to(dtype) for c in chunks], dim=0)


def _coefficient_polar(value):
    if value.is_complex():
        # A finite complex coefficient can have modulus outside the dtype.
        scale = torch.maximum(value.real.abs(), value.imag.abs())
        bound = torch.where(scale != 0, scale, 1)
        unit = torch.complex(value.real / bound, value.imag / bound).sgn()
        return unit, log_magnitude(value)
    return value.sgn(), value.abs().log()


def _reduce_polar_rows(
    diagonal: torch.Tensor,
    offsets: torch.Tensor,
    values: torch.Tensor,
    center_amp: torch.Tensor,
    center_scale: torch.Tensor,
    nbr_amp: torch.Tensor,
    nbr_scale: torch.Tensor,
    log_multiplier: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overflow-safe reduction of sum_y H_{xy} exp(-s_{xa}) psi_a(y) for all K columns."""
    b, k = center_amp.shape
    dtype = torch.promote_types(torch.promote_types(diagonal.dtype, values.dtype), center_amp.dtype)
    if dtype == torch.float32:
        dtype = torch.float64
    elif dtype == torch.complex64:
        dtype = torch.complex128

    diag_c = diagonal.to(dtype)
    val_c = values.to(dtype)
    diag_phase, diag_magnitude = _coefficient_polar(diag_c)
    edge_phase, edge_magnitude = _coefficient_polar(val_c)
    c_amp = center_amp.to(dtype)
    n_amp = nbr_amp.to(dtype)

    # Diagonal contribution: diag_x * c_amp[x, a] * exp(center_scale[x, a] - target_log_scale[x, a])
    diag_nonzero = (diag_c != 0)[:, None] & (c_amp != 0)
    diag_log = torch.where(
        diag_nonzero,
        diag_magnitude[:, None] + center_scale,
        torch.full_like(center_scale, -torch.inf),
    )

    if len(val_c) == 0:
        return diag_phase[:, None] * c_amp, diag_log

    bra = torch.repeat_interleave(
        torch.arange(b, device=diagonal.device),
        offsets.diff(),
        output_size=len(val_c),
    )
    edge_nonzero = (val_c != 0)[:, None] & (n_amp != 0)
    edge_log = torch.where(
        edge_nonzero,
        edge_magnitude[:, None] + nbr_scale,
        torch.full_like(nbr_scale, -torch.inf),
    )

    if log_multiplier is not None:
        edge_log = edge_log + log_multiplier[:, None]

    # Per-(row, state) peak log scale across diagonal and all connected off-diagonals
    peak = diag_log.clone()
    peak.scatter_reduce_(0, bra[:, None].expand(-1, k), edge_log, reduce="amax", include_self=True)
    safe_peak = torch.where(peak.isfinite(), peak, torch.zeros_like(peak))

    # Accumulate stabilized terms in FP64/complex128 at scale `safe_peak`
    diag_term = torch.where(
        diag_nonzero,
        diag_phase[:, None] * c_amp * (diag_log - safe_peak).clamp_max(0.0).exp(),
        torch.zeros_like(c_amp),
    )
    edge_term = torch.where(
        edge_nonzero,
        edge_phase[:, None] * n_amp * (edge_log - safe_peak[bra]).clamp_max(0.0).exp(),
        torch.zeros_like(n_amp),
    )
    # Sum each ordered row before adding the diagonal. Individually tiny
    # edges can all round away when accumulated into a large center value.
    if edge_term.device.type in ("cpu", "cuda"):
        parts = torch.view_as_real(edge_term) if edge_term.is_complex() else edge_term
        total = torch.segment_reduce(parts, "sum", offsets=offsets)
        if edge_term.is_complex():
            total = torch.view_as_complex(total)
    else:
        total = torch.zeros_like(diag_term).index_add_(0, bra, edge_term)
    return diag_term + total, safe_peak


def _ordered_polar(family, codes, chunk_size, packed, budget):
    # Unique scratch dies before inference. Keys, inverse, boundaries and a tile view remain.
    reader = _ordered_reader(family, codes, chunk_size) if 96 * len(codes) <= budget else None
    live = 24 * len(codes) if reader is not None else 0
    with _inference_workspace(budget - live):
        return _eval_family_polar_no_grad(family, codes, chunk_size, packed=packed, reader=reader)


def shared_polar_rows(evaluate, parallel, device):
    """Offer at most one common inference window to replicated wavefunctions.

    Each worker still draws and reduces its own ordered edges. Only independent
    ket values can move between workers, including both signs and log scales.
    """
    if parallel.size != 2 or device.type != "cuda":
        return evaluate(None)

    joined = False

    def share(family, codes, chunk_size, packed):
        nonlocal joined
        if joined:
            return None
        budget = _inference_budget.get()
        layout = _packed_layout(family, codes, packed[1], chunk_size)
        if (
            budget is None
            or layout is None
            or (
                layout.flip_parity is None
                and (layout.prefix_first or not use_balanced_spatial_split(codes))
            )
            or len(codes) < 1 << 17
            or spatial_tile_rows(device) is None
            or torch.are_deterministic_algorithms_enabled()
        ):
            return None
        k = family.n_states
        real = getattr(family, "real_amplitudes", False) is True
        width = 2 if real else 3
        parity = 2 if layout.flip_parity is None else layout.flip_parity
        encoding = parity + 4 * int(layout.prefix_first) + 8 * int(real)
        metadata = (len(codes), budget, packed[0], codes.element_size(), k, encoding)
        joined = True
        ready, records = optional_collective(lambda: True, parallel, device, metadata=metadata)
        if not ready or any(row[2:] != metadata[2:] for row in records):
            return None
        counts = [row[0] for row in records]
        # Padded codes, ordering scratch, inverse and both copies of polar values.
        scratch = sum(counts) * (192 + 32 * width * k)
        if 3 * scratch > 2 * min(row[1] for row in records):
            return None
        pooled = parallel.gather_vector(codes, counts, prepare=before_collective)

        def shard():
            # Without spin reversal only identical configurations can share their value.
            keys, inverse = (
                torch.unique(pooled, return_inverse=True)
                if layout.flip_parity is None
                else (pooled, None)
            )
            ordered, restore, phase = layout(keys, partitions=parallel.size, sites=packed[0])
            if inverse is not None:
                restore = restore[inverse]
            del keys, inverse
            shards = torch.tensor_split(ordered, parallel.size)
            # Sorting has finished. Only these backing stores and polar chunks overlap inference.
            live = _storage_bytes(device, (pooled, ordered, restore, phase))
            live += 16 * width * k * len(shards[parallel.rank])
            unit, scale = _ordered_polar(
                family, shards[parallel.rank], chunk_size, packed, budget - live
            )
            if (real and unit.is_complex()) or unit.shape != (len(shards[parallel.rank]), k):
                raise ValueError("invalid polar values for packed rows")
            if real:
                values = torch.stack((unit, scale), dim=-1)
            else:
                unit = unit.to(torch.complex128)
                values = torch.stack((unit.real, unit.imag, scale), dim=-1)
            return values.flatten(), [len(s) * width * k for s in shards], restore, phase

        local, sizes, restore, phase = before_collective(shard)
        values = parallel.gather_vector(local, sizes, prepare=before_collective)
        start = sum(counts[: parallel.rank])
        section = slice(start, start + len(codes))
        parts = values.view(-1, k, width)[restore[section]].unbind(-1)
        unit = parts[0] if real else torch.complex(parts[0], parts[1])
        if phase is not None:
            unit = unit * phase[section, None]
        return unit, parts[-1]

    try:
        return evaluate(share)
    finally:
        # An empty, incompatible or failed worker must decline its peer's offer.
        if not joined:
            optional_collective(lambda: None, parallel, device, metadata=(0,) * 6)


def _packed_polar(family, codes, chunk_size, packed):
    """Apply an optional common row order, then restore every original signed ket."""
    budget = _inference_budget.get()
    if budget is not None and (
        plan := _packed_order(
            family, codes, packed[1], chunk_size, 2 * budget // 3, sites=packed[0]
        )
    ):
        (ordered, restore, phase), _ = plan
        # The sort is over. Retain the maps and both copies of complex units and real scales.
        live = _storage_bytes(codes.device, (ordered, restore, phase))
        live += 48 * len(codes) * getattr(family, "n_states", 1)
        amp, scale = _ordered_polar(family, ordered, chunk_size, packed, budget - live)
        values = amp[restore]
        if phase is not None:
            values.mul_(phase[:, None])
        return values, scale[restore]
    return _eval_family_polar_no_grad(family, codes, chunk_size, packed=packed)


def _frozen_polar_action(
    family,
    centers,
    diagonal,
    offsets,
    neighbors,
    values,
    log_multiplier,
    packed,
    dims,
    execution,
    chunk_size,
    share=None,
):
    if packed is None:
        states = torch.cat((centers, neighbors)) if len(values) else centers
        unique, inverse = _unique_state_rows(states, dims, execution)
        amp, scale = _eval_family_polar_no_grad(family, unique, chunk_size)
    else:
        codes, bits = packed
        unique, inverse = _distinct_packed_codes(codes, neighbors, codes.device.type == "cuda")
        encoding = (centers.shape[1], bits)
        shared = None if share is None else share(family, unique, chunk_size, encoding)
        amp, scale = (
            shared if shared is not None else _packed_polar(family, unique, chunk_size, encoding)
        )
        if len(values) >= 65536 and use_spatial_inference(values, execution):
            from .._kernels.triton.local_energy.reduce import indexed_polar_rows

            result = indexed_polar_rows(
                diagonal, offsets, values, amp, scale, inverse, log_multiplier
            )
            if result is not None:
                return result
    bra, ket = inverse.split((len(centers), len(values)))
    return _reduce_polar_rows(
        diagonal,
        offsets,
        values,
        amp[bra],
        scale[bra],
        amp[ket],
        scale[ket],
        log_multiplier,
    )
