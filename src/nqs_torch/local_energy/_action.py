"""Node-safe multi-column Hamiltonian action B_{ia} = exp(-s_{ia}) sum_y H_{x_i y} psi_a(y)."""

from __future__ import annotations

from math import isfinite
from operator import index
from typing import Literal, cast

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch._dispatch import (
    packed_direct_value_budget,
    spatial_tile_rows,
    use_nvidia_triton,
    use_spatial_inference,
    validate_execution,
)
from nqs_torch._precision.failure import NumericalValueError, before_collective, optional_collective
from nqs_torch._wavefunction import (
    amplitude_from_logs,
    equilibrate_nes_tuples,
    fill_nes_amplitudes,
    log_scale_axes,
    recover_amplitude_rows,
    recover_nes_pivots,
    scale_amplitude,
    scaled_wavefunction,
    wavefunction_values,
)
from nqs_torch.hamiltonian import Connections, PackedRows
from nqs_torch.hamiltonian._local_rows import (
    configurations_for_rows,
    direct_plan,
    exact_rows,
    semistochastic_rows,
)
from nqs_torch.hamiltonian._packed import unpack
from nqs_torch.hamiltonian._proposal import log_magnitude
from nqs_torch.linalg import repeated_rows
from nqs_torch.memory import _inference_budget, _inference_workspace, _storage_bytes

from ._api import (
    _distinct_packed_codes,
    _draw_blocks,
    _join_sampled_rows,
    _occupation_prior,
    _on_row_device,
    _ordered_reader,
    _packed_layout,
    _packed_order,
    _sample_packed_block,
    _unique_state_rows,
)
from ._sampling import check_generator, direct_events, event_terms, row_events

ActionMethod = Literal["exact", "semistochastic", "systematic", "direct"]


def born_local_matrix(phi, action):
    """Factor the same nonsingular Born tuple matrices used for action and derivatives."""
    dtype = torch.promote_types(phi.dtype, action.dtype)
    phi, action = phi.to(dtype), action.to(dtype)
    lu, pivots, info = torch.linalg.lu_factor_ex(phi)
    if bool(((info != 0) | repeated_rows(phi, signed=True)).any()):
        raise NumericalValueError("NES Born measure contains a singular Phi matrix")
    matrix = torch.linalg.lu_solve(lu, pivots, action)
    if not bool(matrix.isfinite().all()):
        raise NumericalValueError("NES Born matrix local energy is nonfinite")
    return matrix, lu, pivots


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
            or layout.flip_parity is None
            or len(codes) < 1 << 17
            or spatial_tile_rows(device) is None
            or torch.are_deterministic_algorithms_enabled()
        ):
            return None
        k = family.n_states
        real = getattr(family, "real_amplitudes", False) is True
        width = 2 if real else 3
        encoding = layout.flip_parity + 2 * int(layout.prefix_first) + 4 * int(real)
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
            ordered, restore, phase = layout(pooled, partitions=parallel.size, sites=packed[0])
            assert phase is not None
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
        return unit * phase[section, None], parts[-1]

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


def _event_rows(diagonal, strong, weak, draws):
    rows, states, values, multiplier = event_terms(strong, weak, draws)
    # Even deterministic events may be grouped by operator path, not by bra.
    rows, order = rows.sort(stable=True)
    boundaries = torch.arange(len(diagonal) + 1, device=rows.device)
    offsets = torch.searchsorted(rows, boundaries)
    return offsets, states[order], values[order], None if multiplier is None else multiplier[order]


def _draw_ranges(size, draws, schedule):
    start = 0
    for count, budget in schedule or ((size, draws),):
        if count:
            yield start, start + count, budget
            start += count


def _packed_action_blocks(
    provider,
    x,
    row_chunk,
    threshold,
    draws,
    generator,
    n_states,
    budget,
    *,
    direct=False,
    systematic=False,
    schedule=None,
    extra_bytes=0,
):
    # A pending block retains packed codes, coefficients, weights and offsets.
    # Only the current window needs inverse maps and polar intermediates.
    event_bytes = 128 + 64 * n_states
    pending_bytes = 80
    managed = budget is not None
    budget = 192 << 20 if budget is None else budget
    slots = (provider.packed_slots if direct else provider.slots) + draws
    row_bytes = (event_bytes + pending_bytes) * slots
    if direct and hasattr(provider, "draw_limit"):
        row_chunk = min(row_chunk, provider.draw_limit(draws))
    draw_rows = min(row_chunk, len(x))
    row_chunk = min(draw_rows, max(1, budget // row_bytes))
    # Two int64 uniforms per weak draw. Reserve their backing storage while
    # processing smaller event windows. Direct sampling interleaves other draws.
    if not direct and row_chunk < draw_rows:
        level_bytes = 16 * draws
        draw_rows = max(row_chunk, min(draw_rows, budget // (8 * level_bytes)))
        if draw_rows > row_chunk:
            budget -= draw_rows * level_bytes
            row_chunk = max(1, budget // row_bytes)
    else:
        draw_rows = row_chunk
    site_amplitudes = (
        _occupation_prior(provider, x, budget) if not direct and n_states > 1 else None
    )
    window_budget = budget + extra_bytes
    if managed and site_amplitudes is not None:
        # A one-word proposal retains a key, coefficient and weight per event,
        # plus a center, diagonal and at most two offsets per bra.
        pending_row = 32 * slots + 40
        retained_limit = window_budget // event_bytes
        # The RNG call still spans draw_rows. Only widen work on the resulting levels.
        if extra_bytes and draw_rows > row_chunk and budget >= row_bytes:
            budget = window_budget
            row_chunk = min(draw_rows, budget // row_bytes)
    else:
        pending_row = 0
        retained_limit = (budget - pending_bytes * row_chunk * slots) // event_bytes
    blocks = []
    count = start = stop = 0

    def partitions():
        for lo, hi, m in _draw_ranges(len(x), draws, schedule):
            for batch, levels in _draw_blocks(x[lo:hi], draw_rows, row_chunk, m, generator):
                yield batch, levels, m
                del levels

    for batch, levels, m in partitions():
        block = _sample_packed_block(
            provider,
            batch,
            threshold,
            m,
            generator,
            direct=direct,
            max_events=budget // (event_bytes + pending_bytes),
            candidate_budget=budget // 4,
            site_amplitudes=site_amplitudes,
            systematic=systematic,
            levels=levels,
        )
        del levels
        size = len(block[4])
        if blocks and count + size > retained_limit:
            window = _join_sampled_rows(blocks)
            blocks.clear()
            yield start, stop, window
            del window
            count = 0
            start = stop
        blocks.append(block)
        count += size
        stop += len(batch)
        # Only an unjoined successor overlaps the current polar reduction.
        pending = min(row_chunk, len(x) - stop) * pending_row
        if (
            stop == len(x)
            or count >= retained_limit
            or count * event_bytes + pending > window_budget
        ):
            window = _join_sampled_rows(blocks)
            blocks.clear()
            del block
            yield start, stop, window
            del window
            count = 0
            start = stop


def apply_operator(
    H,
    family,
    x: torch.Tensor,
    *,
    log_scale: float | torch.Tensor = 0.0,
    chunk_size: int = 4096,
    execution: str = "auto",
    method: ActionMethod = "exact",
    threshold: float = 0.0,
    n_draws: int = 100,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Compute node-safe scaled operator action B_{ia} = exp(-s_{ia}) (H psi_a)(x_i).

    Generates bra-row Hamiltonian connections once per physical configuration ``x``
    and reuses them across all ``K`` candidate states. Never divides by center
    amplitudes ``psi_a(x_i)`` so single-entry and global nodes remain exact.

    With ``method="systematic"``, weak draws use randomly shifted equally
    spaced quantiles. Estimates are unbiased but draws within a row are correlated.

    Returns shape ``[B, K]`` for a multi-state family (having ``.n_states``) or
    ``[B]`` for an ordinary single-state ``nn.Module``.
    """
    return cast(
        torch.Tensor,
        _apply_operator(
            H,
            family,
            x,
            log_scale=log_scale,
            chunk_size=chunk_size,
            execution=execution,
            method=method,
            threshold=threshold,
            n_draws=n_draws,
            generator=generator,
        ),
    )


@_on_row_device
def _apply_operator(
    H,
    family,
    x,
    *,
    log_scale: float | torch.Tensor = 0.0,
    chunk_size=4096,
    execution="auto",
    method="exact",
    threshold=0.0,
    n_draws=100,
    generator=None,
    return_polar=False,
    neighbor_chunk_size=None,
    neighbor_extra_bytes=0,
    draw_schedule=None,
    share=None,
):
    validate_execution(execution)
    if method not in ("exact", "semistochastic", "systematic", "direct"):
        raise ValueError(
            "apply_operator method must be 'exact', 'semistochastic', 'systematic' or 'direct'"
        )
    chunk_size = index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if neighbor_chunk_size is None:
        neighbor_chunk_size = chunk_size
    if method != "exact":
        threshold = float(threshold)
        n_draws = index(n_draws)
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if n_draws < 0:
            raise ValueError("n_draws must be nonnegative")
        if draw_schedule:
            # Plan for the largest stratum, including the CUDA level buffers.
            n_draws = max(m for _, m in draw_schedule)
    x, dims = configurations_for_rows(H, x, execution)
    if method != "exact" and threshold > 0:
        check_generator(generator, x.device)
    is_multi = hasattr(family, "n_states")
    n_states = int(getattr(family, "n_states", 1))
    b = len(x)
    target_scale = log_scale_axes(log_scale, b, n_states, x.device).expand(b, n_states)
    if b == 0:
        empty = torch.empty((0, n_states), dtype=torch.complex128, device=x.device)
        if return_polar:
            return empty, empty.real
        return empty if is_multi else empty[:, 0]

    nvidia = is_nvidia(x.device)
    grad_enabled = torch.is_grad_enabled()
    if return_polar and grad_enabled:
        raise ValueError("polar operator action requires a frozen wavefunction evaluation")
    logical = None
    proposal = None
    row_eval = None
    counted_capacity = 0
    direct = method == "direct" and threshold > 0
    if method == "exact" or threshold <= 0.0:
        row_plan = exact_rows(H, x, chunk_size, execution, nvidia)
        row_eval = row_plan.evaluate
        row_chunk = min(chunk_size, max(1, row_plan.row_chunk))
        use_semi = False
    else:
        packed_sampling = (
            not grad_enabled and 0 < n_draws <= 4096 and use_nvidia_triton(x.device, execution)
        )
        if direct:
            proposal, packed = direct_plan(
                H, threshold=threshold, device=x.device, execution=execution
            )
            logical = proposal if packed and packed_sampling else None
            limit = (
                packed_direct_value_budget(x.device)
                // max(getattr(logical, "draw_slots", logical.packed_slots), n_draws)
                if logical is not None
                else min(getattr(proposal, "row_chunk", 64), (1 << 17) // max(1, n_draws))
            )
        else:
            row_eval, capacity, logical = semistochastic_rows(H, x, execution, packed_sampling)
            if packed_sampling and not torch.are_deterministic_algorithms_enabled():
                counted_capacity = capacity
            if logical is not None and not logical.slots:
                logical = None
            limit = (
                (1 << 24) // max(logical.slots, n_draws)
                if logical is not None
                else (1 << 20) // max(1, capacity or 64, n_draws)
            )
        row_chunk = min(chunk_size, max(1, limit))
        use_semi = True

    # In exact no-grad mode, deduplicate repeated center configurations across [B, K, L] tuples
    # so Hamiltonian connections and neighbor evaluations run once per unique physical row.
    # Keep per-unique-row polar (total, safe_peak) so per-row target_log_scale never overflows.
    center_inverse = None
    orig_target_scale = target_scale
    if not use_semi and not grad_enabled and b > 1:
        uniq_x, inv = _unique_state_rows(x, dims, execution)
        if len(uniq_x) < b:
            center_inverse = inv
            x = uniq_x
            b = len(x)

    outputs: list[torch.Tensor] = []
    peak_outputs: list[torch.Tensor] = []
    n_sites = x.shape[1]

    budget = _inference_budget.get()
    inference_budget = budget
    if logical is not None:
        if budget is not None:
            inference_budget = (budget + neighbor_extra_bytes) // 2
        blocks = _packed_action_blocks(
            logical,
            x,
            row_chunk,
            float(threshold),
            n_draws,
            generator,
            n_states,
            None if budget is None else budget // 2,
            direct=direct,
            systematic=method == "systematic",
            schedule=draw_schedule,
            extra_bytes=neighbor_extra_bytes // 2,
        )
        # map releases each packed window before the next one is assembled.
        windows = map(lambda block: (*block, n_draws), blocks)
    else:
        windows = (
            (start, min(hi, start + row_chunk), None, m)
            for lo, hi, m in _draw_ranges(b, n_draws, draw_schedule)
            for start in range(lo, hi, row_chunk)
        )
    for start, stop, block, row_draws in windows:
        centers = x[start:stop]
        scale_chunk = None if center_inverse is not None else target_scale[start:stop]
        log_multiplier = None
        packed = None
        if block is not None:
            assert logical is not None
            codes, diagonal, offsets, nbr_states, values, log_multiplier, _ = block
            packed = codes, logical.bits
        elif proposal is not None:
            diagonal, strong, weak = direct_events(proposal, centers, n_draws, generator)
            offsets, nbr_states, values, log_multiplier = _event_rows(
                diagonal, strong, weak, n_draws
            )
        else:
            assert row_eval is not None
            raw_rows = row_eval(centers)
            if isinstance(raw_rows, PackedRows):
                diagonal, offsets, nbr_states, values = raw_rows.compact_connections()
                if not grad_enabled and (
                    x.device.type == "cpu" or use_nvidia_triton(x.device, execution)
                ):
                    packed = (raw_rows.centers, raw_rows.bits)
                else:
                    nbr_states = unpack(nbr_states, n_sites, raw_rows.bits)
            else:
                diagonal, offsets, nbr_states, values = raw_rows
            if use_semi:
                states = nbr_states.movedim(-1, 0) if packed is not None else nbr_states
                _, strong, weak = row_events(
                    Connections(diagonal, offsets, states, values),
                    threshold,
                    row_draws,
                    generator,
                    systematic=method == "systematic",
                    compress=0 < 4 * counted_capacity <= row_draws
                    and len(centers) * row_draws >= 8192,
                )
                offsets, states, values, log_multiplier = _event_rows(
                    diagonal, strong, weak, row_draws
                )
                del strong, weak
                nbr_states = states.movedim(0, -1) if packed is not None else states

        if not grad_enabled:
            with _inference_workspace(inference_budget):
                res, peak_part = _frozen_polar_action(
                    family,
                    centers,
                    diagonal,
                    offsets,
                    nbr_states,
                    values,
                    log_multiplier,
                    packed,
                    dims,
                    execution,
                    neighbor_chunk_size if len(values) else chunk_size,
                    share=share if start == 0 and stop == b else None,
                )
            if center_inverse is not None or return_polar:
                peak_outputs.append(peak_part)
            else:
                assert scale_chunk is not None
                res = scale_amplitude(res, peak_part - scale_chunk)
        else:
            assert scale_chunk is not None
            combined = torch.cat((centers, nbr_states), dim=0) if len(nbr_states) else centers
            common_gauge = None
            if log_multiplier is None:
                with torch.no_grad():
                    uniq, inv = _unique_state_rows(combined, dims, execution)
                    units, uniq_s = _eval_family_polar_no_grad(family, uniq, chunk_size)
                    floor = torch.where(units != 0, uniq_s, torch.inf).amin(0)
                    col_ref = uniq_s.amax(0)
                    if bool(
                        ((col_ref - floor) < 70).all() & ((col_ref - scale_chunk).abs() < 70).all()
                    ):
                        common_gauge = uniq, inv, col_ref
            bra = torch.repeat_interleave(
                torch.arange(len(centers), device=centers.device),
                offsets.diff(),
                output_size=len(values),
            )
            if common_gauge is not None:
                uniq, inv, col_ref = common_gauge
                amp = _eval_family_scaled_grad(family, uniq, col_ref[None, :], chunk_size)[inv]
                coefficients = torch.cat((diagonal, values))
                terms = coefficients[:, None] * amp
                res = scale_amplitude(
                    terms[: len(centers)].index_add(0, bra, terms[len(centers) :]),
                    col_ref[None, :] - scale_chunk,
                )
            else:
                # Fold each edge's magnitude into its target scale before evaluating the amplitude.
                # This also preserves a finite diagonal contribution when another row is much larger.
                shifts = torch.cat((scale_chunk, scale_chunk[bra]))
                coefficients = torch.cat((diagonal, values))
                destination = torch.cat((torch.arange(len(centers), device=x.device), bra))
                active = coefficients != 0
                phase, logabs = _coefficient_polar(coefficients[active])
                if log_multiplier is not None:
                    logabs = (
                        logabs
                        + torch.cat((diagonal.real.new_zeros(len(centers)), log_multiplier))[active]
                    )
                amp = _eval_family_scaled_grad(
                    family,
                    combined[active],
                    shifts[active] - logabs[:, None],
                    chunk_size,
                )
                terms = phase[:, None] * amp
                res = terms.new_zeros((len(centers), n_states)).index_add(
                    0, destination[active], terms
                )
        outputs.append(res)
        if block is not None:
            del block, diagonal, offsets, values, nbr_states, log_multiplier, packed

    out_dtype = outputs[0].dtype
    for part in outputs[1:]:
        out_dtype = torch.promote_types(out_dtype, part.dtype)
    result = torch.cat([part.to(out_dtype) for part in outputs], dim=0)
    if peak_outputs:
        peak = torch.cat(peak_outputs, dim=0)
        if center_inverse is not None:
            result, peak = result[center_inverse], peak[center_inverse]
        if return_polar:
            return result, peak
        result = scale_amplitude(result, peak - orig_target_scale)
    return result if is_multi else result[:, 0]


def nes_operator_rows(
    H,
    family,
    rows,
    phi,
    col_scales,
    chunk_size,
    *,
    neighbor_workspace=None,
    adaptive_draws=False,
    **action_options,
):
    """Evaluate amplitudes and a single sampled action in the same frozen row gauge."""
    phi, row_offsets = recover_amplitude_rows(family, rows, phi, col_scales, chunk_size)
    k = phi.shape[-1]
    tuples = rows.reshape(len(rows) // k, k, rows.shape[-1])
    pivots = recover_nes_pivots(family, tuples, phi.reshape(-1, k, k), col_scales, chunk_size)
    if row_offsets is None and pivots is None:
        inverse = None
        if adaptive_draws:
            draws = index(action_options["n_draws"])
            count, rest = divmod(len(rows), 4)
            step = draws // 8
            if count and step > 0:
                # Allocate before drawing weak edges. Keep the original total
                # and a common occupation prior and ket cache across strata.
                order = phi.abs().norm(dim=1).argsort(descending=True, stable=True)
                inverse = order.argsort()
                rows = rows.index_select(0, order)
                action_options["draw_schedule"] = (
                    (count, draws - 4 * step),
                    (count, draws - 2 * step),
                    (rest, draws),
                    (count, draws + step),
                    (count, draws + 5 * step),
                )
        with _inference_workspace(neighbor_workspace):
            action = cast(
                torch.Tensor,
                _apply_operator(
                    H,
                    family,
                    rows,
                    log_scale=col_scales[None, :],
                    chunk_size=chunk_size,
                    **action_options,
                ),
            )
        if inverse is not None:
            action = action.index_select(0, inverse)
        return phi, action, None, None

    with _inference_workspace(neighbor_workspace):
        units, peak = _apply_operator(
            H, family, rows, chunk_size=chunk_size, return_polar=True, **action_options
        )
    if row_offsets is None:
        row_offsets = phi.real.new_zeros(len(rows))
    column_offsets = phi.real.new_zeros((len(tuples), k))
    if pivots is not None:
        indices, balanced, pivot_rows, pivot_columns = pivots
        phi.reshape(-1, k, k)[indices] = balanced
        row_offsets.reshape(-1, k)[indices] = pivot_rows
        column_offsets[indices] = pivot_columns
    gauges = col_scales + row_offsets[:, None]
    if pivots is not None:
        gauges = gauges + column_offsets[:, None, :].expand(-1, k, -1).reshape_as(phi)
    action_log = units.abs().log() + peak - gauges
    # When a row shift would erase a finite amplitude, move the excess into its action column.
    recovered = row_offsets.ne(0)
    if pivots is not None:
        recovered = recovered | column_offsets.ne(0).any(dim=1).repeat_interleave(k)
    phi_sizes = phi.abs()
    floor = phi_sizes.masked_fill(phi_sizes.eq(0), torch.inf).amin(dim=-1).log()
    shift = torch.minimum(
        (action_log.amax(dim=-1) - 700.0).clamp_min(0), (floor + 740.0).clamp_min(0)
    )
    shift = torch.where(recovered, shift, 0)
    recover_tuple = recovered.reshape(-1, k).any(dim=1)
    excess = (action_log - shift[:, None]).reshape(-1, k, k).amax(dim=1) - 700.0
    pre_columns = torch.where(recover_tuple[:, None], excess.clamp_min(0), 0)
    flat_columns = pre_columns[:, None, :].expand(-1, k, k).reshape_as(phi)
    balanced_phi = scale_amplitude(phi, -shift[:, None] - flat_columns)
    row_offsets = row_offsets + shift
    action = scale_amplitude(units, peak - (gauges + shift[:, None] + flat_columns))
    underflow = (phi.ne(0) & balanced_phi.eq(0)).any()
    if bool(underflow | ~balanced_phi.isfinite().all() | ~action.isfinite().all()):
        raise NumericalValueError("NES amplitude and action cannot share an FP64 row gauge")
    phi_bal, row_rebalance, col_offsets = equilibrate_nes_tuples(
        balanced_phi.reshape(-1, k, k), recover_tuple, action.reshape(-1, k, k)
    )
    row_offsets = row_offsets.reshape(-1, k) + row_rebalance
    col_offsets = col_offsets + pre_columns + column_offsets
    gauges = col_scales + row_offsets[:, :, None] + col_offsets[:, None, :]
    phi_bal = fill_nes_amplitudes(family, rows, phi_bal, gauges, recover_tuple, chunk_size)
    action = scale_amplitude(units, peak - gauges.reshape_as(action))
    action_loss = (recover_tuple.repeat_interleave(k)[:, None] & units.ne(0) & action.eq(0)).any()
    if bool(action_loss | ~action.isfinite().all()):
        raise NumericalValueError("NES tuple action cannot share an FP64 gauge")
    return phi_bal.reshape_as(phi), action, row_offsets.flatten(), col_offsets


def weight_nes_matrix(matrix, weights, col_offsets):
    if col_offsets is None:
        return matrix * weights[:, None, None]
    # Phi and B were both scaled on the right, so the solve changed by similarity.
    shift = col_offsets[:, None, :] - col_offsets[:, :, None] + weights.log()[:, None, None]
    restored = scale_amplitude(matrix, shift)
    if not bool(restored.isfinite().all()):
        raise NumericalValueError(
            "weighted NES matrix cannot be represented in the common column gauge"
        )
    return restored


def apply_operator_pair(
    H,
    family,
    x: torch.Tensor,
    *,
    log_scale: float | torch.Tensor = 0.0,
    chunk_size: int = 4096,
    execution: str = "auto",
    threshold: float = 0.0,
    n_draws: int = 100,
    generator: torch.Generator | None = None,
    method: Literal["semistochastic", "systematic", "direct"] = "semistochastic",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw two independent stochastic action estimates for unbiased cross-variance."""
    if threshold == 0.0:
        exact = apply_operator(
            H, family, x, log_scale=log_scale, chunk_size=chunk_size, execution=execution
        )
        return exact, exact
    b1 = apply_operator(
        H,
        family,
        x,
        log_scale=log_scale,
        chunk_size=chunk_size,
        execution=execution,
        method=method,
        threshold=threshold,
        n_draws=n_draws,
        generator=generator,
    )
    b2 = apply_operator(
        H,
        family,
        x,
        log_scale=log_scale,
        chunk_size=chunk_size,
        execution=execution,
        method=method,
        threshold=threshold,
        n_draws=n_draws,
        generator=generator,
    )
    return b1, b2
