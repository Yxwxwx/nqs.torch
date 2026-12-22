"""Node-safe multi-column Hamiltonian action B_{ia} = exp(-s_{ia}) sum_y H_{x_i y} psi_a(y)."""

from __future__ import annotations

from math import isfinite
from operator import index
from typing import Literal, cast

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch._dispatch import packed_direct_value_budget, use_nvidia_triton, validate_execution
from nqs_torch._precision.failure import NumericalValueError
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
from nqs_torch.hamiltonian._packed import PackedConnections, unpack
from nqs_torch.hamiltonian._proposal import log_magnitude
from nqs_torch.linalg import repeated_rows
from nqs_torch.memory import _inference_budget, _inference_workspace

from ._api import (
    _distinct_packed_codes,
    _draw_blocks,
    _join_sampled_rows,
    _occupation_prior,
    _sample_packed_block,
    _unique_state_rows,
)
from ._sampling import check_generator, direct_events, event_terms, row_events

ActionMethod = Literal["exact", "semistochastic", "direct"]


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
    family, states: torch.Tensor, chunk_size: int, *, packed: tuple[int, int] | None = None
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
    batches = states.split(chunk_size, dim=0 if packed is None else -1)
    checks = torch.empty(len(batches), dtype=torch.int8, device=states.device)
    forward_error = None
    for i, batch in enumerate(batches):
        try:
            if packed is not None:
                batch = unpack(batch, *packed)
            logs = family(batch) if is_multi else wavefunction_values(family, batch).unsqueeze(1)
        except (MemoryError, torch.OutOfMemoryError):
            raise
        except Exception as error:
            forward_error = error
            break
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
        torch.amax(torch.where(has_nan, 2, bad.to(torch.int8)), dim=(0, 1), out=checks[i])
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


def _unpack_rows(result, n_sites: int):
    """Normalize Connections or PackedRows into (diagonal, offsets, target_states [E, L], values [E])."""
    if isinstance(result, PackedRows):
        _, conn, bits = result
        diagonal = conn.diagonal
        offsets = conn.row_offsets
        codes = conn.states
        values = conn.values
        if offsets is None:
            # PaddedConnections: fixed-width rows with invalid lanes holding weight 0.
            b = len(diagonal)
            vals_2d = values.reshape(b, -1) if b > 0 else values.reshape(0, 0)
            mask_2d = vals_2d != 0
            counts = mask_2d.sum(dim=1)
            offsets = torch.zeros(b + 1, dtype=torch.int64, device=diagonal.device)
            if b > 0:
                offsets[1:] = counts.cumsum(0)
            flat_mask = mask_2d.reshape(-1)
            if not bool(flat_mask.any()):
                return (
                    diagonal,
                    offsets,
                    torch.empty((0, n_sites), dtype=torch.int64, device=diagonal.device),
                    values.new_empty(0),
                )
            flat_values = vals_2d.reshape(-1)[flat_mask]
            total_slots = flat_mask.numel()
            if (
                codes.ndim >= 2
                and codes.shape[0] * total_slots == codes.numel()
                and codes.shape[0] != b
            ):
                # Multi-word packed codes [W, B*S] or [W, B, S]
                flat_codes = codes.reshape(codes.shape[0], total_slots)[:, flat_mask]
                flat_states = unpack(flat_codes, n_sites, bits)
            else:
                flat_states = unpack(codes.reshape(total_slots)[flat_mask], n_sites, bits)
            return diagonal, offsets, flat_states, flat_values
        states = (
            unpack(codes, n_sites, bits)
            if len(values)
            else torch.empty((0, n_sites), dtype=torch.int64, device=diagonal.device)
        )
        return diagonal, offsets, states, values
    return result.diagonal, result.row_offsets, result.states, result.values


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
    return diag_term.index_add(0, bra, edge_term), safe_peak


def _packed_polar(family, codes, chunk_size, packed):
    """Apply an optional common row order, then restore every original signed ket."""
    budget = _inference_budget.get()
    # Allow space for keys, sort/unique scratch and both copies of the polar rows.
    scratch = codes.numel() * (160 + 32 * getattr(family, "n_states", 1))
    if (
        packed[1] == 2
        and codes.ndim == 1
        and codes.numel() > chunk_size >= 1024
        and budget is not None
        and scratch <= budget // 4
        and (plan := getattr(family, "_packed_row_order", None)) is not None
    ):
        ordered, restore, phase = plan(codes)
        with _inference_workspace(budget - scratch):
            amp, scale = _eval_family_polar_no_grad(family, ordered, chunk_size, packed=packed)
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
):
    if packed is None:
        states = torch.cat((centers, neighbors)) if len(values) else centers
        unique, inverse = _unique_state_rows(states, dims, execution)
        amp, scale = _eval_family_polar_no_grad(family, unique, chunk_size)
    else:
        codes, bits = packed
        unique, inverse = _distinct_packed_codes(codes, neighbors, True)
        amp, scale = _packed_polar(family, unique, chunk_size, (centers.shape[1], bits))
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


def _sample_semistochastic_edges(diagonal, offsets, states, values, threshold, draws, generator):
    """Adapt shared replacement events to the action's row-contiguous layout."""
    _, strong, weak = row_events(
        Connections(diagonal, offsets, states, values), threshold, draws, generator
    )
    return _event_rows(diagonal, strong, weak, draws)


def _event_rows(diagonal, strong, weak, draws):
    rows, states, values, multiplier = event_terms(strong, weak, draws)
    # Even deterministic events may be grouped by operator path, not by bra.
    rows, order = rows.sort(stable=True)
    boundaries = torch.arange(len(diagonal) + 1, device=rows.device)
    offsets = torch.searchsorted(rows, boundaries)
    return offsets, states[order], values[order], None if multiplier is None else multiplier[order]


def _packed_action_blocks(
    provider, x, row_chunk, threshold, draws, generator, n_states, budget, *, direct=False
):
    # A pending block retains packed codes, coefficients, weights and offsets.
    # Only the current window needs inverse maps and polar intermediates.
    event_bytes = 128 + 64 * n_states
    pending_bytes = 80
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
    retained_limit = (budget - pending_bytes * row_chunk * slots) // event_bytes
    site_amplitudes = (
        _occupation_prior(provider, x, budget) if not direct and n_states > 1 else None
    )
    blocks = []
    count = start = stop = 0
    for batch, levels in _draw_blocks(x, draw_rows, row_chunk, draws, generator):
        block = _sample_packed_block(
            provider,
            batch,
            threshold,
            draws,
            generator,
            direct=direct,
            max_events=budget // (event_bytes + pending_bytes),
            candidate_budget=budget // 4,
            site_amplitudes=site_amplitudes,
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
        if stop == len(x) or count >= retained_limit:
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
):
    validate_execution(execution)
    if method not in ("exact", "semistochastic", "direct"):
        raise ValueError("apply_operator method must be 'exact', 'semistochastic' or 'direct'")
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
    if logical is not None:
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
        )
    else:
        blocks = ((start, min(b, start + row_chunk), None) for start in range(0, b, row_chunk))
    for start, stop, block in blocks:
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
            connections = raw_rows.connections if isinstance(raw_rows, PackedRows) else None
            if (
                isinstance(raw_rows, PackedRows)
                and isinstance(connections, PackedConnections)
                and not grad_enabled
                and use_nvidia_triton(x.device, execution)
            ):
                diagonal, offsets, nbr_states, values = connections
                packed = (raw_rows.centers, raw_rows.bits)
            else:
                diagonal, offsets, nbr_states, values = _unpack_rows(raw_rows, n_sites)
            if use_semi:
                states = nbr_states.movedim(-1, 0) if packed is not None else nbr_states
                offsets, states, values, log_multiplier = _sample_semistochastic_edges(
                    diagonal, offsets, states, values, threshold, n_draws, generator
                )
                nbr_states = states.movedim(0, -1) if packed is not None else states

        if not grad_enabled:
            with _inference_workspace(
                budget // 2 if block is not None and budget is not None else budget
            ):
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
    H, family, rows, phi, col_scales, chunk_size, *, neighbor_workspace=None, **action_options
):
    """Evaluate amplitudes and a single sampled action in the same frozen row gauge."""
    phi, row_offsets = recover_amplitude_rows(family, rows, phi, col_scales, chunk_size)
    k = phi.shape[-1]
    tuples = rows.reshape(len(rows) // k, k, rows.shape[-1])
    pivots = recover_nes_pivots(family, tuples, phi.reshape(-1, k, k), col_scales, chunk_size)
    if row_offsets is None and pivots is None:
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
    generator2: torch.Generator | None = None,
    method: Literal["semistochastic", "direct"] = "semistochastic",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw two conditionally independent stochastic action estimates for unbiased cross-variance.

    In frozen (no-grad) semistochastic mode, fuses connection generation and deduplicated
    wavefunction evaluation across both replicas while drawing weak edges from strictly
    independent RNG draws (``generator`` and ``generator2``, or sequential draws from
    ``generator`` when ``generator2`` is None).
    """
    if threshold == 0.0:
        exact = apply_operator(
            H, family, x, log_scale=log_scale, chunk_size=chunk_size, execution=execution
        )
        return exact, exact
    gen1 = generator
    gen2 = generator if generator2 is None else generator2

    if torch.is_grad_enabled() or method != "semistochastic" or generator2 is None:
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
            generator=gen1,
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
            generator=gen2,
        )
        return b1, b2

    validate_execution(execution)
    chunk_size = index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    threshold = float(threshold)
    n_draws = index(n_draws)
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if n_draws < 0:
        raise ValueError("n_draws must be nonnegative")
    x, dims = configurations_for_rows(H, x, execution)
    check_generator(gen1, x.device)
    check_generator(gen2, x.device)

    is_multi = hasattr(family, "n_states")
    n_states = int(getattr(family, "n_states", 1))
    b = len(x)
    target_scale = log_scale_axes(log_scale, b, n_states, x.device).expand(b, n_states)
    if b == 0:
        empty = torch.empty((0, n_states), dtype=torch.complex128, device=x.device)
        res = empty if is_multi else empty[:, 0]
        return res, res.clone()

    packed_sampling = 0 < n_draws <= 4096 and use_nvidia_triton(x.device, execution)
    row_eval, capacity, logical = semistochastic_rows(H, x, execution, packed_sampling)
    if logical is not None and not logical.slots:
        logical = None
    limit = (
        (1 << 24) // max(logical.slots, n_draws)
        if logical is not None
        else (1 << 20) // max(1, capacity or 64, n_draws)
    )
    row_chunk = min(chunk_size, max(1, limit))
    n_sites = x.shape[1]
    budget = _inference_budget.get()

    out1_list: list[torch.Tensor] = []
    out2_list: list[torch.Tensor] = []

    if logical is not None:
        # Fused packed GPU path: draw independent weak-edge blocks per window, then run ONE
        # deduplicated _packed_polar forward pass across (centers, nbrs_1, nbrs_2).
        half_budget = None if budget is None else budget // 2
        event_bytes = 128 + 64 * n_states
        pending_bytes = 80
        eff_budget = 192 << 20 if half_budget is None else half_budget
        slots = logical.slots + n_draws
        row_bytes = 2 * (event_bytes + pending_bytes) * slots
        win_chunk = min(row_chunk, max(1, eff_budget // max(1, row_bytes)))
        site_amplitudes = _occupation_prior(logical, x, eff_budget) if n_states > 1 else None
        for start in range(0, b, win_chunk):
            stop = min(b, start + win_chunk)
            centers = x[start:stop]
            scale_chunk = target_scale[start:stop]
            blk1 = _sample_packed_block(
                logical,
                centers,
                threshold,
                n_draws,
                gen1,
                direct=False,
                max_events=eff_budget // max(1, event_bytes + pending_bytes),
                candidate_budget=eff_budget // 4,
                site_amplitudes=site_amplitudes,
                levels=None,
            )
            blk2 = _sample_packed_block(
                logical,
                centers,
                threshold,
                n_draws,
                gen2,
                direct=False,
                max_events=eff_budget // max(1, event_bytes + pending_bytes),
                candidate_budget=eff_budget // 4,
                site_amplitudes=site_amplitudes,
                levels=None,
            )
            codes, diag1, off1, nbr1, val1, mult1, _ = blk1
            _, diag2, off2, nbr2, val2, mult2, _ = blk2
            combined_nbr = torch.cat((nbr1, nbr2), dim=-1)
            unique, inverse = _distinct_packed_codes(codes, combined_nbr, True)
            with _inference_workspace(half_budget):
                amp, scale = _packed_polar(family, unique, chunk_size, (n_sites, logical.bits))
            bra, ket1, ket2 = inverse.split((len(centers), len(val1), len(val2)))
            r1, p1 = _reduce_polar_rows(
                diag1, off1, val1, amp[bra], scale[bra], amp[ket1], scale[ket1], mult1
            )
            r2, p2 = _reduce_polar_rows(
                diag2, off2, val2, amp[bra], scale[bra], amp[ket2], scale[ket2], mult2
            )
            out1_list.append(scale_amplitude(r1, p1 - scale_chunk))
            out2_list.append(scale_amplitude(r2, p2 - scale_chunk))
            del blk1, blk2, combined_nbr, unique, inverse, amp, scale
    else:
        # Fused unpacked path: compute H connections ONCE per chunk, sample weak edges twice
        # independently, then run ONE deduplicated network forward pass for both replicas.
        assert row_eval is not None
        for start in range(0, b, row_chunk):
            stop = min(b, start + row_chunk)
            centers = x[start:stop]
            scale_chunk = target_scale[start:stop]
            raw_rows = row_eval(centers)
            connections = raw_rows.connections if isinstance(raw_rows, PackedRows) else None
            if (
                isinstance(raw_rows, PackedRows)
                and isinstance(connections, PackedConnections)
                and use_nvidia_triton(x.device, execution)
            ):
                diagonal, offsets, nbr_raw, values = connections
                packed_meta: tuple[torch.Tensor, int] | None = (raw_rows.centers, raw_rows.bits)
                states_base = nbr_raw.movedim(-1, 0)
            else:
                diagonal, offsets, states_base, values = _unpack_rows(raw_rows, n_sites)
                packed_meta = None

            off1, st1, val1, mult1 = _sample_semistochastic_edges(
                diagonal, offsets, states_base, values, threshold, n_draws, gen1
            )
            off2, st2, val2, mult2 = _sample_semistochastic_edges(
                diagonal, offsets, states_base, values, threshold, n_draws, gen2
            )
            if packed_meta is not None:
                codes, bits = packed_meta
                nbr1 = st1.movedim(0, -1)
                nbr2 = st2.movedim(0, -1)
                unique, inverse = _distinct_packed_codes(
                    codes, torch.cat((nbr1, nbr2), dim=-1), True
                )
                amp, scale = _packed_polar(family, unique, chunk_size, (n_sites, bits))
            else:
                all_states = torch.cat((centers, st1, st2), dim=0)
                unique, inverse = _unique_state_rows(all_states, dims, execution)
                amp, scale = _eval_family_polar_no_grad(family, unique, chunk_size)
            bra, ket1, ket2 = inverse.split((len(centers), len(val1), len(val2)))
            r1, p1 = _reduce_polar_rows(
                diagonal, off1, val1, amp[bra], scale[bra], amp[ket1], scale[ket1], mult1
            )
            r2, p2 = _reduce_polar_rows(
                diagonal, off2, val2, amp[bra], scale[bra], amp[ket2], scale[ket2], mult2
            )
            out1_list.append(scale_amplitude(r1, p1 - scale_chunk))
            out2_list.append(scale_amplitude(r2, p2 - scale_chunk))

    def _cat_out(parts: list[torch.Tensor]) -> torch.Tensor:
        dt = parts[0].dtype
        for part in parts[1:]:
            dt = torch.promote_types(dt, part.dtype)
        joined = torch.cat([part.to(dt) for part in parts], dim=0)
        return joined if is_multi else joined[:, 0]

    return _cat_out(out1_list), _cat_out(out2_list)


class AnchorActionCache:
    """Bounded deterministic cache for exact ``(H Z^0)(x)`` with rank-distance pruning.

    Because the 2-body electronic Hamiltonian connects configurations differing by at most 2
    electron excitations (|d(x) - d(y)| <= 2), any center x with excitation rank outside
    ``[min_anchor_rank - 2, max_anchor_rank + 2]`` relative to ``pivot_row`` has exact zero
    ``(H Z^0)(x)`` and skips Hamiltonian connection generation completely.
    """

    def __init__(
        self,
        *,
        hamiltonian_digest: str,
        anchor_digest: str,
        n_roots: int,
        dtype: torch.dtype,
        device: str | torch.device = "cpu",
        max_entries: int = 131072,
        pivot_row: tuple[int, ...] | None = None,
        min_anchor_rank: int | None = None,
        max_anchor_rank: int | None = None,
    ) -> None:
        self.hamiltonian_digest = str(hamiltonian_digest)
        self.anchor_digest = str(anchor_digest)
        self.n_roots = index(n_roots)
        self.dtype = dtype
        self.device = torch.device(device)
        self.max_entries = max(1, index(max_entries))
        self.pivot_row = None if pivot_row is None else tuple(int(v) for v in pivot_row)
        self.min_anchor_rank = None if min_anchor_rank is None else index(min_anchor_rank)
        self.max_anchor_rank = None if max_anchor_rank is None else index(max_anchor_rank)
        self._pivot_t = (
            None
            if self.pivot_row is None
            else torch.tensor(self.pivot_row, dtype=torch.int64, device=self.device)
        )
        # Compact sorted key/value store on device (rebuilt only on misses).
        self._keys = torch.empty(0, dtype=torch.int64, device=self.device)
        self._vals = torch.empty((0, self.n_roots), dtype=self.dtype, device=self.device)
        self.stats = {
            "queries": 0,
            "unique_queries": 0,
            "pruned_zero": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "evictions": 0,
        }

    @classmethod
    def from_anchor(
        cls,
        reference,
        anchor,
        *,
        pivot_row: tuple[int, ...] | None = None,
        max_entries: int = 131072,
        device: str | torch.device | None = None,
    ) -> AnchorActionCache:
        dev = reference.device if device is None else torch.device(device)
        min_r = max_r = None
        if pivot_row is not None and anchor.n_support_rows > 0:
            piv = torch.tensor(pivot_row, dtype=torch.int64, device=anchor.keys.device)
            a_rows = reference.space.index.unrank(anchor.keys)
            da = ((a_rows & 1) != (piv[None, :] & 1)).sum(dim=1) // 2
            db = (((a_rows >> 1) & 1) != ((piv[None, :] >> 1) & 1)).sum(dim=1) // 2
            d_anc = da + db
            min_r = int(d_anc.min().item())
            max_r = int(d_anc.max().item())
        return cls(
            hamiltonian_digest=reference.hamiltonian_digest,
            anchor_digest=anchor.digest,
            n_roots=anchor.n_roots,
            dtype=anchor.dtype,
            device=dev,
            max_entries=max_entries,
            pivot_row=pivot_row,
            min_anchor_rank=min_r,
            max_anchor_rank=max_r,
        )

    @property
    def size(self) -> int:
        return int(self._keys.numel())

    def evaluate(
        self,
        H,
        anchor_keys: torch.Tensor,
        anchor_values: torch.Tensor,
        x: torch.Tensor,
        *,
        hamiltonian_digest: str | None = None,
        anchor_digest: str | None = None,
        chunk_size: int = 256,
        execution: str = "auto",
    ) -> tuple[torch.Tensor, dict[str, int]]:
        if hamiltonian_digest is not None and hamiltonian_digest != self.hamiltonian_digest:
            raise ValueError("AnchorActionCache hamiltonian_digest mismatch")
        if anchor_digest is not None and anchor_digest != self.anchor_digest:
            raise ValueError("AnchorActionCache anchor_digest mismatch")
        b = len(x)
        if b == 0:
            return (
                torch.zeros((0, self.n_roots), dtype=self.dtype, device=x.device),
                {"n_centers": 0, "n_candidate_edges": 0, "n_anchor_hits": 0},
            )

        self.stats["queries"] += b
        dev = x.device
        if self.device != dev:
            self._keys = self._keys.to(dev)
            self._vals = self._vals.to(dev)
            if self._pivot_t is not None:
                self._pivot_t = self._pivot_t.to(dev)
            self.device = dev

        q_keys = H.space.index.rank(x)
        uniq_keys, inv = torch.unique(q_keys, sorted=True, return_inverse=True)
        n_u = len(uniq_keys)
        self.stats["unique_queries"] += n_u
        first_pos = torch.empty(n_u, dtype=torch.int64, device=dev)
        first_pos.scatter_(0, inv, torch.arange(b, dtype=torch.int64, device=dev))
        uniq_x = x[first_pos]

        out_u = torch.zeros((n_u, self.n_roots), dtype=self.dtype, device=dev)

        # 1. Exact rank-distance pruning: |d(x) - d(y)| > 2 => H_{xy} = 0 identically.
        if (
            self._pivot_t is not None
            and self.min_anchor_rank is not None
            and self.max_anchor_rank is not None
        ):
            da = ((uniq_x & 1) != (self._pivot_t[None, :] & 1)).sum(dim=1) // 2
            db = (((uniq_x >> 1) & 1) != ((self._pivot_t[None, :] >> 1) & 1)).sum(dim=1) // 2
            d_u = da + db
            in_range = (d_u >= self.min_anchor_rank - 2) & (d_u <= self.max_anchor_rank + 2)
            self.stats["pruned_zero"] += int((~in_range).sum().item())
        else:
            in_range = torch.ones(n_u, dtype=torch.bool, device=dev)

        cand_idx = in_range.nonzero(as_tuple=False).reshape(-1)
        if len(cand_idx) == 0:
            return out_u[inv], {"n_centers": b, "n_candidate_edges": 0, "n_anchor_hits": 0}

        cand_keys = uniq_keys[cand_idx]
        # 2. Lookup cached entries.
        if self._keys.numel() > 0:
            pos = torch.searchsorted(self._keys, cand_keys)
            clamped = pos.clamp(max=self._keys.numel() - 1)
            hit = (pos < self._keys.numel()) & (self._keys[clamped] == cand_keys)
            if bool(hit.any().item()):
                self.stats["cache_hits"] += int(hit.sum().item())
                out_u[cand_idx[hit]] = self._vals[clamped[hit]]
            miss_local = (~hit).nonzero(as_tuple=False).reshape(-1)
        else:
            miss_local = torch.arange(len(cand_idx), dtype=torch.int64, device=dev)

        if len(miss_local) == 0:
            return out_u[inv], {"n_centers": b, "n_candidate_edges": 0, "n_anchor_hits": 0}

        miss_u_idx = cand_idx[miss_local]
        miss_x = uniq_x[miss_u_idx]
        miss_keys = uniq_keys[miss_u_idx]
        self.stats["cache_misses"] += len(miss_u_idx)

        computed, raw_stats = anchor_action_on_rows(
            H,
            anchor_keys,
            anchor_values,
            miss_x,
            chunk_size=chunk_size,
            execution=execution,
        )
        computed = computed.to(dtype=self.dtype)
        out_u[miss_u_idx] = computed

        # 3. Insert into bounded deterministic cache.
        if self._keys.numel() == 0:
            new_keys = miss_keys
            new_vals = computed
        else:
            new_keys = torch.cat((self._keys, miss_keys), dim=0)
            new_vals = torch.cat((self._vals, computed), dim=0)
            order = torch.argsort(new_keys)
            new_keys = new_keys[order]
            new_vals = new_vals[order]
        if len(new_keys) > self.max_entries:
            # Deterministic eviction: keep lowest keys (which includes core & low-excitation rows).
            self.stats["evictions"] += int(len(new_keys) - self.max_entries)
            new_keys = new_keys[: self.max_entries]
            new_vals = new_vals[: self.max_entries]
        self._keys = new_keys.detach()
        self._vals = new_vals.detach()

        return out_u[inv], {
            "n_centers": b,
            "n_candidate_edges": int(raw_stats["n_candidate_edges"]),
            "n_anchor_hits": int(raw_stats["n_anchor_hits"]),
        }


def anchor_action_on_rows(
    H,
    anchor_keys: torch.Tensor,
    anchor_values: torch.Tensor,
    x: torch.Tensor,
    *,
    chunk_size: int = 256,
    execution: str = "auto",
) -> tuple[torch.Tensor, dict[str, int]]:
    """Exact row-wise contraction sum_y H_{x y} Z^0(y) against a sparse sorted anchor table.

    Reuses the Hamiltonian's exact Slater-Condon row generator in chunks without ever
    building a full-sector H Z^0 vector or enumerating the Hilbert space.
    Returns ``(hz0 [B, m], stats)``.
    """
    validate_execution(execution)
    chunk_size = index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    x, _ = configurations_for_rows(H, x, execution)
    device = x.device
    keys_sorted = anchor_keys.to(device=device, dtype=torch.int64)
    vals = anchor_values.to(device=device)
    if vals.ndim != 2 or keys_sorted.ndim != 1 or len(keys_sorted) != len(vals):
        raise ValueError("anchor_keys [Ns] and anchor_values [Ns, m] shape mismatch")
    b = len(x)
    m = int(vals.shape[1])
    n_keys = int(keys_sorted.numel())
    out_dtype = torch.promote_types(
        getattr(H, "dtype", torch.float64),
        vals.dtype,
    )
    if out_dtype == torch.float32:
        out_dtype = torch.float64
    elif out_dtype == torch.complex64:
        out_dtype = torch.complex128
    if b == 0 or n_keys == 0:
        return (
            torch.zeros((b, m), dtype=out_dtype, device=device),
            {"n_centers": b, "n_candidate_edges": 0, "n_anchor_hits": 0},
        )

    vals_c = vals.to(out_dtype)
    nvidia = is_nvidia(device)
    row_plan = exact_rows(H, x, chunk_size, execution, nvidia)
    row_eval = row_plan.evaluate
    row_chunk = min(chunk_size, max(1, row_plan.row_chunk))
    n_sites = int(x.shape[1])

    def _lookup(q_keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.searchsorted(keys_sorted, q_keys)
        clamped = pos.clamp(max=n_keys - 1)
        found = (pos < n_keys) & (keys_sorted[clamped] == q_keys)
        return found, clamped

    out = torch.zeros((b, m), dtype=out_dtype, device=device)
    total_edges = 0
    total_hits = 0
    with torch.no_grad():
        for start in range(0, b, row_chunk):
            stop = min(b, start + row_chunk)
            centers = x[start:stop]
            raw_rows = row_eval(centers)
            diagonal, offsets, nbr_states, edge_vals = _unpack_rows(raw_rows, n_sites)
            diag_c = diagonal.to(out_dtype)
            # Diagonal contribution: H_{xx} Z^0(x)
            c_keys = H.space.index.rank(centers)
            c_found, c_pos = _lookup(c_keys)
            total_edges += len(centers) + len(edge_vals)
            if bool(c_found.any().item()):
                total_hits += int(c_found.sum().item())
                out[start:stop][c_found] += diag_c[c_found, None] * vals_c[c_pos[c_found]]
            # Off-diagonal contribution: sum_{y != x} H_{xy} Z^0(y)
            if len(edge_vals) > 0:
                k_keys = H.space.index.rank(nbr_states)
                k_found, k_pos = _lookup(k_keys)
                if bool(k_found.any().item()):
                    total_hits += int(k_found.sum().item())
                    bra = torch.repeat_interleave(
                        torch.arange(len(centers), device=device, dtype=torch.int64),
                        offsets.diff(),
                        output_size=len(edge_vals),
                    )
                    hit_bra = bra[k_found]
                    hit_terms = edge_vals[k_found].to(out_dtype)[:, None] * vals_c[k_pos[k_found]]
                    out[start:stop].index_add_(0, hit_bra, hit_terms)
    return out, {
        "n_centers": b,
        "n_candidate_edges": int(total_edges),
        "n_anchor_hits": int(total_hits),
    }
