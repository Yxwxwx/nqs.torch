"""Node-safe multi-column Hamiltonian action on determinant rows."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from operator import index
from typing import Literal, cast

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch._dispatch import (
    packed_direct_value_budget,
    use_nvidia_triton,
    validate_execution,
)
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch._wavefunction import (
    equilibrate_nes_tuples,
    fill_nes_amplitudes,
    log_scale_axes,
    recover_amplitude_rows,
    recover_nes_pivots,
    scale_amplitude,
)
from nqs_torch.hamiltonian import Connections, PackedRows
from nqs_torch.hamiltonian._local_rows import (
    configurations_for_rows,
    direct_plan,
    exact_rows,
    semistochastic_rows,
)
from nqs_torch.hamiltonian._packed import unpack
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.linalg import repeated_rows
from nqs_torch.memory import _inference_budget, _inference_workspace

from ._packed_sampling import (
    _draw_blocks,
    _join_sampled_rows,
    _occupation_prior,
    _sample_packed_block,
)
from ._polar import (
    _coefficient_polar,
    _eval_family_polar_no_grad,
    _eval_family_scaled_grad,
    _frozen_polar_action,
)
from ._sampling import check_generator, direct_events, event_terms, row_events
from ._values import (
    _on_row_device,
    _unique_state_rows,
)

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
    H: _ActionOperator,
    family: Callable[[torch.Tensor], torch.Tensor],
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
    event_counts=None,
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
            proposal, packed_proposal = direct_plan(
                H, threshold=threshold, device=x.device, execution=execution
            )
            logical = packed_proposal if packed_sampling else None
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

        if event_counts is not None:
            # Count nonzero emitted terms, excluding packed padding. A compressed
            # weak edge represents a single contribution with its multiplicity.
            nonzero = values.count_nonzero()
            strong_count = (values.abs() >= threshold).sum() if use_semi else nonzero
            event_counts.add_(torch.stack((strong_count, nonzero - strong_count)))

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
    H: _ActionOperator,
    family: Callable[[torch.Tensor], torch.Tensor],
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

    def draw():
        return apply_operator(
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

    return draw(), draw()
