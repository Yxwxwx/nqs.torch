"""Node-safe multi-column Hamiltonian action B_{ia} = exp(-s_{ia}) sum_y H_{x_i y} psi_a(y)."""

from __future__ import annotations

from operator import index
from typing import Literal

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch._dispatch import validate_execution
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch._wavefunction import check_wavefunction_values, scale_amplitude, wavefunction_values
from nqs_torch.hamiltonian import PackedRows
from nqs_torch.hamiltonian._local_rows import (
    configurations_for_rows,
    exact_rows,
    semistochastic_rows,
)
from nqs_torch.hamiltonian._packed import unpack

from ._api import _unique_state_rows


def _eval_family_polar_no_grad(
    family, states: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate all K columns on ``states`` as (unit_amp [N, K], log_scale [N, K]) without overflow.

    Never divides by a center amplitude; exact zeros have unit_amp=0 and log_scale=0.
    """
    n_states = int(getattr(family, "n_states", 1))
    is_multi = hasattr(family, "n_states")
    n = len(states)
    if n == 0:
        return (
            torch.empty((0, n_states), dtype=torch.complex128, device=states.device),
            torch.empty((0, n_states), dtype=torch.float64, device=states.device),
        )
    amp_chunks: list[torch.Tensor] = []
    scale_chunks: list[torch.Tensor] = []
    amp_fn = getattr(family, "amplitude", None)
    for batch in states.split(chunk_size):
        if is_multi:
            logs = family(batch)
        else:
            logs = wavefunction_values(family, batch).unsqueeze(1)
        log_real = logs.real.to(torch.float64)
        is_node = log_real.isneginf()
        has_nan = log_real.isnan() | (
            logs.imag.isnan() if logs.is_complex() else torch.zeros_like(is_node)
        )
        if bool(has_nan.any()):
            raise NumericalValueError("wavefunction returned NaN log amplitudes in apply_operator")
        bad = log_real.isposinf()
        if logs.is_complex():
            bad = bad | (~logs.imag.isfinite() & ~is_node)
        if bool(bad.any()):
            if amp_fn is None:
                raise NumericalValueError(
                    "wavefunction returned nonfinite log amplitudes in apply_operator"
                )
            raw = amp_fn(batch, log_scale=0.0)
            if not is_multi:
                raw = raw.unsqueeze(1)
            raw = raw.to(torch.complex128 if raw.is_complex() else torch.float64)
            if not bool(torch.isfinite(raw).all()):
                raise NumericalValueError(
                    "wavefunction amplitude returned nonfinite values in apply_operator"
                )
            mag = raw.abs()
            nz = mag > 0
            shift = torch.where(nz, mag.clamp_min(1e-300).log(), torch.zeros_like(mag))
            unit = torch.where(
                nz, raw / torch.where(nz, mag, torch.ones_like(mag)), torch.zeros_like(raw)
            )
            amp_chunks.append(unit)
            scale_chunks.append(shift.to(torch.float64))
            continue
        shift = torch.where(is_node, torch.zeros_like(log_real), log_real)
        if logs.is_complex():
            safe_imag = torch.where(is_node, torch.zeros_like(logs.imag), logs.imag).to(
                torch.float64
            )
            # Keep signed real wavefunctions (e.g. SpinAdaptedNNBF(dtype=float64), where imag is 0 or +-pi)
            # strictly float64 rather than inflating downstream design matrices and Grams by 2x-4x.
            if bool((torch.sin(safe_imag).abs() <= 1e-12).all()):
                unit = torch.where(is_node, torch.zeros_like(shift), torch.cos(safe_imag))
            else:
                unit = torch.polar(
                    torch.where(is_node, torch.zeros_like(shift), torch.ones_like(shift)), safe_imag
                )
        else:
            unit = torch.where(is_node, torch.zeros_like(shift), torch.ones_like(shift))
        amp_chunks.append(unit)
        scale_chunks.append(shift)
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
    amp_fn = getattr(family, "amplitude", None)
    chunks: list[torch.Tensor] = []
    for start in range(0, n, chunk_size):
        batch = states[start : start + chunk_size]
        if log_scale.ndim == 0:
            s_chunk = log_scale
        elif log_scale.ndim == 1 and len(log_scale) == n:
            s_chunk = log_scale[start : start + len(batch)]
        elif log_scale.ndim == 2 and log_scale.shape[0] == n:
            s_chunk = log_scale[start : start + len(batch)]
        else:
            s_chunk = log_scale
        if amp_fn is not None:
            val = amp_fn(batch, log_scale=s_chunk)
            if not is_multi:
                val = check_wavefunction_values(val, batch).unsqueeze(1)
        else:
            logs = family(batch) if is_multi else wavefunction_values(family, batch).unsqueeze(1)
            log_real = logs.real
            is_node = log_real.isneginf()
            if torch.is_grad_enabled() and logs.requires_grad and bool(is_node.any()):
                raise ValueError(
                    "differentiating apply_operator at a wavefunction node requires model.amplitude"
                )
            safe_real = torch.where(is_node, torch.zeros_like(log_real), log_real)
            shift = safe_real.detach()
            if logs.is_complex():
                safe_imag = torch.where(is_node, torch.zeros_like(logs.imag), logs.imag)
                unit = torch.complex(safe_real - shift, safe_imag).exp()
            else:
                unit = (safe_real - shift).exp()
            unit = torch.where(is_node, torch.zeros_like(unit), unit)
            if s_chunk.ndim == 1 and len(s_chunk) == len(batch):
                s_b = s_chunk[:, None]
            elif s_chunk.ndim == 1 and len(s_chunk) == n_states:
                s_b = s_chunk[None, :]
            else:
                s_b = s_chunk
            val = scale_amplitude(unit, shift - s_b)
        chunks.append(val)
    dtype = chunks[0].dtype
    for c in chunks[1:]:
        dtype = torch.promote_types(dtype, c.dtype)
    return torch.cat([c.to(dtype) for c in chunks], dim=0)


def _broadcast_log_scale(
    log_scale: float | torch.Tensor, batch: int, n_states: int, device: torch.device
) -> torch.Tensor:
    s = (
        log_scale
        if isinstance(log_scale, torch.Tensor)
        else torch.as_tensor(log_scale, dtype=torch.float64, device=device)
    )
    s = s.detach().to(device=device, dtype=torch.float64)
    if s.ndim == 0:
        return s.expand(batch, n_states)
    if s.ndim == 1:
        if len(s) == batch:
            return s[:, None].expand(batch, n_states)
        if len(s) == n_states:
            return s[None, :].expand(batch, n_states)
    if s.ndim == 2 and s.shape == (batch, n_states):
        return s
    raise ValueError(f"log_scale must be scalar, [{batch}], [{n_states}], or [{batch}, {n_states}]")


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


def _reduce_polar_rows(
    diagonal: torch.Tensor,
    offsets: torch.Tensor,
    values: torch.Tensor,
    center_amp: torch.Tensor,
    center_scale: torch.Tensor,
    nbr_amp: torch.Tensor,
    nbr_scale: torch.Tensor,
    target_log_scale: torch.Tensor | None,
    *,
    return_polar: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Overflow-safe reduction of sum_y H_{xy} exp(-s_{xa}) psi_a(y) for all K columns."""
    b, k = center_amp.shape
    dtype = torch.promote_types(torch.promote_types(diagonal.dtype, values.dtype), center_amp.dtype)
    if dtype == torch.float32:
        dtype = torch.float64
    elif dtype == torch.complex64:
        dtype = torch.complex128

    diag_c = diagonal.to(dtype)
    val_c = values.to(dtype)
    c_amp = center_amp.to(dtype)
    n_amp = nbr_amp.to(dtype)

    # Diagonal contribution: diag_x * c_amp[x, a] * exp(center_scale[x, a] - target_log_scale[x, a])
    diag_nonzero = (diag_c != 0)[:, None] & (c_amp != 0)
    diag_log = torch.where(
        diag_nonzero,
        diag_c.abs().clamp_min(1e-300).log()[:, None] + center_scale,
        torch.full_like(center_scale, -torch.inf),
    )

    if len(val_c) == 0:
        out = diag_c[:, None] * c_amp
        if return_polar:
            return out, center_scale
        assert target_log_scale is not None
        return scale_amplitude(out, center_scale - target_log_scale)

    bra = torch.repeat_interleave(
        torch.arange(b, device=diagonal.device),
        offsets.diff(),
        output_size=len(val_c),
    )
    edge_nonzero = (val_c != 0)[:, None] & (n_amp != 0)
    edge_log = torch.where(
        edge_nonzero,
        val_c.abs().clamp_min(1e-300).log()[:, None] + nbr_scale,
        torch.full_like(nbr_scale, -torch.inf),
    )

    # Per-(row, state) peak log scale across diagonal and all connected off-diagonals
    peak = diag_log.clone()
    peak.scatter_reduce_(0, bra[:, None].expand(-1, k), edge_log, reduce="amax", include_self=True)
    safe_peak = torch.where(peak.isfinite(), peak, torch.zeros_like(peak))

    # Accumulate stabilized terms in FP64/complex128 at scale `safe_peak`
    diag_term = torch.where(
        diag_nonzero,
        diag_c.sgn()[:, None] * c_amp * (diag_log - safe_peak).clamp_max(0.0).exp(),
        torch.zeros_like(c_amp),
    )
    edge_term = torch.where(
        edge_nonzero,
        val_c.sgn()[:, None] * n_amp * (edge_log - safe_peak[bra]).clamp_max(0.0).exp(),
        torch.zeros_like(n_amp),
    )
    total = diag_term.index_add(0, bra, edge_term)
    if return_polar:
        return total, safe_peak
    assert target_log_scale is not None
    return scale_amplitude(total, safe_peak - target_log_scale)


def _sample_semistochastic_edges(
    offsets: torch.Tensor,
    states: torch.Tensor,
    values: torch.Tensor,
    *,
    threshold: float,
    n_draws: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition each row into C_det (|H_xy| >= threshold) and C_stoch = C \\ C_det.

    Draws ``n_draws`` edges per row strictly from C_stoch with probabilities proportional
    to |H_xy| so there is zero double counting between deterministic and stochastic terms,
    and reuses the exact same sampled connections across all K candidate states.
    """
    b = len(offsets) - 1
    device = offsets.device
    if len(values) == 0:
        return offsets, states, values

    off_list = offsets.tolist()
    mags = values.abs()
    is_det = mags >= threshold

    new_counts: list[int] = []
    sel_indices: list[torch.Tensor] = []
    sel_weights: list[torch.Tensor] = []
    m = index(n_draws)
    if m < 1:
        raise ValueError("n_draws must be positive for semistochastic action")

    for row in range(b):
        start, stop = off_list[row], off_list[row + 1]
        if start == stop:
            new_counts.append(0)
            continue
        row_idx = torch.arange(start, stop, device=device)
        det_mask = is_det[start:stop]
        det_idx = row_idx[det_mask]
        stoch_idx = row_idx[~det_mask]

        row_parts_idx: list[torch.Tensor] = []
        row_parts_val: list[torch.Tensor] = []
        if len(det_idx):
            row_parts_idx.append(det_idx)
            row_parts_val.append(values[det_idx])
        if len(stoch_idx):
            stoch_mags = mags[stoch_idx]
            total_mass = stoch_mags.sum()
            if total_mass > 0:
                probs = stoch_mags / total_mass
                drawn_local = torch.multinomial(
                    probs, num_samples=m, replacement=True, generator=generator
                )
                chosen_idx = stoch_idx[drawn_local]
                # Estimator weight: H_{xy} / (m * pi_x(y)) = sgn(H_{xy}) * total_mass / m
                chosen_val = values[chosen_idx] / (m * probs[drawn_local])
                row_parts_idx.append(chosen_idx)
                row_parts_val.append(chosen_val)
        if row_parts_idx:
            cat_idx = torch.cat(row_parts_idx)
            cat_val = torch.cat(row_parts_val)
            sel_indices.append(cat_idx)
            sel_weights.append(cat_val)
            new_counts.append(len(cat_idx))
        else:
            new_counts.append(0)

    new_offsets = torch.zeros(b + 1, dtype=torch.int64, device=device)
    if b > 0:
        new_offsets[1:] = torch.tensor(new_counts, dtype=torch.int64, device=device).cumsum(0)
    if not sel_indices:
        return (
            new_offsets,
            torch.empty((0, states.shape[1]), dtype=torch.int64, device=device),
            values.new_empty(0),
        )
    all_idx = torch.cat(sel_indices)
    all_val = torch.cat(sel_weights)
    return new_offsets, states[all_idx], all_val


def apply_operator(
    H,
    family,
    x: torch.Tensor,
    *,
    log_scale: float | torch.Tensor = 0.0,
    chunk_size: int = 4096,
    execution: str = "auto",
    method: Literal["exact", "semistochastic"] = "exact",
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
    validate_execution(execution)
    if method not in ("exact", "semistochastic"):
        raise ValueError("apply_operator method must be 'exact' or 'semistochastic'")
    chunk_size = index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    x, dims = configurations_for_rows(H, x, execution)
    is_multi = hasattr(family, "n_states")
    n_states = int(getattr(family, "n_states", 1))
    b = len(x)
    if b == 0:
        empty = torch.empty((0, n_states), dtype=torch.complex128, device=x.device)
        return empty if is_multi else empty[:, 0]

    target_scale = _broadcast_log_scale(log_scale, b, n_states, x.device)
    nvidia = is_nvidia(x.device)
    grad_enabled = torch.is_grad_enabled()
    if method == "exact" or threshold <= 0.0:
        row_plan = exact_rows(H, x, chunk_size, execution, nvidia)
        row_eval = row_plan.evaluate
        row_chunk = min(chunk_size, max(1, row_plan.row_chunk))
        use_semi = False
    else:
        row_eval, capacity, _ = semistochastic_rows(H, x, execution, nvidia)
        limit = (1 << 20) // max(1, capacity or 64)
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

    for start in range(0, b, row_chunk):
        stop = min(b, start + row_chunk)
        centers = x[start:stop]
        scale_chunk = None if center_inverse is not None else target_scale[start:stop]
        raw_rows = row_eval(centers)
        diagonal, offsets, nbr_states, values = _unpack_rows(raw_rows, n_sites)
        if use_semi:
            offsets, nbr_states, values = _sample_semistochastic_edges(
                offsets,
                nbr_states,
                values,
                threshold=float(threshold),
                n_draws=n_draws,
                generator=generator,
            )

        if not grad_enabled:
            if len(nbr_states):
                combined = torch.cat((centers, nbr_states), dim=0)
                uniq, inv = _unique_state_rows(combined, dims, execution)
                uniq_amp, uniq_scale = _eval_family_polar_no_grad(family, uniq, chunk_size)
                c_inv = inv[: len(centers)]
                n_inv = inv[len(centers) :]
                center_amp, center_scale = uniq_amp[c_inv], uniq_scale[c_inv]
                nbr_amp, nbr_scale = uniq_amp[n_inv], uniq_scale[n_inv]
            else:
                uniq, inv = _unique_state_rows(centers, dims, execution)
                uniq_amp, uniq_scale = _eval_family_polar_no_grad(family, uniq, chunk_size)
                center_amp, center_scale = uniq_amp[inv], uniq_scale[inv]
                nbr_amp = center_amp.new_empty((0, n_states))
                nbr_scale = center_scale.new_empty((0, n_states))
            if center_inverse is not None:
                res, peak_part = _reduce_polar_rows(
                    diagonal,
                    offsets,
                    values,
                    center_amp,
                    center_scale,
                    nbr_amp,
                    nbr_scale,
                    None,
                    return_polar=True,
                )
                peak_outputs.append(peak_part)
            else:
                res = _reduce_polar_rows(
                    diagonal,
                    offsets,
                    values,
                    center_amp,
                    center_scale,
                    nbr_amp,
                    nbr_scale,
                    scale_chunk,
                )
        else:
            assert scale_chunk is not None
            # Differentiable path: use a common detached scale per column for the chunk
            with torch.no_grad():
                combined = torch.cat((centers, nbr_states), dim=0) if len(nbr_states) else centers
                uniq, inv = _unique_state_rows(combined, dims, execution)
                _, uniq_s = _eval_family_polar_no_grad(family, uniq, chunk_size)
                col_ref = uniq_s.amax(dim=0)
                col_ref = torch.where(col_ref.isfinite(), col_ref, torch.zeros_like(col_ref))
            uniq_amps = _eval_family_scaled_grad(family, uniq, col_ref, chunk_size)
            dtype = torch.promote_types(
                torch.promote_types(diagonal.dtype, values.dtype), uniq_amps.dtype
            )
            uniq_amps = uniq_amps.to(dtype)
            c_amps = uniq_amps[inv[: len(centers)]]
            res = diagonal.to(dtype)[:, None] * c_amps
            if len(values):
                bra = torch.repeat_interleave(
                    torch.arange(len(centers), device=centers.device),
                    offsets.diff(),
                    output_size=len(values),
                )
                n_amps = uniq_amps[inv[len(centers) :]]
                res = res.index_add(0, bra, values.to(dtype)[:, None] * n_amps)
            res = scale_amplitude(res, col_ref[None, :] - scale_chunk)
        outputs.append(res)

    out_dtype = outputs[0].dtype
    for part in outputs[1:]:
        out_dtype = torch.promote_types(out_dtype, part.dtype)
    result = torch.cat([part.to(out_dtype) for part in outputs], dim=0)
    if center_inverse is not None:
        uniq_peak = torch.cat(peak_outputs, dim=0)
        result = scale_amplitude(
            result[center_inverse], uniq_peak[center_inverse] - orig_target_scale
        )
    return result if is_multi else result[:, 0]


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw two independent semistochastic action estimates for unbiased cross-variance."""
    if threshold <= 0.0:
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
        method="semistochastic",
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
        method="semistochastic",
        threshold=threshold,
        n_draws=n_draws,
        generator=generator,
    )
    return b1, b2
