"""Node-safe guided determinant amplitudes with the original proposal measure."""

from __future__ import annotations

from math import log
from typing import TYPE_CHECKING

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
)
from nqs_torch._wavefunction import (
    scale_amplitude,
    scaled_family,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import (
    RealParameterLayout,
    det_and_action,
    node_safe_det,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
    scaled_det_and_action,
)
from nqs_torch.linalg import repeated_rows

from ._nes_common import (
    TupleAction,
    _restore_matrix,
    _root_projector,
    _tuple_scale_slice,
    finish_evaluation,
)
from ._normalized_tangent import RowDerivatives, scalar_response
from ._protocols import ObjectiveEvaluation

if TYPE_CHECKING:
    from ._nes import NES


def _safe_tuple_boost(
    phi: torch.Tensor, action: torch.Tensor, desired: torch.Tensor
) -> torch.Tensor:
    """Bound a common entry-scale increase using determinant and cofactor volume bounds."""
    k = phi.shape[-1]
    info = torch.finfo(phi.real.dtype)
    # Leave room for rounding, LU growth, and contractions at the final scale.
    limit = log(info.max) - 32.0
    phi_cols = phi.abs().amax(dim=-2).clamp_min(info.tiny).log()
    act_cols = action.abs().amax(dim=-2).clamp_min(info.tiny).log()
    det_bound = phi_cols.sum(-1)
    action_bound = det_bound + (act_cols - phi_cols).amax(-1) + log(k)
    cofactor_bound = det_bound - phi_cols.amin(-1)
    order_cofactor = max(k - 1, 1)
    entry_room = limit - torch.maximum(phi_cols, act_cols).amax(-1)
    product_room = (limit - torch.maximum(det_bound, action_bound)) / k - 0.5 * log(k)
    cofactor_room = (limit - cofactor_bound) / order_cofactor - 0.5 * log(order_cofactor)
    available = torch.minimum(entry_room, torch.minimum(product_room, cofactor_room)).clamp_min(0)
    return torch.minimum(desired.clamp_min(0) / k, available)


def evaluate_guided(
    objective: NES,
    action: TupleAction,
    batch,
    layout: RealParameterLayout,
    parallel: SampleParallel,
    chunk_size: int,
    scale_factor: float,
    *,
    need_tangent: bool,
    sampling_mode: str,
    col_scale_sum: torch.Tensor,
    log_u: torch.Tensor,
) -> ObjectiveEvaluation:
    x_tuples, Phi_det, B_det, tuple_scales, col_offsets, weights = action
    work_dtype = Phi_det.dtype
    b, k, _ = x_tuples.shape
    device = x_tuples.device
    with torch.no_grad():
        # A frozen proposal is only defined up to a common multiplicative constant.
        raw = col_scale_sum - 0.5 * log_u
        bound = 0.5 * log(torch.finfo(torch.float64).max)
        if bool(parallel.max_((raw.abs() > bound).any().int())):

            def log_peak():
                if not b:
                    return raw.new_tensor(-torch.inf)
                logs = torch.linalg.slogdet(Phi_det).logabsdet + raw
                return logs.masked_fill(repeated_rows(x_tuples), -torch.inf).amax()

            peak = parallel.max_(before_collective(log_peak))
            if not peak.isfinite():
                raise NumericalValueError("NES guided amplitude path encountered invalid norm")
            raw = raw - peak

        def _local_guided_det():
            original = raw
            multiplier, entry_boost = original, None
            range_scale = None
            if bool((multiplier > bound).any()):
                entry_boost = _safe_tuple_boost(Phi_det, B_det, multiplier)
                multiplier = multiplier - k * entry_boost
            if b > 0:
                phi, action = Phi_det, B_det
                if entry_boost is not None:
                    phi = scale_amplitude(phi, entry_boost[:, None, None])
                    action = scale_amplitude(action, entry_boost[:, None, None])
                omega_scaled, h_omega_scaled, diag_d = det_and_action(
                    phi,
                    action,
                    structural_nodes=repeated_rows(x_tuples),
                    return_diagnostics=True,
                    matrix_action=objective.root_weights is not None,
                )
                z_loc = scale_amplitude(omega_scaled, multiplier).to(work_dtype)
                matrix = None
                if objective.root_weights is not None:
                    matrix = scale_amplitude(h_omega_scaled, multiplier[:, None, None])
                    h_omega_scaled = h_omega_scaled.diagonal(dim1=-2, dim2=-1).sum(-1)
                k_loc = scale_amplitude(h_omega_scaled, multiplier).to(work_dtype)
                if tuple_scales.ndim > 1:
                    retry = ~z_loc.isfinite() | ~k_loc.isfinite()
                    if matrix is not None:
                        retry |= ~matrix.isfinite().all(dim=(-2, -1))
                    if bool(retry.any()):
                        affected = retry.nonzero().flatten()
                        z_fixed, k_fixed = scaled_det_and_action(
                            Phi_det[affected], B_det[affected], original[affected]
                        )
                        z_loc[affected], k_loc[affected] = z_fixed, k_fixed
                        if matrix is not None:
                            # A column replacement gives one entry of adj(Phi) B even at a node.
                            for i in range(k):
                                replacement = torch.zeros_like(B_det[affected])
                                for j in range(k):
                                    replacement[:, :, i] = B_det[affected, :, j]
                                    _, matrix[affected, i, j] = scaled_det_and_action(
                                        Phi_det[affected], replacement, original[affected]
                                    )
                            matrix.masked_fill_(repeated_rows(x_tuples)[:, None, None], 0)
                        diag_d["n_scaled_det_fallback"] = len(affected)
                        diag_d["n_zero_det"] += int(
                            z_fixed.eq(0).sum() - omega_scaled[affected].eq(0).sum()
                        )
                        range_scale = original.masked_fill(~retry, torch.nan)
                        original = original.masked_fill(retry, 0)
                        multiplier = multiplier.masked_fill(retry, 0)
                        if entry_boost is not None:
                            entry_boost = entry_boost.masked_fill(retry, 0)
                        if not bool((z_loc.isfinite() & k_loc.isfinite()).all()):
                            raise NumericalValueError(
                                "normalized NES determinant action exceeds FP64 range"
                            )
                if matrix is not None:
                    matrix = _restore_matrix(matrix, col_offsets)
                return (
                    z_loc,
                    k_loc,
                    diag_d,
                    original,
                    multiplier,
                    entry_boost,
                    range_scale,
                    matrix,
                )
            return (
                torch.empty(0, dtype=work_dtype, device=device),
                torch.empty(0, dtype=work_dtype, device=device),
                {"n_singular_fallback": 0, "n_zero_det": 0},
                original,
                multiplier,
                entry_boost,
                range_scale,
                B_det,
            )

        (
            z_det,
            k_det,
            act_diag,
            original_multiplier,
            log_multiplier,
            boost,
            range_scale,
            local,
        ) = before_collective(_local_guided_det)

        N = parallel.sum_((weights * z_det.abs().square()).sum()).real
        if not torch.isfinite(N) or N <= 0:
            raise NumericalValueError(
                f"NES guided amplitude path encountered invalid norm N={float(N.item()):.3e}"
            )
        Ec = parallel.sum_((weights * z_det.conj() * k_det).sum()) / N
        energy_real = Ec.real
        energy_imag = Ec.imag if Ec.is_complex() else torch.zeros_like(energy_real)
        loss = energy_real * scale_factor

        source = (k_det - Ec * z_det) / N
        roots = {}
        if objective.root_weights is not None:
            assert local is not None
            mean_matrix = (
                parallel.sum_(((weights * z_det.conj())[:, None, None] * local).sum(0)) / N
            )
            projector, roots = _root_projector(mean_matrix, objective.root_weights)
            weighted_action = torch.einsum("ij,bji->b", projector, local)
            mean = (projector * mean_matrix.mT).sum()
            source = (weighted_action - mean * z_det) / N
            loss = mean.real * scale_factor

    tup_chunk = max(1, chunk_size // max(1, k))

    derivatives = _determinant_derivatives(
        layout,
        x_tuples,
        tuple_scales,
        log_multiplier,
        original_multiplier,
        boost,
        range_scale,
        tup_chunk,
    )
    force, tangent, target_vec = scalar_response(
        layout,
        parallel,
        z_det,
        N,
        weights,
        source,
        tup_chunk,
        derivatives,
        need_tangent=need_tangent,
        metric_scale=scale_factor,
    )

    diag = {
        "route": "B_nes",
        "mode": sampling_mode,
        "energy_reduction": objective.energy_reduction,
        "n_states": k,
        "n_tuples_local": b,
        "state_norm": float(N.item()),
        "energy_sum_real": float(energy_real.item()),
        "energy_sum_imag": float(energy_imag.item()),
        **act_diag,
    }

    return finish_evaluation(
        layout,
        batch,
        diag,
        roots,
        scale_factor,
        loss=loss,
        energy_real=energy_real,
        energy_imag=energy_imag,
        force=force,
        tangent=tangent,
        target_vec=target_vec,
    )


def _determinant_derivatives(
    layout,
    x_tuples,
    tuple_scales,
    log_multiplier,
    original_multiplier,
    boost,
    range_scale,
    tup_chunk,
):
    """Differentiate the guided determinant while retaining range and node safeguards."""
    family = layout.model
    b, k, n_sites = x_tuples.shape
    device = x_tuples.device

    def _range_slice(key):
        return None if range_scale is None else range_scale[key]

    def _tuple_det(
        model, tuples: torch.Tensor, gauges: torch.Tensor, entry_boost=None, guarded=None
    ):
        n = len(tuples)
        phi = scaled_family(model, tuples.reshape(n * k, n_sites), gauges).reshape(n, k, k)
        recovered = None
        if guarded is not None:
            special = ~guarded.isnan()
            selector = special[:, None, None]
            eye = torch.eye(k, dtype=phi.dtype, device=phi.device)
            stable = node_safe_det(
                torch.where(selector, phi, eye), log_multiplier=guarded.masked_fill(~special, 0)
            )
            recovered = special, stable
            phi = torch.where(selector, eye, phi)
        if entry_boost is not None:
            phi = scale_amplitude(phi, entry_boost[:, None, None])
        det = node_safe_det(phi)
        if recovered is not None:
            special, stable = recovered
            det = torch.where(special, stable, det)
        # Only repeated configurations are identically zero under parameter changes.
        return det.masked_fill(repeated_rows(tuples), 0)

    def _eval_z_chunk(
        model_obj, sub_tuples: torch.Tensor, sub_scale: torch.Tensor, sub_boost, gauges, guarded
    ) -> torch.Tensor:
        return scale_amplitude(
            _tuple_det(model_obj, sub_tuples, gauges, sub_boost, guarded), sub_scale
        )

    def _local_vjp_z(cot_all: torch.Tensor) -> torch.Tensor:
        if layout.n_parameters == 0 or b == 0:
            return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)

        def pullback(tuples, multiplier, entry_boost, cotangent, gauges, guarded):
            z = _eval_z_chunk(family, tuples, multiplier, entry_boost, gauges, guarded)
            return parameter_vjp_from_output(z, layout, cotangent)

        acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
        for start in range(0, b, tup_chunk):
            stop = min(b, start + tup_chunk)
            vjp = pullback(
                x_tuples[start:stop],
                log_multiplier[start:stop],
                None if boost is None else boost[start:stop],
                cot_all[start:stop],
                _tuple_scale_slice(tuple_scales, slice(start, stop)),
                _range_slice(slice(start, stop)),
            )
            if boost is not None and not bool(vjp.isfinite().all()):
                vjp = torch.zeros_like(acc)
                for row in range(start, stop):
                    src = slice(row, row + 1)
                    gauges = _tuple_scale_slice(tuple_scales, src)
                    part = pullback(
                        x_tuples[src],
                        log_multiplier[src],
                        boost[src],
                        cot_all[src],
                        gauges,
                        _range_slice(src),
                    )
                    if not bool(part.isfinite().all()):
                        part = pullback(
                            x_tuples[src],
                            original_multiplier[src],
                            None,
                            cot_all[src],
                            gauges,
                            _range_slice(src),
                        )
                    vjp.add_(part)
                if not bool(vjp.isfinite().all()):
                    raise NumericalValueError("NES guided pullback exceeds FP64 range")
            acc.add_(vjp)
        return acc

    def jvp(key, vec):
        start, stop = key.start, key.stop
        sub_t = x_tuples[start:stop]
        sub_scale = log_multiplier[start:stop]
        sub_boost = None if boost is None else boost[start:stop]
        gauges = _tuple_scale_slice(tuple_scales, slice(start, stop))
        guarded = _range_slice(slice(start, stop))
        dz_c = parameter_jvp_functional(
            lambda m: _eval_z_chunk(m, sub_t, sub_scale, sub_boost, gauges, guarded),
            layout,
            vec,
        )
        if sub_boost is not None and not bool(dz_c.isfinite().all()):
            unboosted = parameter_jvp_functional(
                lambda m: _eval_z_chunk(
                    m, sub_t, original_multiplier[start:stop], None, gauges, guarded
                ),
                layout,
                vec,
            )
            dz_c = torch.where(dz_c.isfinite(), dz_c, unboosted)
            if not bool(dz_c.isfinite().all()):
                raise NumericalValueError("NES guided directional derivative exceeds FP64 range")
        return dz_c

    def jacobian(key):
        start, stop = key.start, key.stop
        sub_t = x_tuples[start:stop]
        gauges = _tuple_scale_slice(tuple_scales, slice(start, stop))
        guarded = _range_slice(slice(start, stop))
        if boost is None and guarded is None and gauges.ndim == 1:
            j_raw = parameter_jacobian_rows(
                lambda bt: _tuple_det(family, bt, gauges),
                sub_t,
                layout,
                chunk_size=len(sub_t),
                functional_eval=lambda m, st: _tuple_det(m, st[None], gauges),
            )
        else:
            sub_boost = None if boost is None else boost[start:stop]

            def eval_indices(model, indices):
                return _tuple_det(
                    model,
                    sub_t.index_select(0, indices),
                    _tuple_scale_slice(gauges, indices),
                    None if sub_boost is None else sub_boost.index_select(0, indices),
                    None if guarded is None else guarded.index_select(0, indices),
                )

            j_raw = parameter_jacobian_rows(
                lambda idx: eval_indices(family, idx),
                torch.arange(len(sub_t), device=device),
                layout,
                chunk_size=len(sub_t),
                functional_eval=eval_indices,
            )
        return scale_amplitude(j_raw, log_multiplier[key, None])

    return RowDerivatives(_local_vjp_z, jvp, jacobian)
