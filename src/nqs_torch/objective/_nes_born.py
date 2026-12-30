"""Born determinant force and wedge-space tangent products."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from nqs_torch._precision.failure import (
    before_collective,
    optional_collective,
)
from nqs_torch._wavefunction import (
    scaled_family,
    scaled_wavefunction,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
    realify_residual,
)
from nqs_torch.local_energy._action import (
    born_local_matrix,
    weight_nes_matrix,
)

from ._affine_gram import affine_gram
from ._column_gram import independent_columns, parameter_panels
from ._nes_common import (
    TupleAction,
    _restore_matrix,
    _root_projector,
    _tuple_scale_slice,
    finish_evaluation,
)
from ._protocols import ObjectiveEvaluation

if TYPE_CHECKING:
    from ._nes import NES


def evaluate_born(
    objective: NES,
    action: TupleAction,
    batch,
    layout: RealParameterLayout,
    parallel: SampleParallel,
    chunk_size: int,
    scale_factor: float,
    *,
    need_tangent: bool,
    diagnostics: bool,
    factor_workspace: int,
) -> ObjectiveEvaluation:
    family = layout.model
    x_tuples, Phi_det, B_det, tuple_scales, col_offsets, weights = action
    work_dtype = Phi_det.dtype
    b, k, n_sites = x_tuples.shape
    device = x_tuples.device
    with torch.no_grad():

        def _factor_and_solve():
            if b == 0:
                return (
                    torch.empty((0, k, k), dtype=work_dtype, device=device),
                    torch.empty((0, k, k), dtype=work_dtype, device=device),
                    torch.empty(0, dtype=work_dtype, device=device),
                )
            L_loc_i, lu, pivots = born_local_matrix(Phi_det, B_det)
            eye = torch.eye(k, dtype=work_dtype, device=device).expand(b, k, k)
            # Phi^{-1}: shape [B, K, K] where (Phi^{-1})_{a, i} satisfies Tr(Phi^{-1} dPhi) = sum_{i,a} (Phi^{-1})_{a,i} dPhi_{i,a}
            Phi_inv_i = torch.linalg.lu_solve(lu, pivots, eye)
            eps_loc_i = L_loc_i.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B]
            return (
                (
                    _restore_matrix(L_loc_i, col_offsets)
                    if objective.root_weights is not None
                    else weight_nes_matrix(L_loc_i, weights, col_offsets)
                    if diagnostics
                    else None
                ),
                Phi_inv_i,
                eps_loc_i,
            )

        weighted_local, Phi_inv, eps_loc = before_collective(_factor_and_solve)

        E_mean = parallel.sum_((weights * eps_loc).sum())
        delta_eps = eps_loc - E_mean
        energy_real = E_mean.real
        energy_imag = E_mean.imag if E_mean.is_complex() else torch.zeros_like(energy_real)
        loss = energy_real * scale_factor
        roots = {}
        if objective.root_weights is not None:
            assert weighted_local is not None
            mean_matrix = parallel.sum_((weights[:, None, None] * weighted_local).sum(0))
            projector, roots = _root_projector(mean_matrix, objective.root_weights)
            local = torch.einsum("ij,bji->b", projector, weighted_local)
            mean = (projector * mean_matrix.mT).sum()
            delta_eps = local - mean
            loss = mean.real * scale_factor
        # Wirtinger cotangent on Phi_{i, a} for Re(c^* Tr(Phi^{-1} dPhi)) is c * conj((Phi^{-1})_{a, i}) = c * Phi_inv.mH
        Phi_inv_mH = Phi_inv.mH  # [B, K, K]

    tup_chunk = max(1, chunk_size // max(1, k))

    def _local_vjp(scalar_cot: torch.Tensor) -> torch.Tensor:
        if layout.n_parameters == 0 or b == 0:
            return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
        acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
        for start in range(0, b, tup_chunk):
            stop = min(b, start + tup_chunk)
            sub_x = x_tuples[start:stop].reshape((stop - start) * k, n_sites)
            sub_c = scalar_cot[start:stop]
            sub_mat_cot = (sub_c[:, None, None] * Phi_inv_mH[start:stop]).reshape(
                (stop - start) * k, k
            )
            sub_scales = _tuple_scale_slice(tuple_scales, slice(start, stop))
            phi_c = scaled_family(family, sub_x, sub_scales)
            acc.add_(parameter_vjp_from_output(phi_c, layout, sub_mat_cot))
        return acc

    blocks = ()
    if need_tangent:
        blocks, _ = optional_collective(
            lambda: independent_columns(family, layout, k), parallel, device
        )
        blocks = blocks or ()

    gram = factored_force = None
    if blocks and not work_dtype.is_complex:
        gram, factored_force = affine_gram(
            family,
            layout,
            x_tuples.flatten(0, 1),
            tuple_scales.reshape(-1, k).expand(b * k, k),
            Phi_inv_mH.flatten(0, 1),
            scale_factor,
            parallel,
            chunk_size,
            tuple_weights=weights,
        )

    def local_force():
        cot = (2.0 * scale_factor) * weights * delta_eps
        if factored_force is not None and factor_workspace:
            local = factored_force(
                (cot[:, None, None] * Phi_inv_mH).flatten(0, 1), factor_workspace
            )
            if local is not None:
                return local
        return _local_vjp(cot)

    force = parallel.sum_(before_collective(local_force))

    tangent = None
    target_vec = None
    if need_tangent:
        sqrt_w = weights.sqrt()
        rt_scale = scale_factor**0.5
        target_vec = realify_residual((2.0 * rt_scale) * sqrt_w * delta_eps)

        def _jvp_fn(vec: torch.Tensor) -> torch.Tensor:
            def _local_jvp_b():
                if b == 0:
                    return (
                        torch.empty(0, dtype=work_dtype, device=device),
                        torch.zeros((), dtype=work_dtype, device=device),
                    )
                ov_out = torch.empty(b, dtype=work_dtype, device=device)
                for start in range(0, b, tup_chunk):
                    stop = min(b, start + tup_chunk)
                    sub_x = x_tuples[start:stop].reshape((stop - start) * k, n_sites)
                    sub_scales = _tuple_scale_slice(tuple_scales, slice(start, stop))
                    dphi = (
                        parameter_jvp_functional(
                            lambda m: scaled_family(m, sub_x, sub_scales),
                            layout,
                            vec,
                        )
                        .to(work_dtype)
                        .reshape(stop - start, k, k)
                    )
                    ov_out[start:stop] = (Phi_inv[start:stop].transpose(-1, -2) * dphi).sum(
                        dim=(-1, -2)
                    )
                return ov_out, (weights * ov_out).sum()

            ov, local_m = before_collective(_local_jvp_b)
            mean_ov = parallel.sum_(local_m)
            if b == 0:
                return ov
            return sqrt_w * (ov - mean_ov)

        def _adjoint_fn(res: torch.Tensor) -> torch.Tensor:
            res_c = res.to(work_dtype)
            local_a = (
                (sqrt_w * res_c).sum()
                if b > 0
                else torch.zeros((), dtype=work_dtype, device=device)
            )
            alpha = parallel.sum_(local_a)
            cot = sqrt_w * res_c - weights * alpha
            return parallel.sum_(before_collective(_local_vjp, cot))

        is_c_born = work_dtype.is_complex
        design_rows_born = (2 * b) if is_c_born else b
        chunk_born = min(max(1, tup_chunk), max(1, b)) if b > 0 else 0
        design_peak_born = (
            design_rows_born * layout.n_parameters * 8
            + 2 * chunk_born * layout.n_parameters * (16 if is_c_born else 8)
            + layout.n_parameters * (16 if is_c_born else 8)
        )

        def _design_fn(states=family, parameters=layout, columns=slice(None)) -> torch.Tensor:
            width = parameters.n_parameters

            def _local_fill_born():
                if b == 0:
                    return (
                        torch.empty((0, width), dtype=torch.float64, device=device),
                        torch.zeros(width, dtype=work_dtype, device=device),
                    )
                out = torch.empty((design_rows_born, width), dtype=torch.float64, device=device)
                local_mean = torch.zeros(width, dtype=work_dtype, device=device)
                for start in range(0, b, tup_chunk):
                    stop = min(b, start + tup_chunk)
                    sub_t = x_tuples[start:stop]
                    sub_scales = _tuple_scale_slice(tuple_scales, slice(start, stop))[..., columns]
                    sub_inv_t = Phi_inv[start:stop].transpose(-1, -2).detach()[..., columns]

                    def log_det_tangent(model, ids):
                        # Freeze inverse action and differentiate only Phi.
                        x = sub_t.index_select(0, ids)
                        scale = _tuple_scale_slice(sub_scales, ids)
                        rows = x.reshape(-1, n_sites)
                        if columns.start is None:
                            phi = scaled_family(model, rows, scale)
                        else:
                            column = scale.reshape(()) if scale.numel() == 1 else scale.flatten()
                            phi = scaled_wavefunction(model, rows, column)
                        phi = phi.to(work_dtype).reshape(len(ids), k, sub_inv_t.shape[-1])
                        return (sub_inv_t.index_select(0, ids) * phi).sum(dim=(-1, -2))

                    ids = torch.arange(stop - start, device=device)
                    jac_c = parameter_jacobian_rows(
                        lambda indices: log_det_tangent(states, indices),
                        ids,
                        parameters,
                        chunk_size=len(ids),
                        functional_eval=log_det_tangent,
                    ).to(work_dtype)
                    if is_c_born:
                        out[start:stop] = jac_c.real.to(torch.float64)
                        out[b + start : b + stop] = jac_c.imag.to(torch.float64)
                    else:
                        out[start:stop] = jac_c.to(torch.float64)
                    local_mean.add_((weights[start:stop, None] * jac_c).sum(dim=0))
                return out, local_mean

            out, local_mean = before_collective(_local_fill_born)
            mean_O = parallel.sum_(local_mean)
            if b == 0:
                return out
            sw = sqrt_w.to(torch.float64)[:, None]
            if is_c_born:
                out[:b].sub_(mean_O.real.to(torch.float64)[None, :]).mul_(sw)
                out[b:].sub_(mean_O.imag.to(torch.float64)[None, :]).mul_(sw)
            else:
                out.sub_(mean_O.to(torch.float64)[None, :]).mul_(sw)
            return out

        def _design_blocks(max_columns=None):
            for i, head, parameters in blocks:
                for part in parameter_panels(parameters, max_columns):
                    design = _design_fn(head, part, slice(i, i + 1))
                    if rt_scale != 1.0:
                        design.mul_(rt_scale)
                    yield design
                    del design

        block_columns = max((part.n_parameters for _, _, part in blocks), default=0)

        tangent = AmplitudeTangentOperator(
            layout=layout,
            parallel=parallel,
            device=device,
            jvp_fn=_jvp_fn,
            adjoint_fn=_adjoint_fn,
            design_fn=_design_fn,
            metric_scale=scale_factor,
            design_rows_local=design_rows_born,
            replicated_gram_fn=gram,
            design_construction_peak_bytes=design_peak_born,
            design_blocks_fn=_design_blocks if blocks else None,
            design_block_peak_bytes=(
                (design_peak_born // layout.n_parameters) * block_columns if block_columns else None
            ),
            design_block_columns=block_columns,
            design_block_min_columns=max(
                (size for _, _, part in blocks for size in part.sizes), default=0
            ),
            residual_shape=(b,),
            complex_residual=is_c_born,
        )

    diag = {
        "route": "B_nes",
        "mode": "born",
        "energy_reduction": objective.energy_reduction,
        "n_states": k,
        "n_tuples_local": batch.n_tuples,
        "n_evaluated_tuples_local": b,
    }
    if roots:
        diag.update(
            energy_sum_real=float(energy_real),
            energy_sum_imag=float(energy_imag),
            nes_direct_eigenvalues_real=roots["root_energies"],
            nes_direct_eigenvalues_imag=roots["root_imag"],
        )
    elif diagnostics:
        # The non-Hermitian diagnostic spectrum requires a collective
        # and a host synchronization. Neither contributes to the force.
        assert weighted_local is not None
        mean_matrix = parallel.sum_(weighted_local.sum(dim=0))
        spectrum = torch.linalg.eigvals(mean_matrix)
        spectrum = spectrum[spectrum.real.argsort(stable=True)]
        pairs = torch.cat(
            (
                torch.stack((energy_real, energy_imag)).reshape(1, 2),
                torch.view_as_real(spectrum),
            )
        )
        re, im = pairs.T.tolist()
        diag.update(
            energy_sum_real=re[0],
            energy_sum_imag=im[0],
            nes_direct_eigenvalues_real=re[1:],
            nes_direct_eigenvalues_imag=im[1:],
        )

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
