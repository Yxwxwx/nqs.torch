"""Grassmann force and projected tangents for exact, direct and marginal measures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
)
from nqs_torch._wavefunction import (
    scaled_family,
)
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
    realify_residual,
)

from ._affine_gram import affine_gram
from ._column_gram import complex_column_gram
from ._marginal import coalesce_subspace_rows
from ._nes_common import (
    _root_projector,
    _tuple_scale_slice,
    finish_evaluation,
)

if TYPE_CHECKING:
    from ._nes import NES


def evaluate_subspace(
    objective: NES,
    family,
    layout,
    x,
    col_scales,
    psi_det,
    h_psi,
    parallel,
    chunk_size,
    batch,
    need_tangent,
    *,
    marginal=None,
    direct=False,
    factor_workspace=0,
    diagnostics=False,
):
    k = psi_det.shape[-1]
    work_dtype = psi_det.dtype
    device = x.device
    scale_factor = objective._reduction_factor(k)
    physical_rows = len(x)
    with torch.no_grad():
        if objective.coalesce_rows and (marginal is not None or direct):
            x, col_scales, psi_det, h_psi = coalesce_subspace_rows(
                x, col_scales, psi_det, h_psi, parallel, family
            )
        S = parallel.sum_(psi_det.mH @ psi_det)
        H_sub = parallel.sum_(psi_det.mH @ h_psi)
        S_herm = 0.5 * (S + S.mH)
        gram_eigs, U = torch.linalg.eigh(S_herm)
        max_e = float(gram_eigs[-1].item())
        min_e = float(gram_eigs[0].item())
        if max_e <= 0 or min_e <= objective.rank_tol * max_e:
            raise NumericalValueError(
                f"NES overlap Gram matrix S is singular or rank-deficient "
                f"(min_eig={min_e:.3e}, max_eig={max_e:.3e})"
            )
        S_inv = U @ (U.mH * gram_eigs.reciprocal()[:, None])
        S_inv_sqrt = U @ (U.mH * gram_eigs.rsqrt()[:, None])
        M = S_inv @ H_sub  # S^{-1} H_sub
        trace_val = M.diagonal().sum()
        energy_real = trace_val.real
        energy_imag = trace_val.imag if trace_val.is_complex() else torch.zeros_like(energy_real)
        loss = energy_real * scale_factor

        def _apply_proj_perp(mat: torch.Tensor) -> torch.Tensor:
            # (I - P_sub) mat = mat - Psi @ (S_inv @ (Psi^H mat))
            local_proj = (
                psi_det.mH @ mat
                if len(x) > 0
                else torch.zeros((k, mat.shape[1]), dtype=work_dtype, device=device)
            )
            proj = parallel.sum_(local_proj)
            return mat - psi_det @ (S_inv @ proj)

        # P_sub v = Psi solve(S, Psi^H v) -- NEVER forms D x D matrix!
        # R_H = (I - P_sub) (H Psi) S^{-1/2} = (H Psi - Psi M) S^{-1/2}
        # V_src = R_H S^{-1/2} = (H Psi - Psi M) S^{-1}
        resid_h = h_psi - psi_det @ M
        R_H = resid_h @ S_inv_sqrt
        roots = {}
        if objective.root_weights is None:
            V_src = resid_h @ S_inv
        else:
            whitened = S_inv_sqrt @ H_sub @ S_inv_sqrt
            if marginal is not None:
                # Only the Ritz problem is Hermitianized. The residual uses the raw action.
                skew = (whitened - whitened.mH) * 0.5
                marginal["relative_antihermitian"] = float(
                    skew.norm() / whitened.norm().clamp_min(torch.finfo(skew.real.dtype).tiny)
                )
                whitened = (whitened + whitened.mH) * 0.5
            projector, roots = _root_projector(whitened, objective.root_weights, hermitian=True)
            # Reproject after whitening so amplified roundoff along the span cannot drive the force.
            R_H = _apply_proj_perp(R_H @ projector)
            V_src = R_H @ S_inv_sqrt
            loss = scale_factor * (projector * whitened.mT).sum().real

    ids = torch.arange(len(x), device=device)

    def values(module, indices):
        return scaled_family(
            module, x.index_select(0, indices), _tuple_scale_slice(col_scales, indices)
        )

    gram = factored_force = None
    if need_tangent and marginal is not None and not work_dtype.is_complex:
        gram, factored_force = affine_gram(
            family,
            layout,
            x,
            col_scales,
            psi_det,
            scale_factor,
            parallel,
            chunk_size,
            whitening=S_inv_sqrt,
        )

    if need_tangent and (marginal is not None or direct) and work_dtype.is_complex:
        gram = complex_column_gram(
            family,
            layout,
            x,
            col_scales,
            psi_det,
            S_inv_sqrt,
            scale_factor,
            parallel,
            chunk_size,
        )

    def _local_force() -> torch.Tensor:
        if layout.n_parameters == 0 or len(x) == 0:
            return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
        if factored_force is not None and factor_workspace:
            local = factored_force((2.0 * scale_factor) * V_src, factor_workspace)
            if local is not None:
                return local
        acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
        for start in range(0, len(x), chunk_size):
            sub_x = ids[start : start + chunk_size]
            sub_v = V_src[start : start + len(sub_x)]
            psi_c = values(family, sub_x)
            cot = (2.0 * scale_factor) * sub_v
            acc.add_(parameter_vjp_from_output(psi_c, layout, cot))
        return acc

    force = parallel.sum_(before_collective(_local_force))

    tangent = None
    target_vec = None
    if need_tangent:
        # X^T X = scale_factor * Re Tr(T_mu^H T_nu), X^T y = scale_factor * 2 Re Tr(T_mu^H R_H) = force
        # Multiply both design and target by sqrt(scale_factor) so QGT.from_design matches exactly.
        rt_scale = scale_factor**0.5
        target_vec = realify_residual((2.0 * rt_scale) * R_H)

        def _jvp_fn(vec: torch.Tensor) -> torch.Tensor:
            def _local_jvp():
                if len(x) == 0:
                    return torch.empty((0, k), dtype=work_dtype, device=device)
                dpsi_out = torch.empty((len(x), k), dtype=work_dtype, device=device)
                for start in range(0, len(x), chunk_size):
                    stop = min(len(x), start + chunk_size)
                    sub_x = ids[start:stop]
                    dpsi = parameter_jvp_functional(
                        lambda m, sx=sub_x: values(m, sx),
                        layout,
                        vec,
                    )
                    dpsi_out[start:stop] = dpsi.to(work_dtype)
                return dpsi_out

            dPsi = before_collective(_local_jvp)
            return _apply_proj_perp(dPsi) @ S_inv_sqrt

        def _adjoint_fn(res: torch.Tensor) -> torch.Tensor:
            # Re Tr(T_mu^H res) = Re Tr((dPsi)^H [(I - P_sub) res S^{-1/2}])
            res_m = res.reshape(len(x), k).to(work_dtype)
            cot_all = _apply_proj_perp(res_m) @ S_inv_sqrt

            def _local_adj():
                if layout.n_parameters == 0 or len(x) == 0:
                    return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
                acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
                for start in range(0, len(x), chunk_size):
                    sub_x = ids[start : start + chunk_size]
                    sub_c = cot_all[start : start + len(sub_x)]
                    psi_c = values(family, sub_x)
                    acc.add_(parameter_vjp_from_output(psi_c, layout, sub_c))
                return acc

            return parallel.sum_(before_collective(_local_adj))

        n_d = len(x)
        dk = n_d * k
        is_c_fs = work_dtype.is_complex
        design_rows_fs = (2 * dk) if is_c_fs else dk
        chunk_fs = min(max(1, chunk_size), max(1, n_d)) if n_d > 0 else 0
        design_peak_fs = (
            design_rows_fs * layout.n_parameters * 8
            + chunk_fs * k * layout.n_parameters * (16 if is_c_fs else 8)
            + k * k * layout.n_parameters * (16 if is_c_fs else 8)
        )

        def _design_fn() -> torch.Tensor:
            def _local_fill_fs():
                if n_d == 0:
                    return (
                        torch.empty((0, layout.n_parameters), dtype=torch.float64, device=device),
                        torch.zeros((k, k * layout.n_parameters), dtype=work_dtype, device=device),
                    )
                out = torch.empty(
                    (design_rows_fs, layout.n_parameters), dtype=torch.float64, device=device
                )
                local_proj = torch.zeros(
                    (k, k * layout.n_parameters), dtype=work_dtype, device=device
                )
                for start in range(0, n_d, chunk_size):
                    stop = min(n_d, start + chunk_size)
                    mb = stop - start
                    sub_x = ids[start:stop]
                    j_sub = parameter_jacobian_rows(
                        lambda bx: values(family, bx),
                        sub_x,
                        layout,
                        chunk_size=mb,
                        functional_eval=values,
                    ).to(work_dtype)  # [mb * K, P]
                    r0, r1 = start * k, stop * k
                    if is_c_fs:
                        out[r0:r1] = j_sub.real.to(torch.float64)
                        out[dk + r0 : dk + r1] = j_sub.imag.to(torch.float64)
                    else:
                        out[r0:r1] = j_sub.to(torch.float64)
                    local_proj.add_(
                        psi_det[start:stop].mH @ j_sub.reshape(mb, k * layout.n_parameters)
                    )
                return out, local_proj

            out, local_proj = before_collective(_local_fill_fs)
            proj = parallel.sum_(local_proj)  # [K, K*P]
            if n_d == 0:
                return out
            coeff = S_inv @ proj  # [K, K*P]
            for start in range(0, n_d, chunk_size):
                stop = min(n_d, start + chunk_size)
                mb = stop - start
                r0, r1 = start * k, stop * k
                if is_c_fs:
                    j_sub = torch.complex(out[r0:r1], out[dk + r0 : dk + r1])
                else:
                    j_sub = out[r0:r1]
                j_mat = j_sub.reshape(mb, k * layout.n_parameters)
                j_perp = (j_mat - psi_det[start:stop] @ coeff).reshape(mb, k, layout.n_parameters)
                t_sub = torch.einsum("dbp,ba->dap", j_perp, S_inv_sqrt).reshape(
                    mb * k, layout.n_parameters
                )
                if is_c_fs:
                    out[r0:r1] = t_sub.real.to(torch.float64)
                    out[dk + r0 : dk + r1] = t_sub.imag.to(torch.float64)
                else:
                    out[r0:r1] = t_sub.to(torch.float64)
            return out

        tangent = AmplitudeTangentOperator(
            layout=layout,
            parallel=parallel,
            device=device,
            jvp_fn=_jvp_fn,
            adjoint_fn=_adjoint_fn,
            design_fn=_design_fn,
            metric_scale=scale_factor,
            design_rows_local=design_rows_fs,
            replicated_gram_fn=gram,
            design_construction_peak_bytes=design_peak_fs,
            residual_shape=(n_d, k),
            sample_rows_local=physical_rows,
            complex_residual=is_c_fs,
        )

    diag: dict[str, Any] = {
        "route": "B_nes",
        "mode": "direct_ar" if direct else "fullsum" if marginal is None else "born",
        "energy_reduction": objective.energy_reduction,
        "n_states": k,
        "energy_sum_real": float(energy_real.item()),
        "energy_sum_imag": float(energy_imag.item()),
        "gram_eigenvalues": gram_eigs.tolist(),
        "gram_condition": float((max_e / min_e)),
    }
    if objective.coalesce_rows:
        diag["n_derivative_rows_local"] = len(x)
    if direct:
        diag.update(
            route="direct_ar",
            n_physical_rows_local=physical_rows,
            n_draws_local=batch.n_draws_local,
        )
    if marginal is not None:
        diag.update(
            marginal,
            born_estimator="marginal",
            n_tuples_local=batch.n_tuples,
            n_evaluated_tuples_local=physical_rows // k,
        )
        if diagnostics:
            spectrum = torch.linalg.eigvals(M)
            spectrum = spectrum[spectrum.real.argsort(stable=True)]
            diag.update(
                nes_direct_eigenvalues_real=spectrum.real.tolist(),
                nes_direct_eigenvalues_imag=spectrum.imag.tolist(),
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
