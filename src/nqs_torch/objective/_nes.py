"""Route B: Natural Excited States (NES) for FullSum, pure determinant Born, and guided nodes."""

from __future__ import annotations

from typing import Any, Literal

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch._wavefunction import scale_amplitude
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    det_action,
    node_safe_det,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
    realify_residual,
)
from nqs_torch.local_energy._action import apply_operator

from ._protocols import ObjectiveEvaluation


def _eval_family_amp_grad(family, x: torch.Tensor, col_scales: torch.Tensor) -> torch.Tensor:
    """Differentiable [B, K] scaled amplitudes exp(-col_scales) * psi_a(x)."""
    amp_fn = getattr(family, "amplitude", None)
    if amp_fn is not None:
        return amp_fn(x, log_scale=col_scales)
    logs = family(x)
    lr = logs.real
    is_node = lr.isneginf()
    if torch.is_grad_enabled() and logs.requires_grad and bool(is_node.any()):
        raise ValueError(
            "differentiation at a wavefunction node requires model.amplitude(x, log_scale=...)"
        )
    safe_r = torch.where(is_node, torch.zeros_like(lr), lr)
    shift = safe_r.detach()
    if logs.is_complex():
        safe_i = torch.where(is_node, torch.zeros_like(logs.imag), logs.imag)
        unit = torch.complex(safe_r - shift, safe_i).exp()
    else:
        unit = (safe_r - shift).exp()
    unit = torch.where(is_node, torch.zeros_like(unit), unit)
    return scale_amplitude(unit, shift - col_scales[None, :])


def _global_col_peaks(
    family, x: torch.Tensor, chunk_size: int, parallel: SampleParallel
) -> torch.Tensor:
    k = int(getattr(family, "n_states", 1))
    device = x.device

    def _local_col_peaks() -> torch.Tensor:
        if len(x) == 0:
            return torch.full((k,), -torch.inf, dtype=torch.float64, device=device)
        peaks = []
        for batch in x.split(chunk_size):
            lr = family(batch).real.to(torch.float64)
            if bool(torch.isnan(lr).any()) or bool(torch.isposinf(lr).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) log-amplitude encountered during column peak scaling"
                )
            peaks.append(lr.amax(dim=0))
        return torch.stack(peaks, dim=0).amax(dim=0).clone()

    local = before_collective(_local_col_peaks)
    global_p = parallel.max_(local)
    return torch.where(global_p.isfinite(), global_p, torch.zeros_like(global_p))


class NES:
    """Natural Excited States joint multi-state objective: E_NES = Tr(S^{-1} H).

    - In FullSum (``ExactSum``), enumerates ONLY the physical basis D x K (never D^K)
      and builds the exact joint subspace tangent T_mu = (I - P_sub) d_mu Psi S^{-1/2}
      without materializing D x D projectors.
    - In Monte Carlo (``NESMetropolis``), supports both the pure determinant Born path
      (when non-nodal support holds) and the general node-safe guided amplitude path
      with exact cofactor/row-replacement determinant action and polynomial derivatives.
    - ``energy_reduction='sum'`` (default) minimizes Tr(S^{-1} H); ``'mean'`` divides
      objective, force, and metric consistently by K (matching Grassmann normalization).
    """

    def __init__(
        self,
        *,
        energy_reduction: Literal["sum", "mean"] = "sum",
        rank_tol: float = 1e-12,
    ):
        if energy_reduction not in ("sum", "mean"):
            raise ValueError("NES energy_reduction must be 'sum' or 'mean'")
        self.energy_reduction = energy_reduction
        self.rank_tol = float(rank_tol)

    def _reduction_factor(self, k: int) -> float:
        return 1.0 if self.energy_reduction == "sum" else 1.0 / float(k)

    def evaluate(self, H, state, *, need_tangent: bool = False) -> ObjectiveEvaluation:
        """Evaluate NES objective, joint force, and optional joint Grassmann/wedge metric."""
        if getattr(state.sampling, "is_exact_sum", False):
            return self._evaluate_fullsum(H, state, need_tangent=need_tangent)
        return self._evaluate_mc(H, state, need_tangent=need_tangent)

    def _evaluate_fullsum(self, H, state, *, need_tangent: bool) -> ObjectiveEvaluation:
        family = state.model
        k = int(getattr(family, "n_states", 1))
        parallel: SampleParallel = state.parallel
        chunk_size = state.chunk_size
        layout = RealParameterLayout(family)
        scale_factor = self._reduction_factor(k)

        batch, _ = state.draw_physical_batch(family)
        x = batch.configurations
        device = x.device

        with torch.no_grad():
            col_scales = _global_col_peaks(family, x, chunk_size, parallel)

            def _local_fullsum_fwd():
                psi_parts = [
                    _eval_family_amp_grad(family, sub, col_scales) for sub in x.split(chunk_size)
                ]
                psi_loc = (
                    torch.cat(psi_parts, dim=0)
                    if psi_parts
                    else torch.empty((0, k), dtype=torch.complex128, device=device)
                )
                h_loc = apply_operator(
                    H,
                    family,
                    x,
                    log_scale=col_scales,
                    chunk_size=chunk_size,
                    execution=state.execution,
                    method="exact",
                )
                return psi_loc, h_loc

            psi_det, h_psi = before_collective(_local_fullsum_fwd)
            work_dtype = (
                torch.complex128 if (psi_det.is_complex() or h_psi.is_complex()) else torch.float64
            )
            if parallel.group is not None:
                is_c = bool(
                    parallel.max_(
                        torch.tensor(
                            int(len(x) > 0 and work_dtype.is_complex),
                            device=device,
                            dtype=torch.int64,
                        )
                    ).item()
                )
                work_dtype = torch.complex128 if is_c else torch.float64
            psi_det = psi_det.to(work_dtype)
            h_psi = h_psi.to(work_dtype)

            S = parallel.sum_(psi_det.mH @ psi_det)
            H_sub = parallel.sum_(psi_det.mH @ h_psi)
            S_herm = 0.5 * (S + S.mH)
            gram_eigs, U = torch.linalg.eigh(S_herm)
            max_e = float(gram_eigs[-1].item())
            min_e = float(gram_eigs[0].item())
            if max_e <= 0 or min_e <= self.rank_tol * max_e:
                raise NumericalValueError(
                    f"NES FullSum overlap Gram matrix S is singular or rank-deficient "
                    f"(min_eig={min_e:.3e}, max_eig={max_e:.3e})"
                )
            S_inv = U @ (U.mH * gram_eigs.reciprocal()[:, None])
            S_inv_sqrt = U @ (U.mH * gram_eigs.rsqrt()[:, None])
            M = S_inv @ H_sub  # S^{-1} H_sub
            trace_val = M.diagonal().sum()
            energy_real = trace_val.real
            energy_imag = (
                trace_val.imag if trace_val.is_complex() else torch.zeros_like(energy_real)
            )
            loss = energy_real * scale_factor

            # P_sub v = Psi solve(S, Psi^H v) -- NEVER forms D x D matrix!
            # R_H = (I - P_sub) (H Psi) S^{-1/2} = (H Psi - Psi M) S^{-1/2}
            # V_src = R_H S^{-1/2} = (H Psi - Psi M) S^{-1}
            resid_h = h_psi - psi_det @ M
            R_H = resid_h @ S_inv_sqrt
            V_src = resid_h @ S_inv

        def _local_force() -> torch.Tensor:
            if layout.n_parameters == 0 or len(x) == 0:
                return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
            acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
            for start in range(0, len(x), chunk_size):
                sub_x = x[start : start + chunk_size]
                sub_v = V_src[start : start + len(sub_x)]
                psi_c = _eval_family_amp_grad(family, sub_x, col_scales)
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

            def _apply_proj_perp(mat: torch.Tensor) -> torch.Tensor:
                # (I - P_sub) mat = mat - Psi @ (S_inv @ (Psi^H mat))
                local_proj = (
                    psi_det.mH @ mat
                    if len(x) > 0
                    else torch.zeros((k, mat.shape[1]), dtype=work_dtype, device=device)
                )
                proj = parallel.sum_(local_proj)
                return mat - psi_det @ (S_inv @ proj)

            def _jvp_fn(vec: torch.Tensor) -> torch.Tensor:
                def _local_jvp():
                    if len(x) == 0:
                        return torch.empty((0, k), dtype=work_dtype, device=device)
                    dpsi_out = torch.empty((len(x), k), dtype=work_dtype, device=device)
                    for start in range(0, len(x), chunk_size):
                        stop = min(len(x), start + chunk_size)
                        sub_x = x[start:stop]
                        dpsi = parameter_jvp_functional(
                            lambda m, sx=sub_x: _eval_family_amp_grad(m, sx, col_scales),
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
                        sub_x = x[start : start + chunk_size]
                        sub_c = cot_all[start : start + len(sub_x)]
                        psi_c = _eval_family_amp_grad(family, sub_x, col_scales)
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
                            torch.empty(
                                (0, layout.n_parameters), dtype=torch.float64, device=device
                            ),
                            torch.zeros(
                                (k, k * layout.n_parameters), dtype=work_dtype, device=device
                            ),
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
                        sub_x = x[start:stop]
                        j_sub = parameter_jacobian_rows(
                            lambda bx: _eval_family_amp_grad(family, bx, col_scales),
                            sub_x,
                            layout,
                            chunk_size=mb,
                            functional_eval=lambda m, sx: _eval_family_amp_grad(m, sx, col_scales),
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
                    j_perp = (j_mat - psi_det[start:stop] @ coeff).reshape(
                        mb, k, layout.n_parameters
                    )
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
                design_construction_peak_bytes=design_peak_fs,
            )

        diag: dict[str, Any] = {
            "route": "B_nes",
            "mode": "fullsum",
            "energy_reduction": self.energy_reduction,
            "n_states": k,
            "energy_sum_real": float(energy_real.item()),
            "energy_sum_imag": float(energy_imag.item()),
            "gram_eigenvalues": gram_eigs.tolist(),
            "gram_condition": float((max_e / min_e)),
        }
        return ObjectiveEvaluation(
            loss=loss.detach(),
            physical_energy=(energy_real * scale_factor).detach(),
            energy_imag=(energy_imag * scale_factor).detach(),
            force=force.detach(),
            layout=layout,
            tangent=tangent,
            target=target_vec,
            measure=batch,
            diagnostics=diag,
            revision=layout.version_signature(),
        )

    def _evaluate_mc(self, H, state, *, need_tangent: bool) -> ObjectiveEvaluation:
        family = state.model
        k = int(getattr(family, "n_states", 1))
        parallel: SampleParallel = state.parallel
        chunk_size = state.chunk_size
        layout = RealParameterLayout(family)
        scale_factor = self._reduction_factor(k)

        batch = state.draw_tuple_batch()
        x_tuples = batch.configurations  # [B, K, L]
        b, k_batch, n_sites = x_tuples.shape
        if k_batch != k:
            raise ValueError(f"TupleBatch has K={k_batch}, expected model n_states={k}")
        device = x_tuples.device
        weights = batch.normalized_weights(parallel)
        log_u = batch.log_measure.to(dtype=torch.float64, device=device)
        flat_x = x_tuples.reshape(b * k, n_sites)
        sampling_mode = getattr(state.sampling, "mode", "guided")

        with torch.no_grad():
            col_scales = _global_col_peaks(family, flat_x, chunk_size, parallel)
            col_scale_sum = col_scales.sum()

            # Evaluate Phi [B, K, K] and raw multi-column action B_{ia} inside before_collective
            def _local_mc_fwd_action():
                phi_parts = [
                    _eval_family_amp_grad(family, sub, col_scales)
                    for sub in flat_x.split(chunk_size)
                ]
                phi_loc = (
                    torch.cat(phi_parts, dim=0)
                    if phi_parts
                    else torch.empty((0, k), dtype=torch.complex128, device=device)
                )
                act_loc = apply_operator(
                    H,
                    family,
                    flat_x,
                    log_scale=col_scales,
                    chunk_size=chunk_size,
                    execution=state.execution,
                    method=state.action_method,
                    threshold=state.action_threshold,
                    n_draws=state.action_draws,
                    generator=state.estimator_rng,
                )
                return phi_loc, act_loc

            phi_flat, act_flat = before_collective(_local_mc_fwd_action)
            work_dtype = (
                torch.complex128
                if (phi_flat.is_complex() or act_flat.is_complex())
                else torch.float64
            )
            if parallel.group is not None:
                is_c = bool(
                    parallel.max_(
                        torch.tensor(
                            int(b > 0 and work_dtype.is_complex), device=device, dtype=torch.int64
                        )
                    ).item()
                )
                work_dtype = torch.complex128 if is_c else torch.float64
            Phi_det = phi_flat.to(work_dtype).reshape(b, k, k)
            B_det = act_flat.to(work_dtype).reshape(b, k, k)

        if sampling_mode == "born":
            return self._mc_pure_born(
                family,
                x_tuples,
                flat_x,
                Phi_det,
                B_det,
                col_scales,
                weights,
                batch,
                layout,
                parallel,
                chunk_size,
                scale_factor,
                work_dtype,
                need_tangent,
            )

        return self._mc_guided_amplitude(
            family,
            x_tuples,
            flat_x,
            Phi_det,
            B_det,
            col_scales,
            col_scale_sum,
            log_u,
            weights,
            batch,
            layout,
            parallel,
            chunk_size,
            scale_factor,
            work_dtype,
            sampling_mode,
            need_tangent,
        )

    def _mc_pure_born(
        self,
        family,
        x_tuples: torch.Tensor,
        flat_x: torch.Tensor,
        Phi_det: torch.Tensor,
        B_det: torch.Tensor,
        col_scales: torch.Tensor,
        weights: torch.Tensor,
        batch,
        layout: RealParameterLayout,
        parallel: SampleParallel,
        chunk_size: int,
        scale_factor: float,
        work_dtype: torch.dtype,
        need_tangent: bool,
    ) -> ObjectiveEvaluation:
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
                lu, pivots, info = torch.linalg.lu_factor_ex(Phi_det)
                if bool((info != 0).any()):
                    raise NumericalValueError(
                        "NES pure Born mode encountered a singular Phi matrix; "
                        "use mode='guided' for node-safe cofactor evaluation"
                    )
                L_loc_i = torch.linalg.lu_solve(lu, pivots, B_det)
                eye = torch.eye(k, dtype=work_dtype, device=device).expand(b, k, k)
                # Phi^{-1}: shape [B, K, K] where (Phi^{-1})_{a, i} satisfies Tr(Phi^{-1} dPhi) = sum_{i,a} (Phi^{-1})_{a,i} dPhi_{i,a}
                Phi_inv_i = torch.linalg.lu_solve(lu, pivots, eye)
                eps_loc_i = L_loc_i.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B]
                return L_loc_i, Phi_inv_i, eps_loc_i

            L_loc, Phi_inv, eps_loc = before_collective(_factor_and_solve)

            E_mean = parallel.sum_((weights * eps_loc).sum())
            delta_eps = eps_loc - E_mean
            energy_real = E_mean.real
            energy_imag = E_mean.imag if E_mean.is_complex() else torch.zeros_like(energy_real)
            loss = energy_real * scale_factor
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
                phi_c = _eval_family_amp_grad(family, sub_x, col_scales)
                acc.add_(parameter_vjp_from_output(phi_c, layout, sub_mat_cot))
            return acc

        force = parallel.sum_(
            before_collective(_local_vjp, (2.0 * scale_factor) * weights * delta_eps)
        )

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
                        dphi = (
                            parameter_jvp_functional(
                                lambda m, sx=sub_x: _eval_family_amp_grad(m, sx, col_scales),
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
                + chunk_born * layout.n_parameters * (16 if is_c_born else 8)
                + layout.n_parameters * (16 if is_c_born else 8)
            )

            def _design_fn() -> torch.Tensor:
                def _local_fill_born():
                    if b == 0:
                        return (
                            torch.empty(
                                (0, layout.n_parameters), dtype=torch.float64, device=device
                            ),
                            torch.zeros(layout.n_parameters, dtype=work_dtype, device=device),
                        )
                    out = torch.empty(
                        (design_rows_born, layout.n_parameters), dtype=torch.float64, device=device
                    )
                    local_mean = torch.zeros(layout.n_parameters, dtype=work_dtype, device=device)
                    for start in range(0, b, tup_chunk):
                        stop = min(b, start + tup_chunk)
                        sub_x = x_tuples[start:stop].reshape((stop - start) * k, n_sites)
                        sub_inv_t = Phi_inv[start:stop].transpose(-1, -2).detach()
                        phi_c = _eval_family_amp_grad(family, sub_x, col_scales).reshape(
                            stop - start, k, k
                        )
                        surr = (sub_inv_t * phi_c.to(work_dtype)).sum(dim=(-1, -2))
                        jac_c = torch.zeros(
                            (stop - start, layout.n_parameters), dtype=work_dtype, device=device
                        )
                        if surr.requires_grad and layout.parameters:
                            for idx in range(stop - start):
                                if is_c_born:
                                    gr = torch.autograd.grad(
                                        surr[idx].real,
                                        layout.parameters,
                                        retain_graph=True,
                                        allow_unused=True,
                                    )
                                    gi = torch.autograd.grad(
                                        surr[idx].imag,
                                        layout.parameters,
                                        retain_graph=(idx < stop - start - 1),
                                        allow_unused=True,
                                    )
                                    rr = torch.cat(
                                        [
                                            g.detach().reshape(-1).to(torch.float64)
                                            if g is not None
                                            else torch.zeros(
                                                p.numel(), dtype=torch.float64, device=p.device
                                            )
                                            for g, p in zip(gr, layout.parameters, strict=True)
                                        ]
                                    )
                                    ri = torch.cat(
                                        [
                                            g.detach().reshape(-1).to(torch.float64)
                                            if g is not None
                                            else torch.zeros(
                                                p.numel(), dtype=torch.float64, device=p.device
                                            )
                                            for g, p in zip(gi, layout.parameters, strict=True)
                                        ]
                                    )
                                    jac_c[idx] = torch.complex(rr, ri)
                                else:
                                    gr = torch.autograd.grad(
                                        surr[idx],
                                        layout.parameters,
                                        retain_graph=(idx < stop - start - 1),
                                        allow_unused=True,
                                    )
                                    jac_c[idx] = torch.cat(
                                        [
                                            g.detach().reshape(-1).to(torch.float64)
                                            if g is not None
                                            else torch.zeros(
                                                p.numel(), dtype=torch.float64, device=p.device
                                            )
                                            for g, p in zip(gr, layout.parameters, strict=True)
                                        ]
                                    )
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

            tangent = AmplitudeTangentOperator(
                layout=layout,
                parallel=parallel,
                device=device,
                jvp_fn=_jvp_fn,
                adjoint_fn=_adjoint_fn,
                design_fn=_design_fn,
                metric_scale=scale_factor,
                design_rows_local=design_rows_born,
                design_construction_peak_bytes=design_peak_born,
            )

        # Optional direct NES mean matrix <Phi^{-1} B> = S^{-1} H diagnostic (retaining complex eigenvalues!)
        L_mean = parallel.sum_((weights[:, None, None] * L_loc).sum(dim=0))
        nes_direct_eigs = (
            torch.linalg.eigvals(L_mean) if k > 0 else torch.empty(0, dtype=torch.complex128)
        )
        diag = {
            "route": "B_nes",
            "mode": "born",
            "energy_reduction": self.energy_reduction,
            "n_states": k,
            "n_tuples_local": b,
            "energy_sum_real": float(energy_real.item()),
            "energy_sum_imag": float(energy_imag.item()),
            "nes_direct_eigenvalues_real": nes_direct_eigs.real.tolist(),
            "nes_direct_eigenvalues_imag": nes_direct_eigs.imag.tolist(),
        }
        return ObjectiveEvaluation(
            loss=loss.detach(),
            physical_energy=(energy_real * scale_factor).detach(),
            energy_imag=(energy_imag * scale_factor).detach(),
            force=force.detach(),
            layout=layout,
            tangent=tangent,
            target=target_vec,
            measure=batch,
            diagnostics=diag,
            revision=layout.version_signature(),
        )

    def _mc_guided_amplitude(
        self,
        family,
        x_tuples: torch.Tensor,
        flat_x: torch.Tensor,
        Phi_det: torch.Tensor,
        B_det: torch.Tensor,
        col_scales: torch.Tensor,
        col_scale_sum: torch.Tensor,
        log_u: torch.Tensor,
        weights: torch.Tensor,
        batch,
        layout: RealParameterLayout,
        parallel: SampleParallel,
        chunk_size: int,
        scale_factor: float,
        work_dtype: torch.dtype,
        sampling_mode: str,
        need_tangent: bool,
    ) -> ObjectiveEvaluation:
        """General node-safe guided amplitude NES path: z = Omega / sqrt(u), k = H_ext Omega / sqrt(u)."""
        b, k, n_sites = x_tuples.shape
        device = x_tuples.device
        # shift_u = 0.5 * log_u - sum_a col_scales[a], so exp(-shift_u) * det(Phi_scaled) = det(Phi) / sqrt(u)
        shift_u = 0.5 * log_u - col_scale_sum

        with torch.no_grad():

            def _local_guided_det():
                if b > 0:
                    omega_scaled = node_safe_det(Phi_det)
                    h_omega_scaled, diag_d = det_action(Phi_det, B_det, return_diagnostics=True)
                    z_loc = scale_amplitude(omega_scaled, -shift_u).to(work_dtype)
                    k_loc = scale_amplitude(h_omega_scaled, -shift_u).to(work_dtype)
                    return z_loc, k_loc, diag_d
                return (
                    torch.empty(0, dtype=work_dtype, device=device),
                    torch.empty(0, dtype=work_dtype, device=device),
                    {"n_singular_fallback": 0, "n_zero_det": 0},
                )

            z_det, k_det, act_diag = before_collective(_local_guided_det)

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
            # Project out floating-point drift along z_det
            z_dot_v = parallel.sum_((weights * z_det.conj() * source).sum())
            source = source - (z_dot_v / N) * z_det

        tup_chunk = max(1, chunk_size // max(1, k))

        def _eval_z_chunk(
            model_obj, sub_tuples: torch.Tensor, sub_shift: torch.Tensor
        ) -> torch.Tensor:
            mb = len(sub_tuples)
            phi_c = _eval_family_amp_grad(
                model_obj, sub_tuples.reshape(mb * k, n_sites), col_scales
            ).reshape(mb, k, k)
            om = node_safe_det(phi_c)
            return scale_amplitude(om, -sub_shift)

        def _local_vjp_z(cot_all: torch.Tensor) -> torch.Tensor:
            if layout.n_parameters == 0 or b == 0:
                return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
            acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
            for start in range(0, b, tup_chunk):
                stop = min(b, start + tup_chunk)
                z_c = _eval_z_chunk(family, x_tuples[start:stop], shift_u[start:stop])
                acc.add_(parameter_vjp_from_output(z_c, layout, cot_all[start:stop]))
            return acc

        force = parallel.sum_(
            before_collective(_local_vjp_z, (2.0 * scale_factor) * weights * source)
        )

        tangent = None
        target_vec = None
        if need_tangent:
            inv_sqrt_N = N.rsqrt()
            sqrt_w = weights.sqrt()
            rt_scale = scale_factor**0.5
            euclid_res = (2.0 * rt_scale) * (sqrt_w * N.sqrt()) * source
            target_vec = realify_residual(euclid_res)

            def _jvp_fn(vec: torch.Tensor) -> torch.Tensor:
                def _local_jvp_g():
                    if b == 0:
                        return (
                            torch.empty(0, dtype=work_dtype, device=device),
                            torch.zeros((), dtype=work_dtype, device=device),
                        )
                    dz_out = torch.empty(b, dtype=work_dtype, device=device)
                    for start in range(0, b, tup_chunk):
                        stop = min(b, start + tup_chunk)
                        sub_t = x_tuples[start:stop]
                        sub_sh = shift_u[start:stop]
                        dz_c = parameter_jvp_functional(
                            lambda m, st=sub_t, sh=sub_sh: _eval_z_chunk(m, st, sh),
                            layout,
                            vec,
                        )
                        dz_out[start:stop] = dz_c.to(work_dtype)
                    return dz_out, (weights * z_det.conj() * dz_out).sum()

                dz, local_a = before_collective(_local_jvp_g)
                alpha = parallel.sum_(local_a) / N
                if b == 0:
                    return dz
                return sqrt_w * (dz - z_det * alpha) * inv_sqrt_N

            def _adjoint_fn(res: torch.Tensor) -> torch.Tensor:
                res_c = res.to(work_dtype)
                local_p = (
                    (sqrt_w * z_det.conj() * res_c).sum()
                    if b > 0
                    else torch.zeros((), dtype=work_dtype, device=device)
                )
                proj = parallel.sum_(local_p) / N
                cot_all = (sqrt_w * res_c - weights * z_det * proj) * inv_sqrt_N
                return parallel.sum_(before_collective(_local_vjp_z, cot_all))

            is_c_g = work_dtype.is_complex
            design_rows_g = (2 * b) if is_c_g else b
            chunk_g = min(max(1, tup_chunk), max(1, b)) if b > 0 else 0
            design_peak_g = (
                design_rows_g * layout.n_parameters * 8
                + chunk_g * layout.n_parameters * (16 if is_c_g else 8)
                + layout.n_parameters * (16 if is_c_g else 8)
            )

            def _design_fn() -> torch.Tensor:
                def _local_fill_g():
                    if b == 0:
                        return (
                            torch.empty(
                                (0, layout.n_parameters), dtype=torch.float64, device=device
                            ),
                            torch.zeros(layout.n_parameters, dtype=work_dtype, device=device),
                        )
                    out = torch.empty(
                        (design_rows_g, layout.n_parameters), dtype=torch.float64, device=device
                    )
                    local_ov = torch.zeros(layout.n_parameters, dtype=work_dtype, device=device)
                    for start in range(0, b, tup_chunk):
                        stop = min(b, start + tup_chunk)
                        sub_t = x_tuples[start:stop]
                        sub_sh = shift_u[start:stop]
                        j_raw = parameter_jacobian_rows(
                            lambda bt: node_safe_det(
                                _eval_family_amp_grad(
                                    family, bt.reshape(len(bt) * k, n_sites), col_scales
                                ).reshape(len(bt), k, k)
                            ),
                            sub_t,
                            layout,
                            chunk_size=len(sub_t),
                            functional_eval=lambda m, st: node_safe_det(
                                _eval_family_amp_grad(
                                    m, st.reshape(k, n_sites), col_scales
                                ).reshape(1, k, k)
                            ),
                        )
                        j_c = scale_amplitude(j_raw.to(work_dtype), -sub_sh[:, None])
                        if is_c_g:
                            out[start:stop] = j_c.real.to(torch.float64)
                            out[b + start : b + stop] = j_c.imag.to(torch.float64)
                        else:
                            out[start:stop] = j_c.to(torch.float64)
                        wz_sub = (weights[start:stop] * z_det[start:stop].conj())[:, None]
                        local_ov.add_((wz_sub * j_c).sum(dim=0))
                    return out, local_ov

                out, local_ov = before_collective(_local_fill_g)
                ov = parallel.sum_(local_ov) / N
                if b == 0:
                    return out
                scale_row = (sqrt_w * inv_sqrt_N).to(torch.float64)
                if is_c_g:
                    ov_r = ov.real.to(torch.float64)
                    ov_i = ov.imag.to(torch.float64)
                    for start in range(0, b, tup_chunk):
                        stop = min(b, start + tup_chunk)
                        zr = z_det[start:stop].real.to(torch.float64)[:, None]
                        zi = z_det[start:stop].imag.to(torch.float64)[:, None]
                        sc = scale_row[start:stop, None]
                        out[start:stop].sub_(zr * ov_r[None, :] - zi * ov_i[None, :]).mul_(sc)
                        out[b + start : b + stop].sub_(
                            zr * ov_i[None, :] + zi * ov_r[None, :]
                        ).mul_(sc)
                else:
                    ov_r = ov.to(torch.float64)
                    for start in range(0, b, tup_chunk):
                        stop = min(b, start + tup_chunk)
                        zr = z_det[start:stop].to(torch.float64)[:, None]
                        sc = scale_row[start:stop, None]
                        out[start:stop].sub_(zr * ov_r[None, :]).mul_(sc)
                return out

            tangent = AmplitudeTangentOperator(
                layout=layout,
                parallel=parallel,
                device=device,
                jvp_fn=_jvp_fn,
                adjoint_fn=_adjoint_fn,
                design_fn=_design_fn,
                metric_scale=scale_factor,
                design_rows_local=design_rows_g,
                design_construction_peak_bytes=design_peak_g,
            )

        diag = {
            "route": "B_nes",
            "mode": sampling_mode,
            "energy_reduction": self.energy_reduction,
            "n_states": k,
            "n_tuples_local": b,
            "state_norm": float(N.item()),
            "energy_sum_real": float(energy_real.item()),
            "energy_sum_imag": float(energy_imag.item()),
            "n_singular_fallback": act_diag["n_singular_fallback"],
            "n_zero_det": act_diag["n_zero_det"],
        }
        return ObjectiveEvaluation(
            loss=loss.detach(),
            physical_energy=(energy_real * scale_factor).detach(),
            energy_imag=(energy_imag * scale_factor).detach(),
            force=force.detach(),
            layout=layout,
            tangent=tangent,
            target=target_vec,
            measure=batch,
            diagnostics=diag,
            revision=layout.version_signature(),
        )
