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
    if len(x) == 0:
        local = torch.full((k,), -torch.inf, dtype=torch.float64, device=device)
    else:
        peaks = []
        for batch in x.split(chunk_size):
            peaks.append(family(batch).real.to(torch.float64).amax(dim=0))
        local = torch.stack(peaks, dim=0).amax(dim=0)
    global_p = parallel.max_(local.clone())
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
            psi_parts = [
                _eval_family_amp_grad(family, sub, col_scales) for sub in x.split(chunk_size)
            ]
            psi_det = (
                torch.cat(psi_parts, dim=0)
                if psi_parts
                else torch.empty((0, k), dtype=torch.complex128, device=device)
            )
            h_psi = apply_operator(
                H,
                family,
                x,
                log_scale=col_scales,
                chunk_size=chunk_size,
                execution=state.execution,
                method="exact",
            )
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
                if len(x) == 0:
                    dPsi = torch.empty((0, k), dtype=work_dtype, device=device)
                else:
                    parts = []
                    for start in range(0, len(x), chunk_size):
                        sub_x = x[start : start + chunk_size]
                        dpsi = parameter_jvp_functional(
                            lambda m, sx=sub_x: _eval_family_amp_grad(m, sx, col_scales),
                            layout,
                            vec,
                        )
                        parts.append(dpsi.to(work_dtype))
                    dPsi = torch.cat(parts, dim=0)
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

            def _design_fn() -> torch.Tensor:
                if len(x) == 0:
                    local_proj = torch.zeros(
                        (k, k * layout.n_parameters), dtype=work_dtype, device=device
                    )
                    parallel.sum_(local_proj)
                    return torch.empty((0, layout.n_parameters), dtype=torch.float64, device=device)
                # Build [D_local * K, P] Jacobian of Psi, apply (I - P_sub) (...) S^{-1/2}, then realify
                J_flat = parameter_jacobian_rows(
                    lambda bx: _eval_family_amp_grad(family, bx, col_scales),
                    x,
                    layout,
                    chunk_size=chunk_size,
                    functional_eval=lambda m, sx: _eval_family_amp_grad(m, sx, col_scales),
                ).to(work_dtype)
                # Reshape to [D_local, K, P]
                J = J_flat.reshape(len(x), k, layout.n_parameters)
                # Project out subspace: Psi^H J -> [K, K, P] via einsum
                # Flatten (K, P) for fast GEMM: [K, D_local] @ [D_local, K*P] -> [K, K*P]
                J_mat = J.reshape(len(x), k * layout.n_parameters)
                proj = parallel.sum_(psi_det.mH @ J_mat)  # [K, K*P]
                J_perp = (J_mat - psi_det @ (S_inv @ proj)).reshape(len(x), k, layout.n_parameters)
                # Multiply right K-axis by S_inv_sqrt: T[d, a, p] = sum_b J_perp[d, b, p] S_inv_sqrt[b, a]
                T = torch.einsum("dbp,ba->dap", J_perp, S_inv_sqrt).reshape(
                    len(x) * k, layout.n_parameters
                )
                if work_dtype.is_complex:
                    return torch.cat((T.real.to(torch.float64), T.imag.to(torch.float64)), dim=0)
                return T.to(torch.float64)

            tangent = AmplitudeTangentOperator(
                layout=layout,
                parallel=parallel,
                device=device,
                jvp_fn=_jvp_fn,
                adjoint_fn=_adjoint_fn,
                design_fn=_design_fn,
                metric_scale=scale_factor,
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

            # Evaluate Phi [B, K, K] (row=configuration replica i, col=state a)
            phi_parts = [
                _eval_family_amp_grad(family, sub, col_scales) for sub in flat_x.split(chunk_size)
            ]
            phi_flat = (
                torch.cat(phi_parts, dim=0)
                if phi_parts
                else torch.empty((0, k), dtype=torch.complex128, device=device)
            )
            # Raw multi-column action B_{ia} = exp(-col_scales[a]) (H psi_a)(x_i)
            act_flat = apply_operator(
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
                if b == 0:
                    ov = torch.empty(0, dtype=work_dtype, device=device)
                    local_m = torch.zeros((), dtype=work_dtype, device=device)
                else:
                    ov_parts = []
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
                        ov_parts.append(
                            (Phi_inv[start:stop].transpose(-1, -2) * dphi).sum(dim=(-1, -2))
                        )
                    ov = torch.cat(ov_parts, dim=0)
                    local_m = (weights * ov).sum()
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

            def _design_fn() -> torch.Tensor:
                if b == 0:
                    parallel.sum_(torch.zeros(layout.n_parameters, dtype=work_dtype, device=device))
                    return torch.empty((0, layout.n_parameters), dtype=torch.float64, device=device)
                rows = []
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
                            if work_dtype.is_complex:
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
                    rows.append(jac_c)
                O_mat = torch.cat(rows, dim=0)
                mean_O = parallel.sum_((weights[:, None] * O_mat).sum(dim=0))
                A_tilde = (O_mat - mean_O[None, :]) * sqrt_w[:, None]
                if work_dtype.is_complex:
                    return torch.cat(
                        (A_tilde.real.to(torch.float64), A_tilde.imag.to(torch.float64)), dim=0
                    )
                return A_tilde.to(torch.float64)

            tangent = AmplitudeTangentOperator(
                layout=layout,
                parallel=parallel,
                device=device,
                jvp_fn=_jvp_fn,
                adjoint_fn=_adjoint_fn,
                design_fn=_design_fn,
                metric_scale=scale_factor,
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
            if b > 0:
                omega_scaled = node_safe_det(Phi_det)
                h_omega_scaled, act_diag = det_action(Phi_det, B_det, return_diagnostics=True)
                z_det = scale_amplitude(omega_scaled, -shift_u).to(work_dtype)
                k_det = scale_amplitude(h_omega_scaled, -shift_u).to(work_dtype)
            else:
                z_det = torch.empty(0, dtype=work_dtype, device=device)
                k_det = torch.empty(0, dtype=work_dtype, device=device)
                act_diag = {"n_singular_fallback": 0, "n_zero_det": 0}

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
                if b == 0:
                    dz = torch.empty(0, dtype=work_dtype, device=device)
                    local_a = torch.zeros((), dtype=work_dtype, device=device)
                else:
                    dz_parts = []
                    for start in range(0, b, tup_chunk):
                        stop = min(b, start + tup_chunk)
                        sub_t = x_tuples[start:stop]
                        sub_sh = shift_u[start:stop]
                        dz_c = parameter_jvp_functional(
                            lambda m, st=sub_t, sh=sub_sh: _eval_z_chunk(m, st, sh),
                            layout,
                            vec,
                        )
                        dz_parts.append(dz_c.to(work_dtype))
                    dz = torch.cat(dz_parts, dim=0)
                    local_a = (weights * z_det.conj() * dz).sum()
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

            def _design_fn() -> torch.Tensor:
                if b == 0:
                    parallel.sum_(torch.zeros(layout.n_parameters, dtype=work_dtype, device=device))
                    return torch.empty((0, layout.n_parameters), dtype=torch.float64, device=device)
                jac_parts = []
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
                            _eval_family_amp_grad(m, st.reshape(k, n_sites), col_scales).reshape(
                                1, k, k
                            )
                        ),
                    )
                    j_c = scale_amplitude(j_raw.to(work_dtype), -sub_sh[:, None])
                    jac_parts.append(j_c)
                J = torch.cat(jac_parts, dim=0)
                ov = parallel.sum_((weights[:, None] * z_det.conj()[:, None] * J).sum(dim=0)) / N
                A_tilde = (J - z_det[:, None] * ov[None, :]) * (sqrt_w * inv_sqrt_N)[:, None]
                if work_dtype.is_complex:
                    return torch.cat(
                        (A_tilde.real.to(torch.float64), A_tilde.imag.to(torch.float64)), dim=0
                    )
                return A_tilde.to(torch.float64)

            tangent = AmplitudeTangentOperator(
                layout=layout,
                parallel=parallel,
                device=device,
                jvp_fn=_jvp_fn,
                adjoint_fn=_adjoint_fn,
                design_fn=_design_fn,
                metric_scale=scale_factor,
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
