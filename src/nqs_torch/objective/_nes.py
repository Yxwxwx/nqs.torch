"""Natural Excited States with exact sums, determinant Born sampling or guided sampling."""

from __future__ import annotations

from contextlib import nullcontext
from math import isfinite, log
from numbers import Real
from typing import Any, Literal

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
    coordinated,
    coordination_scope,
    optional_collective,
)
from nqs_torch._wavefunction import (
    frozen_family,
    global_column_scales,
    scale_amplitude,
    scaled_family,
    scaled_wavefunction,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    det_and_action,
    node_safe_det,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
    realify_residual,
    scaled_det_and_action,
)
from nqs_torch.linalg import _ordered_eigensystem, repeated_rows
from nqs_torch.local_energy._action import (
    apply_operator,
    born_local_matrix,
    nes_operator_rows,
    shared_polar_rows,
    weight_nes_matrix,
)
from nqs_torch.memory import _inference_workspace
from nqs_torch.wavefunction import state_columns

from ._marginal import coalesce_subspace_rows, marginal_rows, subspace_gram
from ._protocols import ObjectiveEvaluation, _rank_tolerance


def _tuple_scale_slice(scales, key):
    return scales if scales.ndim == 1 else scales[key]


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


def _root_projector(matrix, weights, *, hermitian=False):
    """Return V diag(w) V^-1 without discarding complex eigenvectors."""
    if not bool(matrix.isfinite().all()):
        raise NumericalValueError("unresolved NES roots: nonfinite matrix")
    values, vectors, condition, residual = _ordered_eigensystem(matrix, hermitian=hermitian)
    w = values.real.new_tensor(weights)
    norm = matrix.norm().clamp_min(1)
    gaps = values.real.diff()
    if not bool((condition <= 1e8) & (residual <= 1e-9)):
        raise NumericalValueError("unresolved NES roots: ill-conditioned eigenbasis")
    if values.is_complex() and bool((values.imag.abs() > 1e-9 * norm).any()):
        raise NumericalValueError("unresolved NES roots: complex spectrum")
    if bool(((gaps <= 1e-10 * norm * condition) & (w.diff() != 0)).any()):
        raise NumericalValueError("unresolved NES roots: unequal weights across a degeneracy")
    projector = (
        (vectors * w) @ vectors.mH
        if hermitian
        else torch.linalg.solve(vectors, vectors * w, left=False)
    )
    if not matrix.is_complex():
        if projector.is_complex() and bool(
            (projector.imag.abs() > 1e-9 * projector.abs().clamp_min(1)).any()
        ):
            raise NumericalValueError("unresolved NES roots: nonreal projector")
        projector = projector.real
    return projector, {
        "root_energies": values.real.tolist(),
        "root_imag": values.imag.tolist() if values.is_complex() else [0.0] * len(values),
        "raw_trace": float(values.real.sum()),
        "root_status": "resolved",
        "gap": gaps.tolist(),
        "cond": float(condition),
        "residual": float(residual),
        "root_weights": list(weights),
        "nonincreasing_weights": bool((w.diff() <= 0).all()),
    }


def _restore_matrix(matrix, offsets):
    if offsets is None:
        return matrix
    restored = scale_amplitude(matrix, offsets[:, None, :] - offsets[:, :, None])
    if not bool(restored.isfinite().all()):
        raise NumericalValueError("NES root matrix exceeds common gauge range")
    return restored


class NES:
    """Natural Excited States joint multi-state objective: E_NES = Tr(S^{-1} H).

    - In FullSum (``ExactSum``), enumerates ONLY the physical basis D x K (never D^K)
      and builds the exact joint subspace tangent T_mu = (I - P_sub) d_mu Psi S^{-1/2}
      without materializing D x D projectors.
    - In Monte Carlo (``NESMetropolis``), supports both the pure determinant Born path
      (when non-nodal support holds) and the general node-safe guided amplitude path
      with exact cofactor/row-replacement determinant action and polynomial derivatives.
    - ``born_estimator="marginal"`` integrates the other replica rows using
      estimated leverage scores for determinant Born sampling. This is a
      ratio estimator with finite-sample bias. The overlap must be
      identifiable up to one global scale.
    - ``adaptive_draws=True`` redistributes systematic weak draws toward
      smaller physical rows for the marginal Born estimator.
    - ``root_weights`` gives positive weights in ascending physical energy order.
    - ``energy_reduction='sum'`` (default) sums weighted roots; ``'mean'`` divides
      objective, force, and metric consistently by K (matching Grassmann normalization).
    - ``coalesce_tuples=True`` evaluates repeated unweighted Born tuples once with their count.
      Semistochastic action then shares the stochastic draw across occurrences of a tuple.
    - ``coalesce_rows=True`` compresses repeated marginal derivatives after the action,
      preserving independent weak draws and the SR normal equations.
    """

    def __init__(
        self,
        *,
        energy_reduction: Literal["sum", "mean"] = "sum",
        rank_tol: float = 1e-12,
        coalesce_tuples: bool = False,
        coalesce_rows: bool = False,
        born_estimator: Literal["tuple", "marginal"] = "tuple",
        root_weights=None,
        adaptive_draws: bool = False,
    ):
        if energy_reduction not in ("sum", "mean"):
            raise ValueError("NES energy_reduction must be 'sum' or 'mean'")
        self.energy_reduction = energy_reduction
        self.rank_tol = _rank_tolerance(rank_tol)
        self.coalesce_tuples = coalesce_tuples
        if not isinstance(coalesce_rows, bool):
            raise TypeError("coalesce_rows must be a bool")
        self.coalesce_rows = coalesce_rows
        if born_estimator not in ("tuple", "marginal"):
            raise ValueError("born_estimator must be 'tuple' or 'marginal'")
        self.born_estimator = born_estimator
        if not isinstance(adaptive_draws, bool):
            raise TypeError("adaptive_draws must be a bool")
        if adaptive_draws and born_estimator != "marginal":
            raise ValueError("adaptive_draws requires marginal Born NES")
        self.adaptive_draws = adaptive_draws

        self.root_weights = None
        self._count = None
        if root_weights is not None:
            if isinstance(root_weights, torch.Tensor):
                if root_weights.ndim != 1:
                    raise ValueError("root_weights must be a vector")
                root_weights = root_weights.tolist()
            w = tuple(root_weights)
            if not w or any(
                isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v <= 0
                for v in w
            ):
                raise ValueError("root_weights must contain finite positive real numbers")
            self._count = len(w)
            if any(v != 1 for v in w):
                self.root_weights = tuple(map(float, w))

    def checkpoint_config(self):
        config: dict[str, object] = {}
        if self.born_estimator == "marginal":
            config["born_estimator"] = self.born_estimator
        if self.adaptive_draws:
            config["adaptive_draws"] = True
        if self.coalesce_rows:
            config["coalesce_rows"] = True
        if self.root_weights is not None:
            config["root_weights"] = list(self.root_weights)
        return config

    def _reduction_factor(self, k: int) -> float:
        if self._count is not None and self._count != k:
            raise ValueError("root_weights must have one entry per state")
        return 1.0 if self.energy_reduction == "sum" else 1.0 / float(k)

    def evaluate(
        self, H, state, *, need_tangent: bool = False, diagnostics: bool = True
    ) -> ObjectiveEvaluation:
        """Evaluate NES objective, joint force, and optional joint Grassmann/wedge metric."""
        if self.coalesce_rows and self.born_estimator != "marginal":
            raise ValueError("coalesce_rows requires marginal Born NES")
        scope = (
            coordination_scope(state.parallel, state.device)
            if state.parallel.group is not None and not coordinated()
            else nullcontext()
        )
        with scope:
            if getattr(state.sampling, "is_exact_sum", False):
                return self._evaluate_fullsum(H, state, need_tangent=need_tangent)
            return self._evaluate_mc(H, state, need_tangent=need_tangent, diagnostics=diagnostics)

    def _evaluate_fullsum(self, H, state, *, need_tangent: bool) -> ObjectiveEvaluation:
        family = state.model
        k = int(getattr(family, "n_states", 1))
        parallel: SampleParallel = state.parallel
        chunk_size = state.chunk_size
        layout = RealParameterLayout(family)
        self._reduction_factor(k)

        batch, _ = state.draw_physical_batch(family)
        x = batch.configurations
        device = x.device

        with torch.no_grad(), state.value_scope():
            col_scales, probe_logs = global_column_scales(family, x, chunk_size, parallel)

            def _local_fullsum_fwd():
                psi_loc = frozen_family(family, x, col_scales, chunk_size, probe_logs)
                with _inference_workspace(getattr(state, "_neighbor_workspace", None)):
                    h_loc = apply_operator(
                        H,
                        family,
                        x,
                        log_scale=col_scales[None, :],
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

        return self._subspace(
            family, layout, x, col_scales, psi_det, h_psi, parallel, chunk_size, batch, need_tangent
        )

    def _subspace(
        self,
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
        scale_factor = self._reduction_factor(k)
        physical_rows = len(x)
        with torch.no_grad():
            if self.coalesce_rows and (marginal is not None or direct):
                x, col_scales, psi_det, h_psi = before_collective(
                    coalesce_subspace_rows, x, col_scales, psi_det, h_psi
                )
            S = parallel.sum_(psi_det.mH @ psi_det)
            H_sub = parallel.sum_(psi_det.mH @ h_psi)
            S_herm = 0.5 * (S + S.mH)
            gram_eigs, U = torch.linalg.eigh(S_herm)
            max_e = float(gram_eigs[-1].item())
            min_e = float(gram_eigs[0].item())
            if max_e <= 0 or min_e <= self.rank_tol * max_e:
                raise NumericalValueError(
                    f"NES overlap Gram matrix S is singular or rank-deficient "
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
            if self.root_weights is None:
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
                projector, roots = _root_projector(whitened, self.root_weights, hermitian=True)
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
            gram, factored_force = subspace_gram(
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
                replicated_gram_fn=gram,
                design_construction_peak_bytes=design_peak_fs,
                residual_shape=(n_d, k),
                complex_residual=is_c_fs,
            )

        diag: dict[str, Any] = {
            "route": "B_nes",
            "mode": "direct_ar" if direct else "fullsum" if marginal is None else "born",
            "energy_reduction": self.energy_reduction,
            "n_states": k,
            "energy_sum_real": float(energy_real.item()),
            "energy_sum_imag": float(energy_imag.item()),
            "gram_eigenvalues": gram_eigs.tolist(),
            "gram_condition": float((max_e / min_e)),
        }
        if self.coalesce_rows:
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
        if roots:
            diag.update(roots, objective_value=float(loss))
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

    def _evaluate_mc(
        self, H, state, *, need_tangent: bool, diagnostics: bool
    ) -> ObjectiveEvaluation:
        family = state.model
        k = int(getattr(family, "n_states", 1))
        parallel: SampleParallel = state.parallel
        chunk_size = state.chunk_size
        layout = RealParameterLayout(family)
        scale_factor = self._reduction_factor(k)

        sampling_mode = getattr(state.sampling, "mode", "guided")
        if self.born_estimator == "marginal" and sampling_mode != "born":
            raise ValueError("marginal NES requires Born sampling")
        adapt = (
            self.adaptive_draws and state.action_method != "exact" and state.action_threshold > 0
        )
        if adapt and state.action_method != "systematic":
            raise ValueError("adaptive_draws requires systematic sampling for weak edges")
        raw_batch = state.draw_tuple_batch()
        batch = raw_batch
        if self.coalesce_tuples and sampling_mode == "born":
            batch = before_collective(
                lambda: raw_batch.coalesce() if raw_batch.weights is None else raw_batch
            )
        weights = batch.normalized_weights(parallel)

        def prepare_batch():
            if batch.n_states != k:
                raise ValueError(f"TupleBatch has K={batch.n_states}, expected model n_states={k}")
            if batch.weights is None and batch.counts is None:
                return batch.configurations, weights, batch.log_measure
            # Exclude zero-mass rows before scale probes and determinant evaluation.
            active = weights > 0
            return batch.configurations[active], weights[active], batch.log_measure[active]

        x_tuples, weights, log_u = before_collective(prepare_batch)
        b, _, n_sites = x_tuples.shape
        device = x_tuples.device
        log_u = log_u.to(torch.float64)
        flat_x = x_tuples.reshape(b * k, n_sites)
        with torch.no_grad(), state.value_scope():
            col_scales, probe_logs = global_column_scales(family, flat_x, chunk_size, parallel)
            col_scale_sum = col_scales.sum()

            # Evaluate Phi [B, K, K] and raw multi-column action B_{ia} inside before_collective
            def _local_mc_fwd_action(share):
                phi_loc = frozen_family(family, flat_x, col_scales, chunk_size, probe_logs)
                phi_loc, act_loc, row_offsets, col_offsets = nes_operator_rows(
                    H,
                    family,
                    flat_x,
                    phi_loc,
                    col_scales,
                    chunk_size,
                    execution=state.execution,
                    method=state.action_method,
                    adaptive_draws=adapt,
                    threshold=state.action_threshold,
                    n_draws=state.action_draws,
                    generator=state.estimator_rng,
                    neighbor_chunk_size=getattr(state, "_neighbor_chunk_size", None),
                    neighbor_workspace=getattr(state, "_neighbor_workspace", None),
                    neighbor_extra_bytes=getattr(state, "_neighbor_extra_bytes", 0),
                    share=share,
                )
                if row_offsets is None:
                    return phi_loc, act_loc, col_scales, col_scale_sum, None
                assert col_offsets is not None
                row_offsets = row_offsets.reshape(b, k)
                return (
                    phi_loc,
                    act_loc,
                    col_scales + row_offsets[:, :, None] + col_offsets[:, None, :],
                    col_scale_sum + row_offsets.sum(dim=1) + col_offsets.sum(dim=1),
                    col_offsets,
                )

            phi_flat, act_flat, tuple_scales, col_scale_sum, col_offsets = before_collective(
                shared_polar_rows, _local_mc_fwd_action, parallel, device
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

        if self.born_estimator == "marginal":
            phi, action, scales, info = marginal_rows(
                Phi_det, B_det, tuple_scales, col_offsets, weights, parallel
            )
            return self._subspace(
                family,
                layout,
                flat_x,
                scales,
                phi,
                action,
                parallel,
                chunk_size,
                raw_batch,
                need_tangent,
                marginal=info,
                factor_workspace=getattr(state, "_factor_workspace", 0),
                diagnostics=diagnostics,
            )

        if sampling_mode == "born":
            return self._mc_pure_born(
                family,
                x_tuples,
                Phi_det,
                B_det,
                tuple_scales,
                col_offsets,
                weights,
                raw_batch,
                layout,
                parallel,
                chunk_size,
                scale_factor,
                work_dtype,
                need_tangent,
                diagnostics,
            )

        return self._mc_guided_amplitude(
            family,
            x_tuples,
            Phi_det,
            B_det,
            tuple_scales,
            col_offsets,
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
        Phi_det: torch.Tensor,
        B_det: torch.Tensor,
        tuple_scales: torch.Tensor,
        col_offsets: torch.Tensor | None,
        weights: torch.Tensor,
        batch,
        layout: RealParameterLayout,
        parallel: SampleParallel,
        chunk_size: int,
        scale_factor: float,
        work_dtype: torch.dtype,
        need_tangent: bool,
        diagnostics: bool,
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
                L_loc_i, lu, pivots = born_local_matrix(Phi_det, B_det)
                eye = torch.eye(k, dtype=work_dtype, device=device).expand(b, k, k)
                # Phi^{-1}: shape [B, K, K] where (Phi^{-1})_{a, i} satisfies Tr(Phi^{-1} dPhi) = sum_{i,a} (Phi^{-1})_{a,i} dPhi_{i,a}
                Phi_inv_i = torch.linalg.lu_solve(lu, pivots, eye)
                eps_loc_i = L_loc_i.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B]
                return (
                    (
                        _restore_matrix(L_loc_i, col_offsets)
                        if self.root_weights is not None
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
            if self.root_weights is not None:
                assert weighted_local is not None
                mean_matrix = parallel.sum_((weights[:, None, None] * weighted_local).sum(0))
                projector, roots = _root_projector(mean_matrix, self.root_weights)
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
                        sub_scales = _tuple_scale_slice(tuple_scales, slice(start, stop))[
                            ..., columns
                        ]
                        sub_inv_t = Phi_inv[start:stop].transpose(-1, -2).detach()[..., columns]

                        def log_det_tangent(model, ids):
                            # Freeze inverse action and differentiate only Phi.
                            x = sub_t.index_select(0, ids)
                            scale = _tuple_scale_slice(sub_scales, ids)
                            rows = x.reshape(-1, n_sites)
                            if columns.start is None:
                                phi = scaled_family(model, rows, scale)
                            else:
                                column = (
                                    scale.reshape(()) if scale.numel() == 1 else scale.flatten()
                                )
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

            def _column_blocks():
                heads = state_columns(family)
                if heads is None or len(heads) != k:
                    return None
                parts = [RealParameterLayout(head) for head in heads]
                # Shared parameters must stay together because their state derivatives add.
                if tuple(id(p) for part in parts for p in part.parameters) != tuple(
                    id(p) for p in layout.parameters
                ):
                    return None
                return tuple(
                    (i, head, part)
                    for i, (head, part) in enumerate(zip(heads, parts, strict=True))
                    if part.n_parameters
                )

            blocks, _ = optional_collective(_column_blocks, parallel, device)
            blocks = blocks or ()

            def _design_blocks(max_columns=None):
                for i, head, parameters in blocks:
                    if max_columns is None or parameters.n_parameters <= max_columns:
                        parts = [parameters]
                    else:
                        parts = []
                        start = width = 0
                        for end, size in enumerate(parameters.sizes):
                            if width and width + size > max_columns:
                                parts.append(
                                    RealParameterLayout(
                                        head, parameter_names=parameters.names[start:end]
                                    )
                                )
                                start, width = end, 0
                            width += size
                        parts.append(
                            RealParameterLayout(head, parameter_names=parameters.names[start:])
                        )
                    for part in parts:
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
                design_construction_peak_bytes=design_peak_born,
                design_blocks_fn=_design_blocks if blocks else None,
                design_block_peak_bytes=(
                    (design_peak_born // layout.n_parameters) * block_columns
                    if block_columns
                    else None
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
            "energy_reduction": self.energy_reduction,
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
        if roots:
            diag.update(roots, objective_value=float(loss))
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
        Phi_det: torch.Tensor,
        B_det: torch.Tensor,
        tuple_scales: torch.Tensor,
        col_offsets: torch.Tensor | None,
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
        with torch.no_grad():

            def _local_guided_det():
                original = col_scale_sum - 0.5 * log_u
                multiplier, entry_boost = original, None
                range_scale = None
                if bool((multiplier > 0.5 * log(torch.finfo(torch.float64).max)).any()):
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
                        matrix_action=self.root_weights is not None,
                    )
                    z_loc = scale_amplitude(omega_scaled, multiplier).to(work_dtype)
                    matrix = None
                    if self.root_weights is not None:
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
            if self.root_weights is not None:
                assert local is not None
                mean_matrix = (
                    parallel.sum_(((weights * z_det.conj())[:, None, None] * local).sum(0)) / N
                )
                projector, roots = _root_projector(mean_matrix, self.root_weights)
                weighted_action = torch.einsum("ij,bji->b", projector, local)
                mean = (projector * mean_matrix.mT).sum()
                source = (weighted_action - mean * z_det) / N
                loss = mean.real * scale_factor
            # Project out floating-point drift along z_det
            z_dot_v = parallel.sum_((weights * z_det.conj() * source).sum())
            source = source - (z_dot_v / N) * z_det

        tup_chunk = max(1, chunk_size // max(1, k))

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
                        sub_scale = log_multiplier[start:stop]
                        sub_boost = None if boost is None else boost[start:stop]
                        gauges = _tuple_scale_slice(tuple_scales, slice(start, stop))
                        guarded = _range_slice(slice(start, stop))
                        dz_c = parameter_jvp_functional(
                            lambda m: _eval_z_chunk(
                                m, sub_t, sub_scale, sub_boost, gauges, guarded
                            ),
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
                                raise NumericalValueError(
                                    "NES guided directional derivative exceeds FP64 range"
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
                                    None
                                    if sub_boost is None
                                    else sub_boost.index_select(0, indices),
                                    None if guarded is None else guarded.index_select(0, indices),
                                )

                            j_raw = parameter_jacobian_rows(
                                lambda idx: eval_indices(family, idx),
                                torch.arange(len(sub_t), device=device),
                                layout,
                                chunk_size=len(sub_t),
                                functional_eval=eval_indices,
                            )
                        j_c = scale_amplitude(
                            j_raw.to(work_dtype), log_multiplier[start:stop, None]
                        )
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
                residual_shape=(b,),
                complex_residual=is_c_g,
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
            **act_diag,
        }
        if roots:
            diag.update(roots, objective_value=float(loss))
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
