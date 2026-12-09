"""Route A: normalized overlap penalty, sequential deflation, and subspace projector penalty."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, Sequence

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch._wavefunction import scale_amplitude, wavefunction_values
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
    realify_residual,
)
from nqs_torch.local_energy._action import apply_operator

from ._protocols import ObjectiveEvaluation


def _eval_single_amp_grad(model, x: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
    """Differentiable exp(-log_scale) * psi(x) [B] for a single state (state 0 of family)."""
    is_multi = hasattr(model, "n_states")
    amp_fn = getattr(model, "amplitude", None)
    if amp_fn is not None:
        val = amp_fn(x, log_scale=log_scale)
        return val[:, 0] if is_multi else val
    logs = model(x)[:, 0] if is_multi else wavefunction_values(model, x)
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
    return scale_amplitude(unit, shift - log_scale)


def _eval_ref_amp_frozen(
    ref, x: torch.Tensor, log_scale: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Evaluate frozen reference amplitude exp(-log_scale) * phi(x) [B] in FP64/complex128."""
    if hasattr(ref, "verify_immutable"):
        ref.verify_immutable()
    n = len(x)
    if n == 0:
        return torch.empty(0, dtype=torch.complex128, device=x.device)
    parts = []
    amp_fn = getattr(ref, "amplitude", None)
    for start in range(0, n, chunk_size):
        batch = x[start : start + chunk_size]
        sc = log_scale[start : start + len(batch)] if log_scale.ndim else log_scale
        if amp_fn is not None:
            sc_t = (
                sc.to(device=batch.device, dtype=torch.float64)
                if isinstance(sc, torch.Tensor)
                else torch.as_tensor(sc, dtype=torch.float64, device=batch.device)
            )
            if sc_t.ndim > 0:
                fin = torch.isfinite(sc_t)
                base = sc_t[fin].amax() if bool(fin.any()) else sc_t.new_zeros(())
                val = scale_amplitude(amp_fn(batch, log_scale=base), base - sc_t)
            else:
                val = amp_fn(batch, log_scale=sc_t)
        else:
            logs = wavefunction_values(ref, batch)
            lr = logs.real.to(torch.float64)
            is_n = lr.isneginf()
            sr = torch.where(is_n, torch.zeros_like(lr), lr)
            if logs.is_complex():
                si = torch.where(is_n, torch.zeros_like(logs.imag), logs.imag).to(torch.float64)
                u = torch.polar(torch.where(is_n, torch.zeros_like(sr), torch.ones_like(sr)), si)
            else:
                u = torch.where(is_n, torch.zeros_like(sr), torch.ones_like(sr))
            val = scale_amplitude(u, sr - sc)
        parts.append(val.to(torch.complex128 if val.is_complex() else torch.float64))
    dt = parts[0].dtype
    for p in parts[1:]:
        dt = torch.promote_types(dt, p.dtype)
    return torch.cat([p.to(dt) for p in parts], dim=0)


def _global_peak_log_abs(
    module, x: torch.Tensor, chunk_size: int, parallel: SampleParallel, *, col0: bool = False
) -> torch.Tensor:
    device = x.device

    def _local_peak_log_abs() -> torch.Tensor:
        if len(x) == 0:
            return torch.tensor(-torch.inf, dtype=torch.float64, device=device)
        peaks = []
        for batch in x.split(chunk_size):
            raw = module(batch)
            vals = raw[:, 0] if (col0 and raw.ndim == 2) else raw
            lr = vals.real.to(torch.float64)
            if bool(torch.isnan(lr).any()) or bool(torch.isposinf(lr).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) log-amplitude encountered during peak scaling"
                )
            peaks.append(lr.max())
        return torch.stack(peaks).max().clone()

    local = before_collective(_local_peak_log_abs)
    global_p = parallel.max_(local)
    return global_p if torch.isfinite(global_p) else torch.zeros_like(global_p)


@dataclass
class AdaptiveBetaSchedule:
    """Explicit, checkpointable adaptive penalty multiplier schedule (separate from fixed beta).

    Never mutates beta from single-batch noise: accumulates overlap diagnostics over
    ``window`` steps and only increases beta up to ``max_beta`` when the rolling mean
    overlap exceeds ``overlap_threshold``.
    """

    initial_beta: float
    overlap_threshold: float = 0.05
    growth_factor: float = 1.5
    max_beta: float = 100.0
    window: int = 20
    _current_beta: float | None = None
    _history: list[float] | None = None
    _updates: int = 0

    def __post_init__(self):
        if not isfinite(self.initial_beta) or self.initial_beta <= 0:
            raise ValueError("initial_beta must be finite and positive")
        if not isfinite(self.max_beta) or self.max_beta < self.initial_beta:
            raise ValueError("max_beta must be >= initial_beta")
        if self.growth_factor <= 1.0 or self.window < 1 or self.overlap_threshold <= 0:
            raise ValueError("invalid AdaptiveBetaSchedule parameters")
        self._current_beta = float(self.initial_beta)
        self._history = []

    @property
    def current_beta(self) -> float:
        assert self._current_beta is not None
        return self._current_beta

    def observe(self, max_overlap: float) -> float:
        assert self._history is not None and self._current_beta is not None
        self._history.append(float(max_overlap))
        if len(self._history) >= self.window:
            avg = sum(self._history) / len(self._history)
            self._history.clear()
            if avg > self.overlap_threshold:
                self._current_beta = min(self.max_beta, self._current_beta * self.growth_factor)
                self._updates += 1
        return self._current_beta

    def state_dict(self) -> dict[str, Any]:
        return {
            "initial_beta": self.initial_beta,
            "overlap_threshold": self.overlap_threshold,
            "growth_factor": self.growth_factor,
            "max_beta": self.max_beta,
            "window": self.window,
            "current_beta": self.current_beta,
            "history": list(self._history or []),
            "updates": self._updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._current_beta = float(state["current_beta"])
        self._history = [float(v) for v in state["history"]]
        self._updates = int(state["updates"])


class OverlapPenalty:
    """Route A objective: L_k = <psi|H|psi>/N + sum_{j<k} beta_j |<phi_j|psi>|^2 / (N_j N).

    Supports both ``mode='state_sum'`` (per-reference normalized overlap penalties with
    explicit energy-unit multipliers ``beta``) and ``mode='subspace_projector'``
    (basis-invariant projector penalty Phi_low S_low^{-1} Phi_low^H with a single scalar
    ``beta``). These two modes are explicit options and are never silently interchanged.
    """

    def __init__(
        self,
        *,
        references: Sequence[torch.nn.Module] = (),
        beta: float | Sequence[float] = 1.0,
        mode: Literal["state_sum", "subspace_projector"] = "state_sum",
        beta_schedule: AdaptiveBetaSchedule | None = None,
        rank_tol: float = 1e-10,
    ):
        if mode not in ("state_sum", "subspace_projector"):
            raise ValueError("OverlapPenalty mode must be 'state_sum' or 'subspace_projector'")
        self.references = tuple(references)
        self.mode = mode
        self.beta_schedule = beta_schedule
        self.rank_tol = float(rank_tol)
        self._beta_raw = beta
        self._validate_beta()

    def _validate_beta(self) -> None:
        n_ref = len(self.references)
        if self.mode == "subspace_projector":
            if isinstance(self._beta_raw, Sequence) and not isinstance(
                self._beta_raw, (str, bytes)
            ):
                raise ValueError("subspace_projector mode expects a single scalar beta")
            val = float(self._beta_raw)
            if not isfinite(val) or val < 0:
                raise ValueError("beta must be finite and nonnegative (energy units)")
            self._beta_tuple = (val,)
            return
        if isinstance(self._beta_raw, Sequence) and not isinstance(self._beta_raw, (str, bytes)):
            vals = tuple(float(b) for b in self._beta_raw)
            if len(vals) != n_ref:
                raise ValueError(
                    f"expected {n_ref} beta values for {n_ref} references, got {len(vals)}"
                )
        else:
            val = float(self._beta_raw)
            vals = (val,) * n_ref
        if any(not isfinite(b) or b < 0 for b in vals):
            raise ValueError("all beta multipliers must be finite and nonnegative (energy units)")
        self._beta_tuple = vals

    def active_betas(self, device: torch.device) -> torch.Tensor:
        if self.beta_schedule is not None:
            b = self.beta_schedule.current_beta
            count = 1 if self.mode == "subspace_projector" else len(self.references)
            return torch.full((count,), b, dtype=torch.float64, device=device)
        return torch.tensor(self._beta_tuple, dtype=torch.float64, device=device)

    def _verify_references_disjoint(self, live_model: torch.nn.Module) -> None:
        live_ptrs = {
            t.untyped_storage().data_ptr()
            for t in (*live_model.parameters(), *live_model.buffers())
            if t.numel() > 0
        }
        for idx, ref in enumerate(self.references):
            if hasattr(ref, "verify_immutable"):
                ref.verify_immutable()
            if ref.training or any(p.requires_grad for p in ref.parameters()):
                raise ValueError(
                    f"reference state {idx} is not frozen (requires_grad=True or training=True); "
                    "freeze references with state.freeze(...) or FrozenState(...)"
                )
            ref_ptrs = {
                t.untyped_storage().data_ptr()
                for t in (*ref.parameters(), *ref.buffers())
                if t.numel() > 0
            }
            shares = (
                ref.shares_storage_with(live_model)
                if hasattr(ref, "shares_storage_with")
                else bool(live_ptrs & ref_ptrs)
            )
            if shares or bool(live_ptrs & ref_ptrs):
                raise ValueError(
                    f"reference state {idx} shares mutable storage with the live trainable model; "
                    "freeze references with state.freeze(...) or model.clone_frozen(...)"
                )

    def evaluate(self, H, state, *, need_tangent: bool = False) -> ObjectiveEvaluation:
        """Evaluate Route A objective, exact complex amplitude force, and optional metric tangent."""
        model = state.model
        if int(getattr(model, "n_states", 1)) != 1:
            raise ValueError(
                f"OverlapPenalty optimizes a single active state (n_states=1), got n_states={model.n_states}"
            )
        self._verify_references_disjoint(model)
        parallel: SampleParallel = state.parallel
        chunk_size = state.chunk_size
        layout = RealParameterLayout(model)

        # Draw physical batch under common measure q(x) = u(x) / Z_u (including current + references!)
        sampling_components = [
            model.state_view(0) if hasattr(model, "state_view") else model,
            *self.references,
        ]
        batch, is_exact = state.draw_physical_batch(sampling_components)
        x = batch.configurations
        weights = batch.normalized_weights(parallel)
        log_u = batch.log_measure.to(dtype=torch.float64, device=x.device)
        device = x.device

        # Frozen per-state balance scales (detached; cancels identically in all physical ratios)
        with torch.no_grad():
            s_psi = _global_peak_log_abs(model, x, chunk_size, parallel, col0=True)
            total_scale_psi = 0.5 * log_u + s_psi

            # Evaluate f_detached [B] and h = exp(-s_psi) (H psi) / sqrt(u) [B] inside before_collective
            def _local_forward_and_action():
                f_parts = []
                for start in range(0, len(x), chunk_size):
                    sub_x = x[start : start + chunk_size]
                    sub_s = total_scale_psi[start : start + len(sub_x)]
                    f_parts.append(_eval_single_amp_grad(model, sub_x, sub_s))
                f_loc = (
                    torch.cat(f_parts, dim=0)
                    if f_parts
                    else torch.empty(0, dtype=torch.complex128, device=device)
                )
                f_loc = f_loc.to(torch.complex128 if f_loc.is_complex() else torch.float64)
                single_view = model.state_view(0) if hasattr(model, "state_view") else model
                h_loc = apply_operator(
                    H,
                    single_view,
                    x,
                    log_scale=total_scale_psi,
                    chunk_size=chunk_size,
                    execution=state.execution,
                    method=state.action_method,
                    threshold=state.action_threshold,
                    n_draws=state.action_draws,
                    generator=state.estimator_rng,
                )
                return f_loc, h_loc

            f_det, h_raw = before_collective(_local_forward_and_action)
            work_dtype = (
                torch.complex128 if (f_det.is_complex() or h_raw.is_complex()) else torch.float64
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
            f_det = f_det.to(work_dtype)
            h_det = h_raw.to(work_dtype)

            # Evaluate frozen reference states f_ref [B, J] under the EXACT SAME frozen u(x)
            n_ref = len(self.references)
            if n_ref > 0:
                ref_cols = []
                for ref in self.references:
                    s_j = _global_peak_log_abs(ref, x, chunk_size, parallel, col0=False)
                    ref_col = before_collective(
                        lambda _ref=ref, _s=s_j: _eval_ref_amp_frozen(
                            _ref, x, 0.5 * log_u + _s, chunk_size
                        )
                    )
                    ref_cols.append(ref_col)
                ref_dtype = work_dtype
                for col in ref_cols:
                    if len(x) > 0:
                        ref_dtype = torch.promote_types(ref_dtype, col.dtype)
                if parallel.group is not None:
                    is_c = bool(
                        parallel.max_(
                            torch.tensor(
                                int(ref_dtype.is_complex), device=device, dtype=torch.int64
                            )
                        ).item()
                    )
                    work_dtype = torch.complex128 if is_c else torch.float64
                else:
                    work_dtype = torch.complex128 if ref_dtype.is_complex else torch.float64
                f_det = f_det.to(work_dtype)
                h_det = h_det.to(work_dtype)
                f_ref = torch.stack([col.to(work_dtype) for col in ref_cols], dim=1)
            else:
                f_ref = torch.empty((len(x), 0), dtype=work_dtype, device=device)

            # Global common-measure statistics
            N = parallel.sum_((weights * f_det.abs().square()).sum()).real
            if not torch.isfinite(N) or N <= 0:
                raise NumericalValueError(
                    f"OverlapPenalty encountered invalid state norm N={float(N.item()):.3e}"
                )
            Ec = parallel.sum_((weights * f_det.conj() * h_det).sum()) / N
            energy_real = Ec.real
            energy_imag = Ec.imag if Ec.is_complex() else torch.zeros_like(energy_real)

            # Energy gradient source: (h - Ec * f) / N  (retains complex Ec!)
            source = (h_det - Ec * f_det) / N

            betas = self.active_betas(device)
            overlaps_sq = torch.empty(n_ref, dtype=torch.float64, device=device)
            ref_gram_eigs: list[float] = []
            ref_pairwise_max_overlap = 0.0
            penalty_total = torch.zeros((), dtype=torch.float64, device=device)

            if n_ref > 0:
                # Reference-to-reference Gram matrix S_low [J, J] for diagnostics & projector mode
                wf_ref = weights[:, None] * f_ref
                S_low = parallel.sum_(wf_ref.mH @ f_ref)
                Nj = S_low.diagonal().real
                if not bool((Nj > 0).all()) or not bool(torch.isfinite(Nj).all()):
                    raise NumericalValueError(
                        "reference state has nonpositive norm under common measure"
                    )
                s_vec = parallel.sum_(
                    (wf_ref.conj() * f_det[:, None]).sum(dim=0)
                )  # s_j = <f_j* f>_q
                overlaps_sq = (s_vec.abs().square() / (Nj * N)).real

                if n_ref > 1:
                    inv_rt = Nj.rsqrt()
                    norm_s_low = S_low * (inv_rt[:, None] * inv_rt[None, :])
                    off = norm_s_low - torch.diag(norm_s_low.diagonal())
                    ref_pairwise_max_overlap = float(off.abs().max().item())

                S_low_herm = 0.5 * (S_low + S_low.mH)
                gram_eigs = torch.linalg.eigvalsh(S_low_herm).real
                ref_gram_eigs = gram_eigs.tolist()

                if self.mode == "state_sum":
                    # v_pen = sum_j beta_j [ s_j f_j / (N_j N) - p_j f / N ]
                    # Note: s_j is NOT conjugated!
                    penalty_total = (betas * overlaps_sq).sum()
                    pen_term = (
                        betas[None, :]
                        * (
                            f_ref * (s_vec / (Nj * N))[None, :]
                            - f_det[:, None] * (overlaps_sq / N)[None, :]
                        )
                    ).sum(dim=1)
                    source = source + pen_term
                else:
                    # Basis-invariant SubspaceProjectorPenalty: P_sub = s^H S_low^{-1} s / N
                    max_e = float(gram_eigs[-1].item())
                    min_e = float(gram_eigs[0].item())
                    if max_e <= 0 or min_e <= self.rank_tol * max_e:
                        raise ValueError(
                            f"SubspaceProjectorPenalty reference Gram matrix is rank-deficient "
                            f"(eigenvalues={ref_gram_eigs}); cannot silently drop lower roots"
                        )
                    c_vec = torch.linalg.solve(S_low_herm, s_vec)
                    p_sub = (s_vec.conj() * c_vec).sum().real / N
                    beta_scalar = betas[0]
                    penalty_total = beta_scalar * p_sub
                    proj_f = f_ref @ c_vec
                    source = source + beta_scalar * (proj_f / N - (p_sub / N) * f_det)

            # Project out any tiny floating-point component parallel to f so <f* v>_q == 0
            f_dot_v = parallel.sum_((weights * f_det.conj() * source).sum())
            source = source - (f_dot_v / N) * f_det
            loss = energy_real + penalty_total

        # Compute exact real-coordinate gradient g = 2 Re <(df)* v>_q via chunked VJP through f ONLY
        def _local_force() -> torch.Tensor:
            if layout.n_parameters == 0 or len(x) == 0:
                return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
            accum = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
            for start in range(0, len(x), chunk_size):
                sub_x = x[start : start + chunk_size]
                sub_s = total_scale_psi[start : start + len(sub_x)]
                sub_w = weights[start : start + len(sub_x)]
                sub_v = source[start : start + len(sub_x)]
                f_chunk = _eval_single_amp_grad(model, sub_x, sub_s)
                # PyTorch autograd cotangent c gives Re(c^* df) = Re((df)^* c).
                # We want 2 Re(w (df)^* v), so cotangent = 2 * w * v.
                cot = 2.0 * sub_w * sub_v
                accum.add_(parameter_vjp_from_output(f_chunk, layout, cot))
            return accum

        force = parallel.sum_(before_collective(_local_force))

        tangent = None
        target_vec = None
        if need_tangent:
            inv_sqrt_N = N.rsqrt()
            sqrt_w = weights.sqrt()
            # Euclidean target r_i = 2 * sqrt(w_i * N) * v_i so Re(A_tilde^H r) == g
            euclid_res = 2.0 * (sqrt_w * N.sqrt()) * source
            target_vec = realify_residual(euclid_res)

            def _jvp_fn(vec: torch.Tensor) -> torch.Tensor:
                def _local_jvp():
                    if len(x) == 0:
                        return (
                            torch.empty(0, dtype=work_dtype, device=device),
                            torch.zeros((), dtype=work_dtype, device=device),
                        )
                    df_out = torch.empty(len(x), dtype=work_dtype, device=device)
                    for start in range(0, len(x), chunk_size):
                        stop = min(len(x), start + chunk_size)
                        sub_x = x[start:stop]
                        sub_s = total_scale_psi[start:stop]
                        df_c = parameter_jvp_functional(
                            lambda m, sx=sub_x, ss=sub_s: _eval_single_amp_grad(m, sx, ss),
                            layout,
                            vec,
                        )
                        df_out[start:stop] = df_c.to(work_dtype)
                    return df_out, (weights * f_det.conj() * df_out).sum()

                df, local_dot = before_collective(_local_jvp)
                alpha = parallel.sum_(local_dot) / N
                if len(x) == 0:
                    return df
                return sqrt_w * (df - f_det * alpha) * inv_sqrt_N

            def _adjoint_fn(res: torch.Tensor) -> torch.Tensor:
                res_c = res.to(work_dtype)
                local_proj = (
                    (sqrt_w * f_det.conj() * res_c).sum()
                    if len(x) > 0
                    else torch.zeros((), dtype=work_dtype, device=device)
                )
                proj = parallel.sum_(local_proj) / N
                cot_all = (sqrt_w * res_c - weights * f_det * proj) * inv_sqrt_N

                def _local_adj():
                    if layout.n_parameters == 0 or len(x) == 0:
                        return torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
                    acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=device)
                    for start in range(0, len(x), chunk_size):
                        sub_x = x[start : start + chunk_size]
                        sub_s = total_scale_psi[start : start + len(sub_x)]
                        sub_c = cot_all[start : start + len(sub_x)]
                        f_chunk = _eval_single_amp_grad(model, sub_x, sub_s)
                        acc.add_(parameter_vjp_from_output(f_chunk, layout, sub_c))
                    return acc

                return parallel.sum_(before_collective(_local_adj))

            n_b = len(x)
            is_c_work = work_dtype.is_complex
            design_rows = (2 * n_b) if is_c_work else n_b
            chunk_eff = min(max(1, chunk_size), max(1, n_b)) if n_b > 0 else 0
            design_peak = (
                design_rows * layout.n_parameters * 8
                + chunk_eff * layout.n_parameters * (16 if is_c_work else 8)
                + layout.n_parameters * (16 if is_c_work else 8)
            )

            def _design_fn() -> torch.Tensor:
                def _local_fill():
                    if n_b == 0:
                        return (
                            torch.empty(
                                (0, layout.n_parameters), dtype=torch.float64, device=device
                            ),
                            torch.zeros(layout.n_parameters, dtype=work_dtype, device=device),
                        )
                    out = torch.empty(
                        (design_rows, layout.n_parameters), dtype=torch.float64, device=device
                    )
                    local_ov = torch.zeros(layout.n_parameters, dtype=work_dtype, device=device)
                    for start in range(0, n_b, chunk_size):
                        stop = min(n_b, start + chunk_size)
                        sub_x = x[start:stop]
                        sub_lu = log_u[start:stop]
                        j_raw = parameter_jacobian_rows(
                            lambda bx: _eval_single_amp_grad(model, bx, s_psi),
                            sub_x,
                            layout,
                            chunk_size=len(sub_x),
                            functional_eval=lambda m, sx: _eval_single_amp_grad(m, sx, s_psi),
                        )
                        j_c = scale_amplitude(j_raw.to(work_dtype), -0.5 * sub_lu[:, None])
                        if is_c_work:
                            out[start:stop] = j_c.real.to(torch.float64)
                            out[n_b + start : n_b + stop] = j_c.imag.to(torch.float64)
                        else:
                            out[start:stop] = j_c.to(torch.float64)
                        wf_sub = (weights[start:stop] * f_det[start:stop].conj())[:, None]
                        local_ov.add_((wf_sub * j_c).sum(dim=0))
                    return out, local_ov

                out, local_ov = before_collective(_local_fill)
                overlap_j = parallel.sum_(local_ov) / N
                if n_b == 0:
                    return out
                scale_row = (sqrt_w * inv_sqrt_N).to(torch.float64)
                if is_c_work:
                    ov_r = overlap_j.real.to(torch.float64)
                    ov_i = overlap_j.imag.to(torch.float64)
                    for start in range(0, n_b, chunk_size):
                        stop = min(n_b, start + chunk_size)
                        fr = f_det[start:stop].real.to(torch.float64)[:, None]
                        fi = f_det[start:stop].imag.to(torch.float64)[:, None]
                        sc = scale_row[start:stop, None]
                        out[start:stop].sub_(fr * ov_r[None, :] - fi * ov_i[None, :]).mul_(sc)
                        out[n_b + start : n_b + stop].sub_(
                            fr * ov_i[None, :] + fi * ov_r[None, :]
                        ).mul_(sc)
                else:
                    ov_r = overlap_j.to(torch.float64)
                    for start in range(0, n_b, chunk_size):
                        stop = min(n_b, start + chunk_size)
                        fr = f_det[start:stop].to(torch.float64)[:, None]
                        sc = scale_row[start:stop, None]
                        out[start:stop].sub_(fr * ov_r[None, :]).mul_(sc)
                return out

            tangent = AmplitudeTangentOperator(
                layout=layout,
                parallel=parallel,
                device=device,
                jvp_fn=_jvp_fn,
                adjoint_fn=_adjoint_fn,
                design_fn=_design_fn,
                metric_scale=1.0,
                design_rows_local=design_rows,
                design_construction_peak_bytes=design_peak,
            )

        if self.beta_schedule is not None and n_ref > 0:
            self.beta_schedule.observe(float(overlaps_sq.max().item()))

        diag = {
            "route": "A_overlap_penalty",
            "mode": self.mode,
            "is_exact_sum": is_exact,
            "n_references": n_ref,
            "betas": betas.tolist(),
            "overlaps_sq": overlaps_sq.tolist(),
            "penalty_total": float(penalty_total.item()),
            "state_norm": float(N.item()),
            "energy_real": float(energy_real.item()),
            "energy_imag": float(energy_imag.item()),
            "ref_gram_eigenvalues": ref_gram_eigs,
            "ref_pairwise_max_overlap": ref_pairwise_max_overlap,
        }
        return ObjectiveEvaluation(
            loss=loss.detach(),
            physical_energy=energy_real.detach(),
            energy_imag=energy_imag.detach(),
            force=force.detach(),
            layout=layout,
            tangent=tangent,
            target=target_vec,
            measure=batch,
            diagnostics=diag,
            revision=layout.version_signature(),
        )


def SubspaceProjectorPenalty(
    *,
    references: Sequence[torch.nn.Module] = (),
    beta: float = 1.0,
    beta_schedule: AdaptiveBetaSchedule | None = None,
    rank_tol: float = 1e-10,
) -> OverlapPenalty:
    """Explicit basis-invariant subspace projector penalty Phi_low S_low^{-1} Phi_low^H."""
    return OverlapPenalty(
        references=references,
        beta=beta,
        mode="subspace_projector",
        beta_schedule=beta_schedule,
        rank_tol=rank_tol,
    )
