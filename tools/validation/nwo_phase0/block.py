"""Per-head NWO trainer, same-reference Direct Ritz trainer, and native NES runner."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.driver._loop import apply_direction, finite_direction
from nqs_torch.estimator import (
    NWOBlock,
    NWOReference,
    estimate_nwo,
    solve_nwo_ritz_from_moments,
)
from nqs_torch.estimator._nwo import _panel_moments_for_batch
from nqs_torch.gradient._amplitude import FrozenSnapshot, RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_design_matrix,
    build_nwo_tangent_operator,
    eval_scaled_amplitudes,
    nwo_design_memory_bytes,
    realify_residual,
)
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES, NWO
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import (
    ExactSum,
    MeasureBatch,
    NESMetropolis,
)
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    UniformExcitationRule,
)
from nqs_torch.vqs import MultiState

from .common import (
    atomic_torch_save,
    explicit_solver_budget_bytes,
    largest_divisor_at_most,
    model_parameter_digest,
    stream_seed,
    verify_disjoint_parameters,
)
from .panels import draw_neutral_panels


def _verify_primal_solve(
    design: torch.Tensor,
    target: torch.Tensor,
    force: torch.Tensor,
    direction: torch.Tensor,
    ridge: float,
    *,
    rtol: float = 1e-6,
    near_zero_atol: float = 1e-10,
) -> tuple[torch.Tensor, float]:
    """Check ||(X^T X + lam I) d - g||; fallback to direct FP64 dual Cholesky if exceeded."""
    d = direction.to(torch.float64)
    g = force.to(torch.float64)
    g_norm = float(torch.linalg.vector_norm(g).item())

    def _rel_res(vec: torch.Tensor) -> tuple[float, float]:
        r = design.T @ (design @ vec) + ridge * vec - g
        abs_r = float(torch.linalg.vector_norm(r).item())
        return abs_r, abs_r / max(g_norm, 1e-12)

    abs_err, rel_err = _rel_res(d)
    bad = (abs_err > near_zero_atol) if g_norm <= near_zero_atol else (rel_err > rtol)
    if bad:
        # Direct FP64 dual solve: d = X^T (X X^T + lam I)^{-1} y
        gram = design @ design.T
        gram.diagonal().add_(ridge)
        dual = torch.linalg.solve(gram, target.to(torch.float64))
        d = design.T @ dual
        abs_err, rel_err = _rel_res(d)
        still_bad = (abs_err > near_zero_atol) if g_norm <= near_zero_atol else (rel_err > rtol)
        if still_bad:
            raise RuntimeError(
                f"MinSR primal verification failed: abs={abs_err:.3e}, rel={rel_err:.3e}, "
                f"g_norm={g_norm:.3e}"
            )
    return d, rel_err


def _match_refreshed_columns(
    u_old: torch.Tensor,
    u_new: torch.Tensor,
    *,
    min_singular: float = 1e-4,
    min_overlap_abs: float = 1e-3,
) -> tuple[torch.Tensor, list[int], float, float, bool, str]:
    """Match new U' = D_P columns to previous U by max-weight normalized |u_old^H u_new|^2."""
    m = u_old.shape[1]
    sv = torch.linalg.svdvals(u_new)
    min_sv = float(sv[-1].item())
    if not np.isfinite(min_sv) or min_sv < float(min_singular):
        return u_new, list(range(m)), min_sv, 0.0, False, f"min_singular_{min_sv:.3e}"

    old_n = u_old / torch.linalg.vector_norm(u_old, dim=0, keepdim=True).clamp(min=1e-30)
    new_n = u_new / torch.linalg.vector_norm(u_new, dim=0, keepdim=True).clamp(min=1e-30)
    ov = (old_n.mH @ new_n).detach().cpu().numpy()  # [m, m]
    score = np.abs(ov) ** 2
    row_ind, col_ind = linear_sum_assignment(-score)
    perm = [int(c) for _, c in sorted(zip(row_ind, col_ind, strict=True))]
    min_ov = min(float(abs(ov[i, perm[i]])) for i in range(m))
    if min_ov < float(min_overlap_abs):
        return u_new, perm, min_sv, min_ov, False, f"min_overlap_{min_ov:.3e}"

    matched = u_new[:, perm].clone()
    for i in range(m):
        dot = ov[i, perm[i]]
        if abs(dot) > 0:
            if matched.is_complex():
                phase = dot / abs(dot)
                matched[:, i] = matched[:, i] * complex(phase).conjugate()
            elif float(np.real(dot)) < 0.0:
                matched[:, i] = -matched[:, i]
    return matched, perm, min_sv, min_ov, True, "ok"


def _compute_bounded_step_scale(
    *,
    lr: float,
    d_norm: float,
    xd_norm: float,
    z_norm: float,
    pilot_z_norm: float,
    max_param_step: float = 1.2,
    max_rel_tangent_step: float = 0.33,
) -> tuple[float, dict[str, Any]]:
    """Compute eta_eff = min(lr, 1.2/||d||, 0.33 * ||sqrt(w) Z||_F / ||X d||)."""
    eta = float(lr)
    clipped_by = "lr"
    pilot_floor_used = False

    if d_norm > 0.0:
        cap_p = float(max_param_step) / d_norm
        if cap_p < eta:
            eta = cap_p
            clipped_by = "param_step"

    if xd_norm > 0.0:
        eff_z = z_norm
        if eff_z <= 1e-14:
            eff_z = max(float(pilot_z_norm), 1e-14)
            pilot_floor_used = True
        cap_t = float(max_rel_tangent_step) * eff_z / xd_norm
        if cap_t < eta:
            eta = cap_t
            clipped_by = "tangent_step"

    return eta, {
        "eta_eff": eta,
        "clipped_by": clipped_by,
        "d_norm": d_norm,
        "xd_norm": xd_norm,
        "z_norm": z_norm,
        "pilot_floor_used": pilot_floor_used,
    }


def _validate_finite_model_and_optimizer(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> None:
    for name, p in model.named_parameters():
        if not bool(torch.isfinite(p).all().item()):
            raise RuntimeError(f"nonfinite parameter after update: {name}")
    for name, buf in model.named_buffers():
        if buf.is_floating_point() or buf.is_complex():
            if not bool(torch.isfinite(buf).all().item()):
                raise RuntimeError(f"nonfinite buffer after update: {name}")
    for st in optimizer.state.values():
        if isinstance(st, dict):
            for v in st.values():
                if isinstance(v, torch.Tensor) and (v.is_floating_point() or v.is_complex()):
                    if not bool(torch.isfinite(v).all().item()):
                        raise RuntimeError("nonfinite optimizer state after update")


def readout_nes_ab_panels(
    H,
    ref: NWOReference,
    states: StateCollection,
    *,
    n_roots: int,
    panels_a: Sequence[MeasureBatch],
    panels_b: Sequence[MeasureBatch],
    rank_tol: float = 1e-10,
    confidence: float = 0.95,
    execution: str = "auto",
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Independent A/B readout of native NES m-column subspace on identical neutral panels."""
    from scipy import stats as scipy_stats

    from nqs_torch.estimator._nwo import (
        _evaluate_fixed_coefficients,
        solve_raw_nonhermitian_diagnostic,
    )

    na, nb = len(panels_a), len(panels_b)
    if na < 2 or nb < 2:
        raise ValueError("separate A/B jackknife requires at least 2 panels in both A and B")

    # For consistent column scaling across all A & B panels, determine one frozen shift on panels_a[0].
    with torch.no_grad():
        x0 = panels_a[0].configurations
        logs0 = states(x0)
        global_shifts = logs0.real.max(dim=0).values.detach()

    def _nes_moments_fixed_shift(
        batch: MeasureBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        x = batch.configurations
        w = (-batch.log_measure.to(torch.float64)).exp()
        with torch.no_grad():
            op = OneHop.build(H, x, w, execution=execution)
            amps = torch.cat(
                [
                    eval_scaled_amplitudes(states, op.states[s : s + chunk_size], global_shifts)
                    for s in range(0, len(op.states), chunk_size)
                ],
                dim=0,
            )
            vw, minus_hvw = op.apply(amps, 0.0)
            hvw = -minus_hvw
            return vw.mH @ vw, vw.mH @ hvw, hvw.mH @ hvw, int(len(op.states))

    ma = [_nes_moments_fixed_shift(b) for b in panels_a]
    mb = [_nes_moments_fixed_shift(b) for b in panels_b]
    Sa = sum(t[0] for t in ma) / na
    Ka = sum(t[1] for t in ma) / na
    La = sum(t[2] for t in ma) / na
    Sb = sum(t[0] for t in mb) / nb
    Kb = sum(t[1] for t in mb) / nb
    Lb = sum(t[2] for t in mb) / nb

    main = solve_nwo_ritz_from_moments(
        Sa, Ka, La, p=0, n_roots=n_roots, rank_tol=rank_tol, eval_moments=(Sb, Kb, Lb)
    )

    m = int(n_roots)
    ci_valid = True
    ci_reasons: list[str] = []
    a_e, a_g, a_r = [], [], []
    for j in range(na):
        S_loo = (Sa * na - ma[j][0]) / (na - 1)
        K_loo = (Ka * na - ma[j][1]) / (na - 1)
        L_loo = (La * na - ma[j][2]) / (na - 1)
        try:
            rj = solve_nwo_ritz_from_moments(
                S_loo, K_loo, L_loo, p=0, n_roots=m, rank_tol=rank_tol, eval_moments=(Sb, Kb, Lb)
            )
            if rj.effective_rank != main.effective_rank:
                ci_valid = False
                ci_reasons.append(f"a_loo_{j}_rank_jump")
                break
            ev = rj.energies.detach().cpu().numpy()
            a_e.append(ev)
            a_g.append(ev - ev[0])
            a_r.append(rj.residuals.detach().cpu().numpy())
        except Exception as exc:
            ci_valid = False
            ci_reasons.append(f"a_loo_{j}_{type(exc).__name__}")
            break

    b_e, b_g, b_r = [], [], []
    if ci_valid:
        for j in range(nb):
            S_loo = (Sb * nb - mb[j][0]) / (nb - 1)
            K_loo = (Kb * nb - mb[j][1]) / (nb - 1)
            L_loo = (Lb * nb - mb[j][2]) / (nb - 1)
            ev, rv, _, ok = _evaluate_fixed_coefficients(S_loo, K_loo, L_loo, main.coefficients)
            if not ok:
                ci_valid = False
                ci_reasons.append(f"b_loo_{j}_invalid")
                break
            ev_np = ev.detach().cpu().numpy()
            b_e.append(ev_np)
            b_g.append(ev_np - ev_np[0])
            b_r.append(rv.detach().cpu().numpy())

    e_se = g_se = r_se = None
    gap_half_Eh = res_upper_Eh = None
    if ci_valid:

        def _var(xs):
            arr = np.stack(xs, axis=0)
            n = len(xs)
            return ((n - 1) / n) * np.sum((arr - arr.mean(axis=0)) ** 2, axis=0)

        e_se = np.sqrt(_var(a_e) + _var(b_e))
        g_se = np.sqrt(_var(a_g) + _var(b_g))
        r_se = np.sqrt(_var(a_r) + _var(b_r))
        t_crit = float(scipy_stats.t.ppf(0.5 + 0.5 * float(confidence), min(na, nb) - 1))
        gap_half_Eh = float(np.max(t_crit * g_se[1:])) if m > 1 else 0.0
        res_upper_Eh = float(np.max(main.residuals.detach().cpu().numpy() + t_crit * r_se))

    raw_diag = solve_raw_nonhermitian_diagnostic(
        Sa, Ka, n_roots=m, rank_tol=rank_tol, eval_moments=(Sb, Kb, Lb)
    )
    return {
        "result": main,
        "global_shifts": global_shifts.detach().cpu().tolist(),
        "energies_Eh": main.energies.detach().cpu().tolist(),
        "gaps_Eh": (main.energies - main.energies[0]).detach().cpu().tolist(),
        "residuals_Eh": main.residuals.detach().cpu().tolist(),
        "effective_rank": main.effective_rank,
        "anti_hermitian_error": main.anti_hermitian_error,
        "orthogonality_drift": main.orthogonality_drift,
        "ci_valid": ci_valid,
        "ci_reasons": ci_reasons,
        "energy_se_Eh": None if e_se is None else e_se.tolist(),
        "gap_se_Eh": None if g_se is None else g_se.tolist(),
        "residual_se_Eh": None if r_se is None else r_se.tolist(),
        "max_gap_halfwidth_Eh": gap_half_Eh,
        "max_residual_upper_Eh": res_upper_Eh,
        "raw_diagnostic": {k: v for k, v in raw_diag.items() if k != "coefficients"},
        "moments_a": (Sa, Ka, La),
        "moments_b": (Sb, Kb, Lb),
        "n_unique_kets_a": [t[3] for t in ma],
        "n_unique_kets_b": [t[3] for t in mb],
    }


@dataclass
class StepRecord:
    attempt: int
    accepted: bool
    loss: float
    physical_energy: float
    d_norm: float
    realized_displacement: float
    eta_eff: float
    seconds: float
    diagnostics: dict[str, Any]


class NWOBlockTrainer:
    """Per-head NWO trainer with independent MultiStates, MinSR, full-step rollback, and refresh."""

    def __init__(
        self,
        H,
        reference: NWOReference,
        block: NWOBlock,
        family: StateCollection,
        log_scales: torch.Tensor,
        pilot_z_norms: torch.Tensor,
        *,
        case_id: str,
        seed: int,
        exact: bool,
        b_per_head: int,
        lr: float,
        relative_ridge: float = 0.002,
        min_ridge: float = 1e-12,
        damping_denom: int | None = None,
        fixed_ridges: Sequence[float] | None = None,
        post_clip_gamma: float = 1.0,
        post_clip_gamma_start_attempt: int = 1,
        refresh_period: int = 0,
        refresh_panels: int = 4,
        refresh_min_singular: float = 1e-4,
        refresh_min_overlap_abs: float = 1e-3,
        max_param_step: float = 1.2,
        max_rel_tangent_step: float = 0.33,
        solve_rtol: float = 1e-6,
        near_zero_atol: float = 1e-10,
        solver_budget_bytes: int | None = None,
        jacobian_chunk_size: int = 64,
        forward_chunk_size: int = 1024,
        device: str | torch.device = "cpu",
        fault_injector: Callable[[int, int], None] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.H = H
        self.reference = reference.to(self.device)
        self.block = block.to(self.device)
        self.family = family.to(self.device)
        self.sharing_info = verify_disjoint_parameters(self.family)
        self.layout = RealParameterLayout(self.family)
        self.n_heads = int(self.family.n_states)
        if self.n_heads != self.block.n_roots:
            raise ValueError(
                f"family n_states={self.n_heads} != block n_roots={self.block.n_roots}"
            )

        self.log_scales = log_scales.to(device=self.device, dtype=torch.float64).detach().clone()
        self.pilot_z_norm = float(torch.linalg.vector_norm(pilot_z_norms.to(torch.float64)).item())
        self.case_id = str(case_id)
        self.seed = int(seed)
        self.exact = bool(exact)
        self.b_per_head = int(b_per_head)
        self.lr = float(lr)
        self.relative_ridge = float(relative_ridge)
        self.min_ridge = float(min_ridge)
        self.damping_denom = None if damping_denom is None else int(damping_denom)
        if self.damping_denom is not None and self.damping_denom <= 0:
            raise ValueError(f"damping_denom must be positive, got {self.damping_denom}")
        self.fixed_ridges = None if fixed_ridges is None else [float(v) for v in fixed_ridges]
        if self.fixed_ridges is not None and len(self.fixed_ridges) != self.n_heads:
            raise ValueError(
                f"fixed_ridges length {len(self.fixed_ridges)} != n_heads {self.n_heads}"
            )
        self.post_clip_gamma = float(post_clip_gamma)
        if self.post_clip_gamma <= 0.0 or not np.isfinite(self.post_clip_gamma):
            raise ValueError(f"post_clip_gamma must be positive finite, got {post_clip_gamma}")
        self.post_clip_gamma_start_attempt = int(post_clip_gamma_start_attempt)
        self.refresh_period = int(refresh_period)
        self.refresh_panels = int(refresh_panels)
        self.refresh_min_singular = float(refresh_min_singular)
        self.refresh_min_overlap_abs = float(refresh_min_overlap_abs)
        self.max_param_step = float(max_param_step)
        self.max_rel_tangent_step = float(max_rel_tangent_step)
        self.solve_rtol = float(solve_rtol)
        self.near_zero_atol = float(near_zero_atol)
        self.solver_budget_bytes = (
            explicit_solver_budget_bytes(self.device)
            if solver_budget_bytes is None
            else int(solver_budget_bytes)
        )
        self.jacobian_chunk_size = int(jacobian_chunk_size)
        self.forward_chunk_size = int(forward_chunk_size)
        self.fault_injector = fault_injector

        # Build single-column StateCollection wrappers pointing to the exact same parameters.
        self.head_models = [
            StateCollection([self.family.state_view(i)]) for i in range(self.n_heads)
        ]
        self.head_layouts = [RealParameterLayout(m) for m in self.head_models]
        # Map each head's flat real parameter indices into the global layout.
        param_offsets: dict[int, tuple[int, int]] = {}
        off = 0
        for p in self.layout.parameters:
            width = p.numel() * (2 if p.is_complex() else 1)
            param_offsets[id(p)] = (off, off + width)
            off += width
        self.head_slices: list[list[tuple[int, int]]] = []
        for hl in self.head_layouts:
            slices = [param_offsets[id(p)] for p in hl.parameters]
            self.head_slices.append(slices)

        # Plain SGD(lr=1.0) because we pass eta_eff * d directly (single negative sign in SGD).
        self.optimizer = torch.optim.SGD(self.family.parameters(), lr=1.0)
        self.attempt = 0
        self.refresh_count = 0
        self.refresh_rejections = 0
        self.head_states: list[MultiState] = []
        self._rebuild_head_states()

    def _build_head_states_for(self, block: NWOBlock) -> list[MultiState]:
        states: list[MultiState] = []
        for i in range(self.n_heads):
            if self.exact:
                sampling = ExactSum()
                n_samples = int(self.H.space.index.dimension)
            else:
                sampling = block.build_stratified_policy(self.b_per_head, column=i)
                n_samples = self.b_per_head
            s_key = stream_seed(
                {
                    "stream": "train",
                    "arm": "nwo",
                    "case": self.case_id,
                    "seed": self.seed,
                    "head": i,
                    "block_version": block.version,
                }
            )
            ms = MultiState(
                self.H.space,
                model=self.head_models[i],
                sampling=sampling,
                n_samples=n_samples,
                action_method="exact",
                action_threshold=0.0,
                seed=s_key,
            )
            states.append(ms)
        return states

    def _rebuild_head_states(self) -> None:
        self.head_states = self._build_head_states_for(self.block)

    def _snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "model": FrozenSnapshot(self.family),
            "grads": [
                None if p.grad is None else p.grad.detach().clone()
                for p in self.family.parameters()
            ],
            "optimizer": deepcopy(self.optimizer.state_dict()),
            "head_sampler_rngs": [st.sampler_rng.get_state().clone() for st in self.head_states],
            "head_estimator_rngs": [
                st.estimator_rng.get_state().clone() for st in self.head_states
            ],
            "cpu_rng": torch.get_rng_state().clone(),
            "attempt": self.attempt,
            "refresh_count": self.refresh_count,
            "refresh_rejections": self.refresh_rejections,
            "block": self.block,
        }
        if self.device.type == "cuda":
            snap["cuda_rng"] = torch.cuda.get_rng_state(self.device).clone()
        return snap

    def _restore(self, snap: dict[str, Any]) -> None:
        snap["model"].restore()
        for p, g in zip(self.family.parameters(), snap["grads"], strict=True):
            p.grad = None if g is None else g.clone()
        if hasattr(self.optimizer, "state") and isinstance(self.optimizer.state, dict):
            self.optimizer.state.clear()
        self.optimizer.load_state_dict(deepcopy(snap["optimizer"]))
        self.block = snap["block"]
        for st, sr, er in zip(
            self.head_states, snap["head_sampler_rngs"], snap["head_estimator_rngs"], strict=True
        ):
            st.sampler_rng.set_state(sr.clone())
            st.estimator_rng.set_state(er.clone())
        torch.set_rng_state(snap["cpu_rng"].clone())
        if "cuda_rng" in snap:
            torch.cuda.set_rng_state(snap["cuda_rng"].clone(), self.device)
        self.attempt = int(snap["attempt"])
        self.refresh_count = int(snap["refresh_count"])
        self.refresh_rejections = int(snap["refresh_rejections"])

    def _scatter_head_vector(
        self, global_vec: torch.Tensor, head_idx: int, local_vec: torch.Tensor
    ) -> None:
        pos = 0
        for start, end in self.head_slices[head_idx]:
            width = end - start
            global_vec[start:end] = local_vec[pos : pos + width]
            pos += width

    def step(self, *, fixed_batches: Sequence[MeasureBatch] | None = None) -> StepRecord:
        """Execute one full atomic per-head NWO step across all heads."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        snap = self._snapshot()
        next_attempt = self.attempt + 1

        try:
            self.optimizer.zero_grad(set_to_none=True)
            global_dir = torch.zeros(
                self.layout.n_parameters, dtype=torch.float64, device=self.device
            )
            total_loss = 0.0
            total_phys = 0.0
            total_xd2 = 0.0
            total_z2 = 0.0
            head_diags: list[dict[str, Any]] = []

            for i in range(self.n_heads):
                if self.fault_injector is not None:
                    self.fault_injector(next_attempt, i)
                st = self.head_states[i]
                if fixed_batches is not None:
                    st._fixed_measure_batch = fixed_batches[i]
                else:
                    st._fixed_measure_batch = None
                obj = NWO(
                    self.block,
                    log_scales=self.log_scales[i : i + 1],
                    columns=(i,),
                    jacobian_chunk_size=self.jacobian_chunk_size,
                    forward_chunk_size=self.forward_chunk_size,
                    allow_fixed_panel=(fixed_batches is not None),
                )
                ev = obj.evaluate(self.H, st, need_tangent=True, diagnostics=True)
                assert ev.tangent is not None and ev.target is not None
                X = ev.tangent.design_matrix()
                n_real_rows = int(X.shape[0])
                x_frob2 = float((X * X).sum().item())
                if self.fixed_ridges is not None:
                    ridge = max(self.min_ridge, float(self.fixed_ridges[i]))
                else:
                    denom = (
                        max(1, n_real_rows)
                        if self.damping_denom is None
                        else int(self.damping_denom)
                    )
                    ridge = max(self.min_ridge, self.relative_ridge * x_frob2 / denom)

                solver = MinSR(diag_shift=ridge, memory_budget_bytes=self.solver_budget_bytes)
                sol = solve_natural_gradient(
                    solver,
                    force=ev.force,
                    tangent=ev.tangent,
                    target=ev.target,
                    parallel=SampleParallel(),
                    memory_budget_bytes=self.solver_budget_bytes,
                )
                d_i, rel_res = _verify_primal_solve(
                    X,
                    ev.target,
                    ev.force,
                    sol.direction,
                    ridge,
                    rtol=self.solve_rtol,
                    near_zero_atol=self.near_zero_atol,
                )
                xd_i = X @ d_i
                xd2_i = float((xd_i * xd_i).sum().item())
                z2_i = float(ev.diagnostics["z_weighted_norm2"])
                ev.tangent.release_cache()

                self._scatter_head_vector(global_dir, i, d_i)
                total_loss += float(ev.loss.item())
                total_phys += float(ev.physical_energy.item())
                total_xd2 += xd2_i
                total_z2 += z2_i
                head_diags.append(
                    {
                        "head": i,
                        "loss": float(ev.loss.item()),
                        "ridge": ridge,
                        "force_norm": float(torch.linalg.vector_norm(ev.force).item()),
                        "dir_norm": float(torch.linalg.vector_norm(d_i).item()),
                        "primal_rel_res": rel_res,
                        "n_centers": ev.diagnostics["n_centers"],
                        "n_unique_kets": ev.diagnostics["n_unique_kets"],
                        "neighbor_coverage": ev.diagnostics["neighbor_coverage"],
                        "design_rows": n_real_rows,
                        "response_defect_norm": ev.diagnostics["response_defect_norm"],
                    }
                )

            d_norm = float(torch.linalg.vector_norm(global_dir).item())
            xd_norm = float(np.sqrt(max(0.0, total_xd2)))
            z_norm = float(np.sqrt(max(0.0, total_z2)))
            eta_eff, clip_info = _compute_bounded_step_scale(
                lr=self.lr,
                d_norm=d_norm,
                xd_norm=xd_norm,
                z_norm=z_norm,
                pilot_z_norm=self.pilot_z_norm,
                max_param_step=self.max_param_step,
                max_rel_tangent_step=self.max_rel_tangent_step,
            )
            gamma = (
                self.post_clip_gamma if next_attempt >= self.post_clip_gamma_start_attempt else 1.0
            )
            applied_eta = gamma * eta_eff
            clip_info["gamma"] = gamma
            clip_info["applied_eta"] = applied_eta

            scaled_dir = applied_eta * global_dir
            dir_tensors = self.layout.unflatten(scaled_dir)
            if not bool(finite_direction(scaled_dir, dir_tensors).item()):
                raise RuntimeError("nonfinite scaled update direction")
            apply_direction(self.optimizer, self.layout.parameters, dir_tensors)
            _validate_finite_model_and_optimizer(self.family, self.optimizer)
            disp = float(snap["model"].displacement_norm().item())
            if not np.isfinite(disp):
                raise RuntimeError("nonfinite realized parameter displacement")

            self.attempt = next_attempt
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = perf_counter() - t0
            return StepRecord(
                attempt=self.attempt,
                accepted=True,
                loss=total_loss,
                physical_energy=total_phys,
                d_norm=d_norm,
                realized_displacement=disp,
                eta_eff=eta_eff,
                seconds=dt,
                diagnostics={
                    "clip": clip_info,
                    "gamma": gamma,
                    "applied_eta": applied_eta,
                    "heads": head_diags,
                    "block_version": self.block.version,
                },
            )
        except BaseException:
            self._restore(snap)
            raise

    def maybe_refresh(self, *, total_attempts: int, panel_size_joint: int) -> dict[str, Any]:
        """Refresh (U, sigma, R = B U') at scheduled boundaries using independent refresh panels."""
        if (
            self.refresh_period <= 0
            or self.attempt <= 0
            or self.attempt >= total_attempts
            or (self.attempt % self.refresh_period) != 0
        ):
            return {"triggered": False}

        t0 = perf_counter()
        try:
            if self.exact:
                res = estimate_nwo(
                    self.H,
                    reference=self.reference,
                    states=self.family,
                    log_scales=self.log_scales,
                    n_roots=self.n_heads,
                    sampling=ExactSum(),
                    rank_tol=1e-10,
                )
            else:
                batches, _ = draw_neutral_panels(
                    self.H,
                    self.reference,
                    stream="refresh",
                    case_id=self.case_id,
                    seed=self.seed,
                    attempt=self.attempt,
                    panel_size=panel_size_joint,
                    n_panels=self.refresh_panels,
                    extra={"arm": "nwo", "refresh_idx": self.refresh_count},
                    device=self.device,
                )
                moms = [
                    _panel_moments_for_batch(
                        self.H,
                        self.reference,
                        self.family,
                        self.log_scales,
                        b,
                        exact=False,
                        chunk_size=self.forward_chunk_size,
                    )
                    for b in batches
                ]
                n_p = len(moms)
                S = sum(m.S for m in moms) / n_p
                K = sum(m.K for m in moms) / n_p
                L = sum(m.L for m in moms) / n_p
                res = solve_nwo_ritz_from_moments(
                    S, K, L, p=self.reference.p, n_roots=self.n_heads, rank_tol=1e-10
                )

            u_matched, perm, min_sv, min_ov, ok, reason = _match_refreshed_columns(
                self.block.U,
                res.D_P,
                min_singular=self.refresh_min_singular,
                min_overlap_abs=self.refresh_min_overlap_abs,
            )
            if not ok:
                self.refresh_rejections += 1
                return {
                    "triggered": True,
                    "accepted": False,
                    "status": "refresh_rejected",
                    "reason": reason,
                    "min_singular": min_sv,
                    "min_overlap": min_ov,
                    "seconds": perf_counter() - t0,
                }

            new_energies = res.energies[perm]
            new_block = self.reference.from_ritz_update(
                u_matched,
                new_energies,
                downshift=self.block.downshift,
                version=self.block.version + 1,
            )
            probe = self.reference.check_negative_curvature_probe(self.H, new_block)
            if probe["negative_curvature"]:
                self.refresh_rejections += 1
                return {
                    "triggered": True,
                    "accepted": False,
                    "status": "negative_curvature",
                    "reason": "negative_curvature_probe",
                    "probe": probe,
                    "seconds": perf_counter() - t0,
                }

            # Construct candidate sampler states BEFORE committing block/refresh_count atomically.
            candidate_states = self._build_head_states_for(new_block)
            self.block = new_block
            self.head_states = candidate_states
            self.refresh_count += 1
            return {
                "triggered": True,
                "accepted": True,
                "status": "refreshed",
                "block_version": self.block.version,
                "min_singular": min_sv,
                "min_overlap": min_ov,
                "new_energies_Eh": [float(v) for v in new_energies.detach().cpu().tolist()],
                "probe": probe,
                "seconds": perf_counter() - t0,
            }
        except Exception as exc:
            self.refresh_rejections += 1
            return {
                "triggered": True,
                "accepted": False,
                "status": "refresh_rejected",
                "reason": f"{type(exc).__name__}: {exc}",
                "seconds": perf_counter() - t0,
            }

    def save_checkpoint(self, path: Path) -> None:
        payload = {
            "arm": "nwo",
            "case_id": self.case_id,
            "seed": self.seed,
            "dtype": "float64",
            "action_method": "exact",
            "hamiltonian_digest": self.reference.hamiltonian_digest,
            "reference_digest": self.reference.digest,
            "attempt": self.attempt,
            "refresh_count": self.refresh_count,
            "refresh_rejections": self.refresh_rejections,
            "model_state_dict": self.family.state_dict(),
            "model_digest": model_parameter_digest(self.family),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "log_scales": self.log_scales.cpu(),
            "pilot_z_norm": self.pilot_z_norm,
            "block": {
                "U": self.block.U.cpu(),
                "energies": self.block.energies.cpu(),
                "downshift": self.block.downshift,
                "version": self.block.version,
                "digest": self.block.digest,
            },
            "head_sampler_rngs": [st.sampler_rng.get_state().cpu() for st in self.head_states],
            "head_estimator_rngs": [st.estimator_rng.get_state().cpu() for st in self.head_states],
        }
        atomic_torch_save(path, payload)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["hamiltonian_digest"] != self.reference.hamiltonian_digest:
            raise ValueError("checkpoint hamiltonian_digest mismatch")
        if payload["reference_digest"] != self.reference.digest:
            raise ValueError("checkpoint reference_digest mismatch")
        if payload["case_id"] != self.case_id or int(payload["seed"]) != self.seed:
            raise ValueError("checkpoint case_id/seed mismatch")
        self.family.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.log_scales = payload["log_scales"].to(device=self.device, dtype=torch.float64)
        self.pilot_z_norm = float(payload["pilot_z_norm"])
        blk = payload["block"]
        self.block = self.reference.from_ritz_update(
            blk["U"].to(self.device),
            blk["energies"].to(self.device),
            downshift=float(blk["downshift"]),
            version=int(blk["version"]),
        )
        self.attempt = int(payload["attempt"])
        self.refresh_count = int(payload["refresh_count"])
        self.refresh_rejections = int(payload["refresh_rejections"])
        self._rebuild_head_states()
        for st, sr, er in zip(
            self.head_states,
            payload["head_sampler_rngs"],
            payload["head_estimator_rngs"],
            strict=True,
        ):
            st.sampler_rng.set_state(sr.to(device="cpu", dtype=torch.uint8))
            st.estimator_rng.set_state(er.to(device="cpu", dtype=torch.uint8))


class DirectRitzTrainer:
    """Same-reference direct Ritz trainer sharing T, Q, family, scales, metric, and step bounds."""

    def __init__(
        self,
        H,
        reference: NWOReference,
        block0: NWOBlock,
        family: StateCollection,
        log_scales: torch.Tensor,
        pilot_z_norms: torch.Tensor,
        *,
        case_id: str,
        seed: int,
        exact: bool,
        b_joint: int,
        lr: float,
        relative_ridge: float = 0.002,
        min_ridge: float = 1e-12,
        coefficient_period: int = 5,
        coefficient_panels: int = 4,
        max_param_step: float = 1.2,
        max_rel_tangent_step: float = 0.33,
        solve_rtol: float = 1e-6,
        near_zero_atol: float = 1e-10,
        solver_budget_bytes: int | None = None,
        jacobian_chunk_size: int = 64,
        forward_chunk_size: int = 1024,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.H = H
        self.reference = reference.to(self.device)
        self.block0 = block0.to(self.device)
        self.family = family.to(self.device)
        verify_disjoint_parameters(self.family)
        self.layout = RealParameterLayout(self.family)
        self.n_heads = int(self.family.n_states)
        self.log_scales = log_scales.to(device=self.device, dtype=torch.float64).detach().clone()
        self.pilot_z_norm = float(torch.linalg.vector_norm(pilot_z_norms.to(torch.float64)).item())
        self.case_id = str(case_id)
        self.seed = int(seed)
        self.exact = bool(exact)
        self.b_joint = int(b_joint)
        self.lr = float(lr)
        self.relative_ridge = float(relative_ridge)
        self.min_ridge = float(min_ridge)
        self.coefficient_period = int(coefficient_period)
        self.coefficient_panels = int(coefficient_panels)
        self.max_param_step = float(max_param_step)
        self.max_rel_tangent_step = float(max_rel_tangent_step)
        self.solve_rtol = float(solve_rtol)
        self.near_zero_atol = float(near_zero_atol)
        self.solver_budget_bytes = (
            explicit_solver_budget_bytes(self.device)
            if solver_budget_bytes is None
            else int(solver_budget_bytes)
        )
        self.jacobian_chunk_size = int(jacobian_chunk_size)
        self.forward_chunk_size = int(forward_chunk_size)

        self.head_models = [
            StateCollection([self.family.state_view(i)]) for i in range(self.n_heads)
        ]
        self.head_layouts = [RealParameterLayout(m) for m in self.head_models]
        param_offsets: dict[int, tuple[int, int]] = {}
        off = 0
        for p in self.layout.parameters:
            width = p.numel() * (2 if p.is_complex() else 1)
            param_offsets[id(p)] = (off, off + width)
            off += width
        self.head_slices = [
            [param_offsets[id(p)] for p in hl.parameters] for hl in self.head_layouts
        ]

        self.optimizer = torch.optim.SGD(self.family.parameters(), lr=1.0)
        self.attempt = 0
        self.coeff_D: torch.Tensor | None = None
        self.coeff_E: torch.Tensor | None = None
        self.coeff_refresh_count = 0
        self.coeff_refresh_failures = 0

        if not self.exact:
            self.train_policy = self.block0.build_stratified_policy(self.b_joint, column=None)
        else:
            self.train_policy = None

    def refresh_coefficients(self) -> dict[str, Any]:
        t0 = perf_counter()
        try:
            if self.exact:
                res = estimate_nwo(
                    self.H,
                    reference=self.reference,
                    states=self.family,
                    log_scales=self.log_scales,
                    n_roots=self.n_heads,
                    sampling=ExactSum(),
                    rank_tol=1e-10,
                )
            else:
                batches, _ = draw_neutral_panels(
                    self.H,
                    self.reference,
                    stream="ritz_coeff",
                    case_id=self.case_id,
                    seed=self.seed,
                    attempt=self.attempt,
                    panel_size=self.b_joint,
                    n_panels=self.coefficient_panels,
                    extra={"arm": "ritz", "refresh_idx": self.coeff_refresh_count},
                    device=self.device,
                )
                moms = [
                    _panel_moments_for_batch(
                        self.H,
                        self.reference,
                        self.family,
                        self.log_scales,
                        b,
                        exact=False,
                        chunk_size=self.forward_chunk_size,
                    )
                    for b in batches
                ]
                n_p = len(moms)
                S = sum(m.S for m in moms) / n_p
                K = sum(m.K for m in moms) / n_p
                L = sum(m.L for m in moms) / n_p
                res = solve_nwo_ritz_from_moments(
                    S, K, L, p=self.reference.p, n_roots=self.n_heads, rank_tol=1e-10
                )
            self.coeff_D = res.coefficients.to(self.device).detach().clone()
            self.coeff_E = res.energies.to(self.device).detach().clone()
            self.coeff_refresh_count += 1
            return {
                "accepted": True,
                "energies_Eh": [float(v) for v in self.coeff_E.detach().cpu().tolist()],
                "effective_rank": res.effective_rank,
                "orthogonality_drift": res.orthogonality_drift,
                "seconds": perf_counter() - t0,
            }
        except Exception as exc:
            self.coeff_refresh_failures += 1
            if self.coeff_D is None:
                raise RuntimeError(f"initial Ritz coefficient solve failed: {exc}") from exc
            return {
                "accepted": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "seconds": perf_counter() - t0,
            }

    def step(self, *, fixed_batch: MeasureBatch | None = None) -> StepRecord:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        if (
            self.coeff_D is None
            or self.exact
            or (self.coefficient_period > 0 and (self.attempt % self.coefficient_period) == 0)
        ):
            coeff_info = self.refresh_coefficients()
        else:
            coeff_info = {"accepted": None}

        assert self.coeff_D is not None and self.coeff_E is not None
        snap_model = FrozenSnapshot(self.family)
        snap_opt = deepcopy(self.optimizer.state_dict())
        snap_grads = [
            None if p.grad is None else p.grad.detach().clone() for p in self.family.parameters()
        ]

        try:
            if fixed_batch is not None:
                batch = fixed_batch
                is_exact = False
            elif self.exact:
                dim = int(self.H.space.index.dimension)
                x = self.H.space.index.unrank(
                    torch.arange(dim, dtype=torch.int64, device=self.device)
                )
                batch = MeasureBatch(
                    x,
                    torch.zeros(dim, dtype=torch.float64, device=self.device),
                    guide_identity="exact_sum",
                    n_draws_local=dim,
                    n_draws_global=dim,
                )
                is_exact = True
            else:
                assert self.train_policy is not None
                s_key = stream_seed(
                    {
                        "stream": "train",
                        "arm": "ritz",
                        "case": self.case_id,
                        "seed": self.seed,
                        "attempt": self.attempt + 1,
                    }
                )
                batch = self.train_policy.draw(self.H.space, s_key, device=self.device)
                is_exact = False

            x = batch.configurations
            w = (
                torch.ones(len(x), dtype=torch.float64, device=self.device)
                if is_exact
                else (-batch.log_measure.to(torch.float64)).exp()
            )
            sqrt_w = w.sqrt()
            outside = ~self.reference.is_core_mask(x)

            with torch.no_grad():
                op = OneHop.build(self.H, x, w)
                raw_ket = torch.cat(
                    [
                        eval_scaled_amplitudes(
                            self.family, op.states[s : s + self.forward_chunk_size], self.log_scales
                        )
                        for s in range(0, len(op.states), self.forward_chunk_size)
                    ],
                    dim=0,
                )
                z_ket = raw_ket.masked_fill(self.reference.is_core_mask(op.states)[:, None], 0.0)
                zw, minus_hzw = op.apply(z_ket, 0.0)
                hzw = -minus_hzw
                tw = self.reference.lookup_T(x) * sqrt_w[:, None]
                htw = self.reference.lookup_HT(x) * sqrt_w[:, None]
                dtype = torch.promote_types(tw.dtype, zw.dtype)
                Vw = torch.cat((tw.to(dtype), zw.to(dtype)), dim=1)
                HVw = torch.cat((htw.to(dtype), hzw.to(dtype)), dim=1)

                D = self.coeff_D.to(dtype)
                E = self.coeff_E.to(dtype)
                Xw = Vw @ D
                HXw = HVw @ D
                D_Z = D[self.reference.p :, :]  # [m, m]
                # Direct Ritz RHS: (H X - X Lambda) D_Z^H, masked on core rows.
                y_all = (HXw - Xw * E[None, :]) @ D_Z.mH  # [B, m]
                y_all = y_all.masked_fill(~outside[:, None], 0.0)
                gram_x = Xw.mH @ Xw
                orth_drift = float(
                    (gram_x - torch.eye(self.n_heads, dtype=dtype, device=self.device))
                    .abs()
                    .max()
                    .item()
                )
                half_trace = float(0.5 * E.real.sum().item())
                z2_total = float((zw.conj() * zw).real.sum().item())

            self.optimizer.zero_grad(set_to_none=True)
            global_dir = torch.zeros(
                self.layout.n_parameters, dtype=torch.float64, device=self.device
            )
            total_xd2 = 0.0
            is_c = bool(y_all.is_complex() or z_ket.is_complex())

            for i in range(self.n_heads):
                y_i_mat = y_all[:, i : i + 1]
                y_i = realify_residual(y_i_mat)
                X_i = build_nwo_design_matrix(
                    self.head_models[i],
                    x,
                    sqrt_w,
                    outside,
                    self.log_scales[i : i + 1],
                    self.head_layouts[i],
                    n_columns=1,
                    force_complex=is_c,
                    chunk_size=self.jacobian_chunk_size,
                )
                force_i = X_i.T @ y_i
                n_rows = int(X_i.shape[0])
                ridge = max(
                    self.min_ridge,
                    self.relative_ridge * float((X_i * X_i).sum().item()) / max(1, n_rows),
                )
                tangent_i = build_nwo_tangent_operator(
                    X_i,
                    layout=self.head_layouts[i],
                    parallel=SampleParallel(),
                    residual_shape=tuple(y_i_mat.shape),
                    complex_residual=is_c,
                    design_peak_bytes=nwo_design_memory_bytes(
                        len(x), 1, self.head_layouts[i].n_parameters, is_complex=is_c
                    ),
                )
                solver = MinSR(diag_shift=ridge, memory_budget_bytes=self.solver_budget_bytes)
                sol = solve_natural_gradient(
                    solver,
                    force=force_i,
                    tangent=tangent_i,
                    target=y_i,
                    parallel=SampleParallel(),
                    memory_budget_bytes=self.solver_budget_bytes,
                )
                d_i, _ = _verify_primal_solve(
                    X_i,
                    y_i,
                    force_i,
                    sol.direction,
                    ridge,
                    rtol=self.solve_rtol,
                    near_zero_atol=self.near_zero_atol,
                )
                xd_i = X_i @ d_i
                total_xd2 += float((xd_i * xd_i).sum().item())
                tangent_i.release_cache()

                pos = 0
                for start, end in self.head_slices[i]:
                    width = end - start
                    global_dir[start:end] = d_i[pos : pos + width]
                    pos += width

            d_norm = float(torch.linalg.vector_norm(global_dir).item())
            xd_norm = float(np.sqrt(max(0.0, total_xd2)))
            z_norm = float(np.sqrt(max(0.0, z2_total)))
            eta_eff, clip_info = _compute_bounded_step_scale(
                lr=self.lr,
                d_norm=d_norm,
                xd_norm=xd_norm,
                z_norm=z_norm,
                pilot_z_norm=self.pilot_z_norm,
                max_param_step=self.max_param_step,
                max_rel_tangent_step=self.max_rel_tangent_step,
            )
            scaled_dir = eta_eff * global_dir
            dir_tensors = self.layout.unflatten(scaled_dir)
            if not bool(finite_direction(scaled_dir, dir_tensors).item()):
                raise RuntimeError("nonfinite scaled Ritz update direction")
            apply_direction(self.optimizer, self.layout.parameters, dir_tensors)
            _validate_finite_model_and_optimizer(self.family, self.optimizer)
            disp = float(snap_model.displacement_norm().item())

            self.attempt += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return StepRecord(
                attempt=self.attempt,
                accepted=True,
                loss=half_trace,
                physical_energy=2.0 * half_trace,
                d_norm=d_norm,
                realized_displacement=disp,
                eta_eff=eta_eff,
                seconds=perf_counter() - t0,
                diagnostics={
                    "clip": clip_info,
                    "orthogonality_drift": orth_drift,
                    "n_centers": int(len(x)),
                    "n_unique_kets": int(len(op.states)),
                    "neighbor_coverage": float(len(op.states))
                    / float(self.H.space.index.dimension),
                    "coeff_refresh": coeff_info,
                },
            )
        except BaseException:
            snap_model.restore()
            for p, g in zip(self.family.parameters(), snap_grads, strict=True):
                p.grad = None if g is None else g.clone()
            self.optimizer.load_state_dict(snap_opt)
            raise


class NativeNESRunner:
    """Native ExcitedVMC + NES(energy_reduction='sum') + MinSR runner (ExactSum or guided MC)."""

    def __init__(
        self,
        H,
        family: StateCollection,
        *,
        case_id: str,
        seed: int,
        exact: bool,
        b_tuples: int,
        lr: float,
        diag_shift: float,
        guide_strength: float = 0.01,
        guide_jump_prob: float = 0.1,
        max_chains: int = 32,
        cold_sweeps: int = 16,
        refresh_sweeps: int = 2,
        solver_budget_bytes: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.H = H
        self.family = family.to(self.device)
        self.n_heads = int(self.family.n_states)
        self.exact = bool(exact)
        self.b_tuples = int(b_tuples)
        self.solver_budget_bytes = (
            explicit_solver_budget_bytes(self.device)
            if solver_budget_bytes is None
            else int(solver_budget_bytes)
        )

        s_key = stream_seed({"stream": "train", "arm": "nes", "case": case_id, "seed": int(seed)})
        if self.exact:
            sampling = ExactSum()
            n_samples = int(H.space.index.dimension)
        else:
            rule = CompositeRule(
                (UniformExcitationRule(), ConstrainedRule()),
                probabilities=(0.8, 0.2),
            )
            n_chains = largest_divisor_at_most(self.b_tuples, max_chains)
            sampling = NESMetropolis(
                rule=rule,
                n_chains=n_chains,
                sweep_size=1,
                n_discard=int(cold_sweeps),
                n_rethermalize=int(refresh_sweeps),
                mode="guided",
                guide_strength=float(guide_strength),
                guide_jump_prob=float(guide_jump_prob),
            )
            n_samples = self.b_tuples

        self.state = MultiState(
            H.space,
            model=self.family,
            sampling=sampling,
            n_samples=n_samples,
            action_method="exact",
            action_threshold=0.0,
            seed=s_key,
        )
        self.objective = NES(energy_reduction="sum")
        self.optimizer = torch.optim.SGD(self.family.parameters(), lr=float(lr))
        self.preconditioner = MinSR(
            diag_shift=float(diag_shift),
            memory_budget_bytes=self.solver_budget_bytes,
        )
        self.driver = ExcitedVMC(
            H,
            state=self.state,
            objective=self.objective,
            optimizer=self.optimizer,
            preconditioner=self.preconditioner,
            atomic_step=True,
            max_retries=0,
        )
        self.attempt = 0

    def step(self) -> StepRecord:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        rec = self.driver.step(diagnostics=True, monitor_update=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.attempt += 1
        return StepRecord(
            attempt=self.attempt,
            accepted=True,
            loss=float(rec.loss),
            physical_energy=float(rec.physical_energy),
            d_norm=float(rec.diagnostics.get("direction_norm", 0.0)),
            realized_displacement=float(rec.diagnostics.get("displacement_norm", 0.0)),
            eta_eff=float(self.optimizer.param_groups[0]["lr"]),
            seconds=perf_counter() - t0,
            diagnostics=dict(rec.diagnostics),
        )


__all__ = [
    "DirectRitzTrainer",
    "NWOBlockTrainer",
    "NativeNESRunner",
    "StepRecord",
    "readout_nes_ab_panels",
]
