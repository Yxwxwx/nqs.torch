"""Phase 2 NWO trainer & CLI:
- Preconditioned block-Jacobi amplitude MinSR (real & complex128)
- Variational midpoint/chord step controller
- Self-consistent U_only / UV Ritz source refresh
- Multi-reference full-support 4-component Hansen-Hurwitz mixture + LaggedResidualTable
- AnchorActionCache + fused dual-replica C + deduplicated-center Jacobian + batched audit panels
- Exact P1 / P1_eng / ablation / P2 mode flags and wall-clock budget support
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver._loop import apply_direction, finite_direction
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOBlock,
    NWOReference,
    QProjectedFamily,
    audit_nwo_abc,
    pattern_mean_diagonal,
)
from nqs_torch.gradient._amplitude import FrozenSnapshot, RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_design_matrix,
    build_nwo_preconditioned_design_and_target,
    build_nwo_tangent_operator,
    eval_scaled_amplitudes,
    nwo_block_jacobi_metric_and_pullback,
    nwo_design_memory_bytes,
    realify_residual,
    unpreconditioned_tangent_change,
)
from nqs_torch.local_energy import AnchorActionCache, anchor_action_on_rows, apply_operator
from nqs_torch.models import StateCollection
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExcitationRankMeasure, LaggedResidualTable, MeasureBatch
from tools.validation.nwo_phase0.block import (
    _compute_bounded_step_scale,
    _validate_finite_model_and_optimizer,
    _verify_primal_solve,
)
from tools.validation.nwo_phase0.common import (
    atomic_torch_save,
    atomic_write_json,
    explicit_solver_budget_bytes,
    model_parameter_digest,
    stream_seed,
    verify_disjoint_parameters,
)

from .cases import CaseSpec, build_case_spin_heads, load_case_bundle


def match_refreshed_uv(
    old_u: torch.Tensor,
    c_p: torch.Tensor,
    c_z: torch.Tensor,
    *,
    min_sv_tol: float = 1e-4,
    min_ov_tol: float = 0.2,
    max_v_cond: float = 1e3,
    check_v: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[int],
    float,
    float,
    float,
    bool,
    str,
]:
    """Match refreshed [C_P, C_Z] columns to previous U by Hungarian |overlap|^2 and align phases."""
    m = old_u.shape[1]
    u_old_np = old_u.detach().cpu().numpy()
    cp_np = c_p.detach().cpu().numpy()
    cz_np = c_z.detach().cpu().numpy()
    if not (np.isfinite(cp_np).all() and np.isfinite(cz_np).all()):
        return (
            old_u,
            torch.eye(m, dtype=old_u.dtype, device=old_u.device),
            list(range(m)),
            0.0,
            0.0,
            float("inf"),
            False,
            "nonfinite_ritz_coeffs",
        )

    sv_u = np.linalg.svd(cp_np, compute_uv=False)
    min_sv = float(sv_u[-1]) if len(sv_u) else 0.0
    if min_sv < min_sv_tol:
        return (
            old_u,
            torch.eye(m, dtype=old_u.dtype, device=old_u.device),
            list(range(m)),
            min_sv,
            0.0,
            float("inf"),
            False,
            f"u_rank_loss(min_sv={min_sv:.2e})",
        )

    on = u_old_np / np.maximum(np.linalg.norm(u_old_np, axis=0, keepdims=True), 1e-30)
    nn = cp_np / np.maximum(np.linalg.norm(cp_np, axis=0, keepdims=True), 1e-30)
    ov = on.conj().T @ nn
    _, perm = linear_sum_assignment(-(np.abs(ov) ** 2))
    perm_l = [int(i) for i in perm.tolist()]
    matched = ov[np.arange(m), perm]
    min_ov = float(np.min(np.abs(matched)))
    if min_ov < min_ov_tol:
        return (
            old_u,
            torch.eye(m, dtype=old_u.dtype, device=old_u.device),
            perm_l,
            min_sv,
            min_ov,
            float("inf"),
            False,
            f"low_p_overlap({min_ov:.3f})",
        )

    if np.iscomplexobj(matched):
        phase = np.where(np.abs(matched) > 0, matched.conj() / np.abs(matched), 1.0)
    else:
        phase = np.where(matched < 0.0, -1.0, 1.0)

    u_matched_np = cp_np[:, perm] * phase[None, :]
    v_matched_np = cz_np[:, perm] * phase[None, :]
    v_cond = float(np.linalg.cond(v_matched_np)) if v_matched_np.size else 1.0
    if check_v and (not np.isfinite(v_cond) or v_cond > max_v_cond):
        return (
            old_u,
            torch.eye(m, dtype=old_u.dtype, device=old_u.device),
            perm_l,
            min_sv,
            min_ov,
            v_cond,
            False,
            f"v_ill_conditioned(cond={v_cond:.2e})",
        )

    u_t = torch.from_numpy(np.ascontiguousarray(u_matched_np)).to(
        device=old_u.device, dtype=old_u.dtype
    )
    v_t = torch.from_numpy(np.ascontiguousarray(v_matched_np)).to(
        device=old_u.device, dtype=old_u.dtype
    )
    return u_t, v_t, perm_l, min_sv, min_ov, v_cond, True, "ok"


def build_case_rank_measure(
    spec: CaseSpec,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor | None,
    *,
    n_outer: int,
    include_core: bool,
    block: NWOBlock | None = None,
    lagged_table: LaggedResidualTable | None = None,
    rank_start: int | None = None,
    rank_shares: Sequence[float] = (0.36, 0.32, 0.13, 0.08, 0.05, 0.04, 0.02),
    uniform_floor: float = 0.2,
    mixture_weights: tuple[float, float, float, float] | None = None,
    table_ranks: Sequence[int] = (0, 1, 2, 3, 4),
) -> ExcitationRankMeasure:
    """Build multi-reference full-support Hansen-Hurwitz excitation-rank measure."""
    r_start = 0 if rank_start is None else int(rank_start)
    anc_tables = (
        anchor.build_rank_anchor_tables(ref.space, spec.rhf_row, ranks=table_ranks)
        if anchor is not None
        else ()
    )
    src_tables = (
        block.build_rank_source_tables(spec.rhf_row, ranks=table_ranks)
        if (block is not None and mixture_weights is not None and mixture_weights[2] > 0.0)
        else ()
    )
    lag_tables = (
        lagged_table.build_tables()
        if (lagged_table is not None and mixture_weights is not None and mixture_weights[3] > 0.0)
        else ()
    )
    return ExcitationRankMeasure(
        rhf_row=spec.rhf_row,
        n_outer=int(n_outer),
        core_rows=ref.core_rows.cpu(),
        include_core=bool(include_core),
        rank_start=r_start,
        rank_shares=tuple(float(v) for v in rank_shares),
        uniform_floor=float(uniform_floor),
        anchor_tables=anc_tables,
        source_tables=src_tables,
        lagged_tables=lag_tables,
        mixture_weights=mixture_weights,
        zero_core_in_random_ranks=True,
    )


def compute_phase2_pilot_scales(
    spec: CaseSpec,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor | None,
    family: StateCollection,
    *,
    seed: int,
    n_outer_pilot: int = 256,
    target_rel_norm: float = 0.1,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Two-pilot frozen log_scales so initial ||F_i|| ~ target_rel_norm * ||Z^0_i||."""
    dev = torch.device(device)
    pol = build_case_rank_measure(
        spec, ref, anchor, n_outer=n_outer_pilot, include_core=False, rank_start=0
    )
    q_fam = QProjectedFamily(family, ref)
    m = int(family.n_states)

    def _est_norms(pilot_idx: int, ell_t: torch.Tensor) -> torch.Tensor:
        key = stream_seed(
            {"stream": "phase1_pilot", "case": spec.case_id, "seed": seed, "idx": pilot_idx}
        )
        bat = pol.draw(ref.space, key, device=dev)
        w = (-bat.log_measure.to(torch.float64)).exp()
        with torch.no_grad():
            vals = eval_scaled_amplitudes(q_fam, bat.configurations, ell_t)
            return (w[:, None] * (vals.conj() * vals).real).sum(dim=0).sqrt().clamp(min=1e-14)

    raw_norms = _est_norms(0, torch.zeros(m, dtype=torch.float64, device=dev))
    if anchor is not None:
        z0_norms = torch.linalg.vector_norm(anchor.values.to(dev), dim=0).clamp(min=1e-14)
        target_norms = float(target_rel_norm) * z0_norms
    else:
        z0_norms = torch.ones(m, dtype=torch.float64, device=dev)
        target_norms = torch.ones(m, dtype=torch.float64, device=dev)

    ell = (raw_norms / target_norms).log().detach()
    check_norms = _est_norms(1, ell)
    return (
        ell,
        check_norms,
        {
            "raw_pilot0_norms": [float(v) for v in raw_norms.cpu().tolist()],
            "z0_norms": [float(v) for v in z0_norms.cpu().tolist()],
            "target_norms": [float(v) for v in target_norms.cpu().tolist()],
            "pilot1_check_norms": [float(v) for v in check_norms.cpu().tolist()],
            "log_scales": [float(v) for v in ell.cpu().tolist()],
        },
    )


@dataclass
class Phase2StepRecord:
    attempt: int
    accepted: bool
    loss: float
    d_norm: float
    eta_eff: float
    applied_eta: float
    realized_displacement: float
    seconds: float
    step_check: dict[str, Any] | None
    diagnostics: dict[str, Any]


class Phase2NWOTrainer:
    """Unified Phase 2 NWO trainer supporting P1, P1_eng, ablations, and full P2."""

    def __init__(
        self,
        spec: CaseSpec,
        H,
        reference: NWOReference,
        block: NWOBlock,
        family: StateCollection,
        log_scales: torch.Tensor,
        pilot_z_norms: torch.Tensor,
        *,
        seed: int,
        anchor: NWOAnalyticAnchor | None = None,
        # Algorithm switches (Track A & B1)
        use_preconditioner: bool = True,
        refresh_mode: str = "UV",  # "U_only" or "UV"
        step_controller: str = "variational",  # "fixed_ladder" or "variational"
        use_mixture: bool = True,
        mixture_weights: tuple[float, float, float, float] = (0.20, 0.35, 0.25, 0.20),
        lagged_update_period: int = 5,
        lagged_max_entries: int = 4096,
        # Engineering switches (Track B2)
        use_anchor_cache: bool = True,
        anchor_cache_max_entries: int = 131072,
        deduplicate_centers: bool = True,
        batched_audit_panels: bool = True,
        panel_batch_size: int = 8,
        # Training & audit budgets
        train_outer: int = 1024,
        audit_outer: int = 2048,
        action_method: str = "semistochastic",
        threshold: float = 0.02,
        train_weak_draws: int = 128,
        audit_weak_draws: int = 256,
        lr: float = 0.5,
        relative_ridge: float = 0.002,
        damping_denom: int = 256,
        min_ridge: float = 1e-12,
        max_param_step: float = 1.2,
        max_rel_tangent_step: float = 0.33,
        step_check_period: int = 5,
        step_check_groups: int = 4,
        step_check_outer: int = 256,
        step_check_scales: Sequence[float] = (1.0, 0.5, 0.25),
        refresh_period: int = 40,
        refresh_groups: int = 4,
        max_v_cond: float = 1e3,
        solver_budget_bytes: int | None = None,
        jacobian_chunk_size: int = 64,
        forward_chunk_size: int = 1024,
        device: str | torch.device = "cpu",
    ) -> None:
        if spec.non_enumerative_required and action_method != "semistochastic":
            raise ValueError(f"{spec.case_id} requires action_method='semistochastic'")
        if refresh_mode not in ("U_only", "UV"):
            raise ValueError(f"refresh_mode must be 'U_only' or 'UV', got {refresh_mode!r}")
        if step_controller not in ("fixed_ladder", "variational"):
            raise ValueError("step_controller must be 'fixed_ladder' or 'variational'")

        self.spec = spec
        self.device = torch.device(device)
        self.H = H
        self.reference = reference.to(self.device)
        self.block = block.to(self.device)
        self.anchor = None if anchor is None else anchor.to(self.device)
        self.family = family.to(self.device)
        self.q_family = QProjectedFamily(self.family, self.reference)
        self.sharing_info = verify_disjoint_parameters(self.family)
        self.layout = RealParameterLayout(self.family)
        self.n_heads = int(self.family.n_states)
        if self.n_heads != self.block.n_roots:
            raise ValueError(
                f"family n_states={self.n_heads} != block n_roots={self.block.n_roots}"
            )

        self.seed = int(seed)
        self.log_scales = log_scales.to(device=self.device, dtype=torch.float64).detach().clone()
        self.pilot_z_norm = float(torch.linalg.vector_norm(pilot_z_norms.to(torch.float64)).item())

        self.use_preconditioner = bool(use_preconditioner)
        self.refresh_mode = str(refresh_mode)
        self.step_controller = str(step_controller)
        self.use_mixture = bool(use_mixture)
        self.mixture_weights = tuple(float(v) for v in mixture_weights)
        self.lagged_update_period = int(lagged_update_period)
        self.use_anchor_cache = bool(use_anchor_cache)
        self.deduplicate_centers = bool(deduplicate_centers)
        self.batched_audit_panels = bool(batched_audit_panels)
        self.panel_batch_size = int(panel_batch_size)

        self.train_outer = int(train_outer)
        self.audit_outer = int(audit_outer)
        self.action_method = str(action_method)
        self.threshold = float(threshold)
        self.train_weak_draws = int(train_weak_draws)
        self.audit_weak_draws = int(audit_weak_draws)
        self.lr = float(lr)
        self.relative_ridge = float(relative_ridge)
        self.damping_denom = int(damping_denom)
        self.min_ridge = float(min_ridge)
        self.max_param_step = float(max_param_step)
        self.max_rel_tangent_step = float(max_rel_tangent_step)
        self.step_check_period = int(step_check_period)
        self.step_check_groups = int(step_check_groups)
        self.step_check_outer = int(step_check_outer)
        self.step_check_scales = tuple(float(v) for v in step_check_scales)
        self.refresh_period = int(refresh_period)
        self.refresh_groups = int(refresh_groups)
        self.max_v_cond = float(max_v_cond)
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
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.refresh_count = 0
        self.refresh_rejections = 0
        self._just_refreshed = False

        # AnchorActionCache (bounded deterministic, rank-distance pruned).
        self.anchor_cache: AnchorActionCache | None = (
            AnchorActionCache.from_anchor(
                self.reference,
                self.anchor,
                pivot_row=self.spec.rhf_row,
                max_entries=int(anchor_cache_max_entries),
                device=self.device,
            )
            if (self.use_anchor_cache and self.anchor is not None)
            else None
        )

        # Bounded lagged residual table (only updated AFTER a step commits!).
        self.lagged_table: LaggedResidualTable | None = (
            LaggedResidualTable(
                self.spec.rhf_row,
                max_entries_per_rank=int(lagged_max_entries),
                decay=0.85,
                ranks=(0, 1, 2, 3, 4),
            )
            if self.use_mixture
            else None
        )

        self._rebuild_train_policy()
        self.step_check_policy = build_case_rank_measure(
            self.spec,
            self.reference,
            self.anchor,
            n_outer=self.step_check_outer,
            include_core=False,
            rank_start=0,
        )
        self.audit_policy = build_case_rank_measure(
            self.spec,
            self.reference,
            self.anchor,
            n_outer=self.audit_outer,
            include_core=True,
            rank_start=0,
        )

        # Independent RNG streams per phase.
        self.train_edge_rng = torch.Generator(device=self.device)
        self.train_edge_rng.manual_seed(
            stream_seed({"stream": "p2_train_edge", "case": self.spec.case_id, "seed": self.seed})
        )
        self.step_check_edge_rng = torch.Generator(device=self.device)
        self.step_check_edge_rng.manual_seed(
            stream_seed(
                {"stream": "p2_stepcheck_edge", "case": self.spec.case_id, "seed": self.seed}
            )
        )
        self.refresh_edge_rng = torch.Generator(device=self.device)
        self.refresh_edge_rng.manual_seed(
            stream_seed({"stream": "p2_refresh_edge", "case": self.spec.case_id, "seed": self.seed})
        )

        self.workload = {
            "train_centers": 0,
            "train_distinct_centers": 0,
            "train_anchor_candidate_edges": 0,
            "train_anchor_hits": 0,
            "train_weak_draws_requested": 0,
            "step_check_centers": 0,
            "refresh_centers": 0,
        }

    def _rebuild_train_policy(self) -> None:
        mw = self.mixture_weights if self.use_mixture else None
        self.train_policy = build_case_rank_measure(
            self.spec,
            self.reference,
            self.anchor,
            n_outer=self.train_outer,
            include_core=False,
            block=self.block if self.use_mixture else None,
            lagged_table=self.lagged_table if self.use_mixture else None,
            rank_start=0,
            mixture_weights=mw,
        )

    def _eval_anchor_action(self, x: torch.Tensor) -> tuple[torch.Tensor | None, dict[str, int]]:
        if self.anchor is None:
            return None, {"n_centers": len(x), "n_candidate_edges": 0, "n_anchor_hits": 0}
        if self.anchor_cache is not None:
            return self.anchor_cache.evaluate(
                self.H,
                self.anchor.keys,
                self.anchor.values,
                x,
                hamiltonian_digest=self.reference.hamiltonian_digest,
                anchor_digest=self.anchor.digest,
                chunk_size=min(256, self.forward_chunk_size),
            )
        return anchor_action_on_rows(
            self.H,
            self.anchor.keys,
            self.anchor.values,
            x,
            chunk_size=min(256, self.forward_chunk_size),
        )

    def _snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "model": FrozenSnapshot(self.family),
            "grads": [
                None if p.grad is None else p.grad.detach().clone()
                for p in self.family.parameters()
            ],
            "optimizer": deepcopy(self.optimizer.state_dict()),
            "train_edge_rng": self.train_edge_rng.get_state().clone(),
            "step_check_edge_rng": self.step_check_edge_rng.get_state().clone(),
            "refresh_edge_rng": self.refresh_edge_rng.get_state().clone(),
            "cpu_rng": torch.get_rng_state().clone(),
            "attempt": self.attempt,
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "refresh_count": self.refresh_count,
            "refresh_rejections": self.refresh_rejections,
            "just_refreshed": self._just_refreshed,
            "block": self.block,
        }
        if self.device.type == "cuda":
            snap["cuda_rng"] = torch.cuda.get_rng_state(self.device).clone()
        return snap

    def _restore(self, snap: dict[str, Any], *, keep_attempt_and_rng: bool = False) -> None:
        snap["model"].restore()
        for p, g in zip(self.family.parameters(), snap["grads"], strict=True):
            p.grad = None if g is None else g.clone()
        if hasattr(self.optimizer, "state") and isinstance(self.optimizer.state, dict):
            self.optimizer.state.clear()
        self.optimizer.load_state_dict(deepcopy(snap["optimizer"]))
        self.block = snap["block"]
        if not keep_attempt_and_rng:
            self.train_edge_rng.set_state(
                snap["train_edge_rng"].to(device="cpu", dtype=torch.uint8)
            )
            self.step_check_edge_rng.set_state(
                snap["step_check_edge_rng"].to(device="cpu", dtype=torch.uint8)
            )
            self.refresh_edge_rng.set_state(
                snap["refresh_edge_rng"].to(device="cpu", dtype=torch.uint8)
            )
            torch.set_rng_state(snap["cpu_rng"].clone())
            if "cuda_rng" in snap:
                torch.cuda.set_rng_state(snap["cuda_rng"].clone(), self.device)
            self.attempt = int(snap["attempt"])
            self.accepted_steps = int(snap["accepted_steps"])
            self.rejected_steps = int(snap["rejected_steps"])
            self.refresh_count = int(snap["refresh_count"])
            self.refresh_rejections = int(snap["refresh_rejections"])
            self._just_refreshed = bool(snap["just_refreshed"])

    def _midpoint_step_check(
        self,
        snap_before: dict[str, Any],
        global_dir: torch.Tensor,
        eta_eff: float,
        next_attempt: int,
    ) -> tuple[float | None, dict[str, Any]]:
        """Independent midpoint/chord finite-step check for Y = Z V."""
        panels = []
        for g in range(self.step_check_groups):
            k_c = stream_seed(
                {
                    "stream": "p2_stepcheck_c",
                    "case": self.spec.case_id,
                    "seed": self.seed,
                    "att": next_attempt,
                    "g": g,
                }
            )
            bat, _ = self.step_check_policy.draw_with_metadata(
                self.reference.space, k_c, device=self.device
            )
            panels.append(bat)
            self.workload["step_check_centers"] += len(bat.configurations)

        edge_state_base = self.step_check_edge_rng.get_state().clone()
        V_t = self.block.effective_V()
        sigma = self.block.sigma
        base_data = []
        with torch.no_grad():
            for bat in panels:
                x = bat.configurations
                w = (-bat.log_measure.to(torch.float64)).exp()
                f_old = eval_scaled_amplitudes(self.q_family, x, self.log_scales)
                z0 = (
                    self.anchor.lookup(self.reference.space, x).to(f_old.dtype)
                    if self.anchor is not None
                    else None
                )
                z_old = f_old if z0 is None else (z0 + f_old)
                hz0, _ = self._eval_anchor_action(x)
                hf_old = apply_operator(
                    self.H,
                    self.q_family,
                    x,
                    log_scale=self.log_scales.reshape(1, -1),
                    chunk_size=self.forward_chunk_size,
                    method=self.action_method,
                    threshold=self.threshold,
                    n_draws=self.train_weak_draws,
                    generator=self.step_check_edge_rng,
                )
                hz_old = hf_old if hz0 is None else (hz0.to(hf_old.dtype) + hf_old)
                y_old = z_old @ V_t.to(z_old.dtype)
                hy_old = hz_old @ V_t.to(hz_old.dtype)
                r_x = self.block.source(x).to(y_old.dtype)
                r_eq_old = r_x + hy_old - y_old * sigma.to(y_old.dtype)[None, :]
                base_data.append((x, w, f_old, y_old, hy_old, hz0, r_eq_old))

        edge_state_after = self.step_check_edge_rng.get_state().clone()
        trials: list[dict[str, Any]] = []

        def _eval_scale(cand_eta: float, label: str) -> dict[str, Any]:
            snap_before["model"].restore()
            with torch.no_grad():
                for p, dp in zip(
                    self.layout.parameters,
                    self.layout.unflatten(cand_eta * global_dir),
                    strict=True,
                ):
                    p.sub_(dp)
            self.step_check_edge_rng.set_state(edge_state_base.to(device="cpu", dtype=torch.uint8))
            g_dl, g_s, g_c = [], [], []
            with torch.no_grad():
                for x, w, f_old, y_old, hy_old, hz0, r_eq_old in base_data:
                    f_new = eval_scaled_amplitudes(self.q_family, x, self.log_scales)
                    dz = f_new - f_old
                    dy = dz @ V_t.to(dz.dtype)
                    hf_new = apply_operator(
                        self.H,
                        self.q_family,
                        x,
                        log_scale=self.log_scales.reshape(1, -1),
                        chunk_size=self.forward_chunk_size,
                        method=self.action_method,
                        threshold=self.threshold,
                        n_draws=self.train_weak_draws,
                        generator=self.step_check_edge_rng,
                    )
                    hz_new = hf_new if hz0 is None else (hz0.to(hf_new.dtype) + hf_new)
                    hy_new = hz_new @ V_t.to(hz_new.dtype)
                    hdy = hy_new - hy_old
                    kdy = hdy - dy * sigma.to(dy.dtype)[None, :]
                    s_g = float((w[:, None] * (dy.conj() * r_eq_old).real).sum().item())
                    c_g = float((w[:, None] * (dy.conj() * kdy).real).sum().item())
                    g_s.append(s_g)
                    g_c.append(c_g)
                    g_dl.append(s_g + 0.5 * c_g)
            arr = np.asarray(g_dl, dtype=np.float64)
            mean_dl = float(arr.mean())
            se_dl = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
            mean_s = float(np.mean(g_s))
            mean_c = float(np.mean(g_c))
            passed = bool(np.isfinite(mean_dl) and (mean_dl + se_dl < 0.0))
            rec = {
                "label": label,
                "cand_eta": float(cand_eta),
                "mean_dL": mean_dl,
                "se_dL": se_dl,
                "mean_linear": mean_s,
                "mean_curv": mean_c,
                "passed": passed,
            }
            trials.append(rec)
            return rec

        chosen_eta: float | None = None
        if self.step_controller == "variational":
            t1 = _eval_scale(eta_eff, "eta_eff")
            if t1["passed"]:
                # Check if chord quadratic predicts a meaningfully better damped step when over-curved.
                if t1["mean_linear"] < 0.0 and t1["mean_curv"] > 0.0:
                    alpha_opt = -t1["mean_linear"] / t1["mean_curv"]
                    if 0.25 <= alpha_opt < 0.75:
                        t_opt = _eval_scale(float(alpha_opt * eta_eff), "chord_opt")
                        if t_opt["passed"] and t_opt["mean_dL"] < t1["mean_dL"]:
                            chosen_eta = t_opt["cand_eta"]
                if chosen_eta is None:
                    chosen_eta = t1["cand_eta"]
            else:
                # If linear term is descent and curvature positive, try chord optimal first!
                if t1["mean_linear"] < 0.0 and t1["mean_curv"] > 0.0:
                    alpha_opt = float(np.clip(-t1["mean_linear"] / t1["mean_curv"], 0.125, 0.75))
                    t_opt = _eval_scale(alpha_opt * eta_eff, "chord_opt")
                    if t_opt["passed"]:
                        chosen_eta = t_opt["cand_eta"]
                if chosen_eta is None:
                    for sc in self.step_check_scales[1:]:
                        tr = _eval_scale(float(sc) * eta_eff, f"scale_{sc}")
                        if tr["passed"]:
                            chosen_eta = tr["cand_eta"]
                            break
        else:
            for sc in self.step_check_scales:
                tr = _eval_scale(float(sc) * eta_eff, f"scale_{sc}")
                if tr["passed"]:
                    chosen_eta = tr["cand_eta"]
                    break

        snap_before["model"].restore()
        self.step_check_edge_rng.set_state(edge_state_after.to(device="cpu", dtype=torch.uint8))
        return chosen_eta, {"checked": True, "chosen_eta": chosen_eta, "trials": trials}

    def step(self) -> Phase2StepRecord:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        snap = self._snapshot()
        next_attempt = self.attempt + 1

        try:
            c_key = stream_seed(
                {
                    "stream": "p2_train_center",
                    "case": self.spec.case_id,
                    "seed": self.seed,
                    "att": next_attempt,
                    "v": self.block.version,
                }
            )
            batch, meta = self.train_policy.draw_with_metadata(
                self.reference.space, c_key, device=self.device
            )
            x = batch.configurations
            w = (-batch.log_measure.to(torch.float64)).exp()
            sqrt_w = w.sqrt()
            outside = (~self.reference.is_core_mask(x)) & (w > 0.0)
            V_t = self.block.effective_V()

            with torch.no_grad():
                f_x = torch.cat(
                    [
                        eval_scaled_amplitudes(
                            self.q_family, x[s : s + self.forward_chunk_size], self.log_scales
                        )
                        for s in range(0, len(x), self.forward_chunk_size)
                    ],
                    dim=0,
                )
                hf = apply_operator(
                    self.H,
                    self.q_family,
                    x,
                    log_scale=self.log_scales.reshape(1, -1),
                    chunk_size=self.forward_chunk_size,
                    method=self.action_method,
                    threshold=self.threshold,
                    n_draws=self.train_weak_draws,
                    generator=self.train_edge_rng,
                )
                hz0_x, anc_st = self._eval_anchor_action(x)
                if self.anchor is not None:
                    z0_x = self.anchor.lookup(self.reference.space, x).to(f_x.dtype)
                    z_x = z0_x + f_x
                    assert hz0_x is not None
                    hz_x = hz0_x.to(hf.dtype) + hf
                else:
                    z_x = f_x
                    hz_x = hf

                # Y = Z V, H Y = (H Z) V
                y_state = z_x @ V_t.to(z_x.dtype)
                hy_state = hz_x @ V_t.to(hz_x.dtype)
                r_src = self.block.source(x).to(y_state.dtype)
                k_y = hy_state - y_state * self.block.sigma.to(y_state.dtype)[None, :]
                res_raw = (k_y + r_src).masked_fill(~outside[:, None], 0.0)

                yw = y_state * sqrt_w.to(y_state.dtype)[:, None]
                total_loss = float(
                    (w[:, None] * (y_state.conj() * (0.5 * k_y + r_src)).real).sum().item()
                )
                total_y2 = float((yw.conj() * yw).real.sum().item())

                if self.use_preconditioner:
                    bar_d = pattern_mean_diagonal(self.H, x)
                    diag_precond = bar_d[:, None] - self.block.sigma[None, :]
                    if bool(outside.any().item()):
                        min_d = float(diag_precond[outside].min().item())
                        if not np.isfinite(min_d) or min_d <= 1e-6:
                            raise ValueError(
                                f"unsafe preconditioner denominator min(bar_D - sigma)={min_d:.3e}"
                            )
                    # Replace core entries with 1.0 (masked out anyway) so M is finite everywhere.
                    diag_precond = torch.where(
                        outside[:, None], diag_precond, torch.ones_like(diag_precond)
                    )
                else:
                    diag_precond = torch.ones(
                        (len(x), self.n_heads), dtype=torch.float64, device=self.device
                    )

                metric_M, pullback_G = nwo_block_jacobi_metric_and_pullback(
                    res_raw, diag_precond, self.block.V
                )

            self.workload["train_centers"] += int(len(x))
            self.workload["train_distinct_centers"] += int(meta["n_unique_rows"])
            self.workload["train_anchor_candidate_edges"] += int(anc_st["n_candidate_edges"])
            self.workload["train_anchor_hits"] += int(anc_st["n_anchor_hits"])
            if self.action_method == "semistochastic":
                self.workload["train_weak_draws_requested"] += int(len(x) * self.train_weak_draws)

            global_dir = torch.zeros(
                self.layout.n_parameters, dtype=torch.float64, device=self.device
            )
            dz_w_cols: list[torch.Tensor] = []
            head_diags = []
            is_c_res = bool(res_raw.is_complex())

            for i in range(self.n_heads):
                if self.use_preconditioner or self.deduplicate_centers or self.block.V is not None:
                    design_i, target_i, sqrt_m_i, _ = build_nwo_preconditioned_design_and_target(
                        self.head_models[i],
                        x,
                        w,
                        outside,
                        self.log_scales[i : i + 1],
                        self.head_layouts[i],
                        metric_col=metric_M[:, i],
                        pullback_col=pullback_G[:, i],
                        space=self.reference.space,
                        force_complex=is_c_res,
                        chunk_size=self.jacobian_chunk_size,
                        deduplicate_centers=self.deduplicate_centers,
                    )
                else:
                    # Exact Phase 1 unpreconditioned, undeduplicated path.
                    y_i = realify_residual(
                        (res_raw[:, i : i + 1]) * sqrt_w.to(res_raw.dtype)[:, None]
                    )
                    design_i = build_nwo_design_matrix(
                        self.head_models[i],
                        x,
                        sqrt_w,
                        outside,
                        self.log_scales[i : i + 1],
                        self.head_layouts[i],
                        n_columns=1,
                        force_complex=is_c_res,
                        chunk_size=self.jacobian_chunk_size,
                    )
                    target_i = y_i
                    sqrt_m_i = torch.ones(len(x), dtype=torch.float64, device=self.device)

                force_i = design_i.T @ target_i
                x_frob2 = float((design_i * design_i).sum().item())
                ridge = max(
                    self.min_ridge, self.relative_ridge * x_frob2 / float(self.damping_denom)
                )
                tang_i = build_nwo_tangent_operator(
                    design_i,
                    layout=self.head_layouts[i],
                    parallel=SampleParallel(),
                    residual_shape=(design_i.shape[0] // (2 if is_c_res else 1), 1),
                    complex_residual=is_c_res,
                    design_peak_bytes=nwo_design_memory_bytes(
                        max(1, design_i.shape[0] // (2 if is_c_res else 1)),
                        1,
                        self.head_layouts[i].n_parameters,
                        is_complex=is_c_res,
                        chunk_size=self.jacobian_chunk_size,
                    ),
                )
                sol = solve_natural_gradient(
                    MinSR(diag_shift=ridge, memory_budget_bytes=self.solver_budget_bytes),
                    force=force_i,
                    tangent=tang_i,
                    target=target_i,
                    parallel=SampleParallel(),
                    memory_budget_bytes=self.solver_budget_bytes,
                )
                d_i, rel_res = _verify_primal_solve(
                    design_i, target_i, force_i, sol.direction, ridge
                )
                dz_w_i = unpreconditioned_tangent_change(
                    design_i, d_i, sqrt_m_i, is_complex=is_c_res
                )
                dz_w_cols.append(dz_w_i)
                tang_i.release_cache()

                pos = 0
                for s_i, e_i in self.head_slices[i]:
                    w_p = e_i - s_i
                    global_dir[s_i:e_i] = d_i[pos : pos + w_p]
                    pos += w_p
                head_diags.append(
                    {
                        "head": i,
                        "n_design_rows": int(design_i.shape[0]),
                        "ridge": ridge,
                        "force_norm": float(torch.linalg.vector_norm(force_i).item()),
                        "dir_norm": float(torch.linalg.vector_norm(d_i).item()),
                        "primal_rel_res": rel_res,
                    }
                )

            # Unpreconditioned physical tangent change ||sqrt(w) (J d) V||_F!
            if dz_w_cols and len(dz_w_cols[0]) > 0:
                dz_w = torch.stack(dz_w_cols, dim=1)  # [N_ext, m]
                dy_w = dz_w @ V_t.to(dz_w.dtype)
                total_dy2 = float((dy_w.conj() * dy_w).real.sum().item())
            else:
                total_dy2 = 0.0

            d_norm = float(torch.linalg.vector_norm(global_dir).item())
            eta_eff, clip_info = _compute_bounded_step_scale(
                lr=self.lr,
                d_norm=d_norm,
                xd_norm=float(np.sqrt(max(0.0, total_dy2))),
                z_norm=float(np.sqrt(max(0.0, total_y2))),
                pilot_z_norm=self.pilot_z_norm,
                max_param_step=self.max_param_step,
                max_rel_tangent_step=self.max_rel_tangent_step,
            )

            need_check = self.step_check_period > 0 and (
                self._just_refreshed or (next_attempt % self.step_check_period == 0)
            )
            step_check_info: dict[str, Any] | None = None
            applied_eta = eta_eff
            if need_check:
                chosen_eta, step_check_info = self._midpoint_step_check(
                    snap, global_dir, eta_eff, next_attempt
                )
                if chosen_eta is None:
                    self._restore(snap, keep_attempt_and_rng=True)
                    self.attempt = next_attempt
                    self.rejected_steps += 1
                    self._just_refreshed = False
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    return Phase2StepRecord(
                        attempt=self.attempt,
                        accepted=False,
                        loss=total_loss,
                        d_norm=d_norm,
                        eta_eff=eta_eff,
                        applied_eta=0.0,
                        realized_displacement=0.0,
                        seconds=perf_counter() - t0,
                        step_check=step_check_info,
                        diagnostics={
                            "clip": clip_info,
                            "heads": head_diags,
                            "block_version": self.block.version,
                        },
                    )
                applied_eta = chosen_eta

            self.optimizer.zero_grad(set_to_none=True)
            scaled_dir = applied_eta * global_dir
            dir_tensors = self.layout.unflatten(scaled_dir)
            if not bool(finite_direction(scaled_dir, dir_tensors).item()):
                raise RuntimeError("nonfinite scaled update direction")
            apply_direction(self.optimizer, self.layout.parameters, dir_tensors)
            _validate_finite_model_and_optimizer(self.family, self.optimizer)
            disp = float(snap["model"].displacement_norm().item())
            if not np.isfinite(disp):
                raise RuntimeError("nonfinite realized displacement")

            self.attempt = next_attempt
            self.accepted_steps += 1
            self._just_refreshed = False

            # Update lagged residual table strictly AFTER step commits!
            if self.lagged_table is not None:
                res_scores = (res_raw.conj() * res_raw).real.sum(dim=1).detach()
                self.lagged_table.update(self.reference.space, x, res_scores, outside_mask=outside)
                if self.lagged_update_period > 0 and (
                    self.accepted_steps % self.lagged_update_period == 0
                ):
                    self._rebuild_train_policy()

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return Phase2StepRecord(
                attempt=self.attempt,
                accepted=True,
                loss=total_loss,
                d_norm=d_norm,
                eta_eff=eta_eff,
                applied_eta=applied_eta,
                realized_displacement=disp,
                seconds=perf_counter() - t0,
                step_check=step_check_info,
                diagnostics={
                    "clip": clip_info,
                    "heads": head_diags,
                    "block_version": self.block.version,
                },
            )
        except BaseException:
            self._restore(snap, keep_attempt_and_rng=False)
            raise

    def maybe_refresh(self, *, total_attempts: int) -> dict[str, Any]:
        if (
            self.refresh_period <= 0
            or self.attempt <= 0
            or self.attempt >= total_attempts
            or (self.attempt % self.refresh_period) != 0
        ):
            return {"triggered": False}

        t0 = perf_counter()
        try:

            def _draw_panels(tag: str, n_p: int) -> list[MeasureBatch]:
                out = []
                for g in range(n_p):
                    k = stream_seed(
                        {
                            "stream": f"p2_refresh_{tag}",
                            "case": self.spec.case_id,
                            "seed": self.seed,
                            "att": self.attempt,
                            "rf": self.refresh_count,
                            "g": g,
                        }
                    )
                    bat, _ = self.audit_policy.draw_with_metadata(
                        self.reference.space, k, device=self.device
                    )
                    self.workload["refresh_centers"] += len(bat.configurations)
                    out.append(bat)
                return out

            pa1 = _draw_panels("a1", self.refresh_groups)
            pa2 = _draw_panels("a2", self.refresh_groups)
            pb = _draw_panels("b", self.refresh_groups)
            pc = _draw_panels("c", 2)

            aud = audit_nwo_abc(
                self.H,
                reference=self.reference,
                states=self.family,
                log_scales=self.log_scales,
                n_roots=self.n_heads,
                panels_a1=pa1,
                panels_a2=pa2,
                panels_b=pb,
                panels_c=pc,
                anchor=self.anchor,
                anchor_cache=self.anchor_cache,
                batched_panels=self.batched_audit_panels,
                panel_batch_size=self.panel_batch_size,
                action_method=self.action_method,
                threshold=self.threshold,
                n_draws=self.audit_weak_draws,
                generators={
                    "A1": self.refresh_edge_rng,
                    "A2": self.refresh_edge_rng,
                    "B": self.refresh_edge_rng,
                    "C_edges": self.refresh_edge_rng,
                },
                n_guard=self.spec.n_guard,
                chunk_size=self.forward_chunk_size,
            )
            if aud["status"] != "ok" or aud.get("coefficients") is None:
                self.refresh_rejections += 1
                return {
                    "triggered": True,
                    "accepted": False,
                    "status": "refresh_rejected",
                    "reason": f"a1_a2_{aud['reason']}",
                    "seconds": perf_counter() - t0,
                }

            coeff = torch.from_numpy(aud["coefficients"]).to(
                device=self.device, dtype=self.reference.dtype
            )
            c_p = coeff[: self.reference.p, :]
            c_z = coeff[self.reference.p :, :]
            u_matched, v_matched, perm, min_sv, min_ov, v_cond, ok, reason = match_refreshed_uv(
                self.block.U,
                c_p,
                c_z,
                max_v_cond=self.max_v_cond,
                check_v=(self.refresh_mode == "UV"),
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
                    "v_cond": v_cond,
                    "seconds": perf_counter() - t0,
                }

            new_e = torch.tensor(
                [aud["B_energies_Eh"][i] for i in perm], dtype=torch.float64, device=self.device
            )
            new_v = v_matched if self.refresh_mode == "UV" else None
            new_block = self.reference.from_ritz_update(
                u_matched,
                new_e,
                V=new_v,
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

            self.block = new_block
            self.refresh_count += 1
            self._just_refreshed = True
            if self.use_mixture:
                self._rebuild_train_policy()
            return {
                "triggered": True,
                "accepted": True,
                "status": "refreshed",
                "refresh_mode": self.refresh_mode,
                "block_version": self.block.version,
                "min_singular": min_sv,
                "min_overlap": min_ov,
                "v_cond": v_cond,
                "new_energies_Eh": [float(v) for v in new_e.detach().cpu().tolist()],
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

    def run_abc_audit(
        self,
        *,
        audit_tag: str,
        a1_groups: int = 8,
        a2_groups: int = 8,
        b_groups: int = 16,
        c_groups: int = 32,
        looks: int = 1,
        with_repeat_a1: bool = True,
        zero_network: bool = False,
    ) -> dict[str, Any]:
        """Run full independent A1/A2/B/C unbiased audit (or pure F=0 anchor baseline)."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()

        def _draw(stream_name: str, count: int) -> list[MeasureBatch]:
            out = []
            for g in range(count):
                k = stream_seed(
                    {
                        "stream": f"p2_audit_{audit_tag}_{stream_name}",
                        "case": self.spec.case_id,
                        "seed": self.seed,
                        "att": self.attempt,
                        "g": g,
                    }
                )
                bat, _ = self.audit_policy.draw_with_metadata(
                    self.reference.space, k, device=self.device
                )
                out.append(bat)
            return out

        def _gen(stream_name: str) -> torch.Generator:
            g = torch.Generator(device=self.device)
            g.manual_seed(
                stream_seed(
                    {
                        "stream": f"p2_audit_edge_{audit_tag}_{stream_name}",
                        "case": self.spec.case_id,
                        "seed": self.seed,
                        "att": self.attempt,
                    }
                )
            )
            return g

        pa1 = _draw("A1_1", a1_groups)
        pa1_rep = _draw("A1_2", a1_groups) if with_repeat_a1 else None
        pa2 = _draw("A2", a2_groups)
        pb = _draw("B", b_groups)
        pc = _draw("C", c_groups)

        if zero_network:

            class _ZeroFamily(torch.nn.Module):
                n_states = self.n_heads
                real_amplitudes = True

                def forward(self, x_in: torch.Tensor) -> torch.Tensor:
                    return torch.full(
                        (len(x_in), self.n_states),
                        -torch.inf,
                        dtype=torch.float64,
                        device=x_in.device,
                    )

                def amplitude(self, x_in: torch.Tensor, *, log_scale=0.0) -> torch.Tensor:
                    return torch.zeros(
                        (len(x_in), self.n_states), dtype=torch.float64, device=x_in.device
                    )

            eval_states: torch.nn.Module = _ZeroFamily()
            eval_scales = torch.zeros(self.n_heads, dtype=torch.float64, device=self.device)
        else:
            eval_states = self.family
            eval_scales = self.log_scales

        res = audit_nwo_abc(
            self.H,
            reference=self.reference,
            states=eval_states,
            log_scales=eval_scales,
            n_roots=self.n_heads,
            panels_a1=pa1,
            panels_a1_repeat=pa1_rep,
            panels_a2=pa2,
            panels_b=pb,
            panels_c=pc,
            anchor=self.anchor,
            anchor_cache=self.anchor_cache,
            batched_panels=self.batched_audit_panels,
            panel_batch_size=self.panel_batch_size,
            action_method=self.action_method,
            threshold=self.threshold,
            n_draws=self.audit_weak_draws,
            generators={
                "A1": _gen("A1_1"),
                "A1_repeat": _gen("A1_2"),
                "A2": _gen("A2"),
                "B": _gen("B"),
                "C_edges": _gen("C_edges"),
                "C_edges_2": _gen("C_edges_2"),
            },
            n_guard=self.spec.n_guard,
            looks=int(looks),
            chunk_size=self.forward_chunk_size,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        res["audit_seconds"] = perf_counter() - t0
        return res

    def save_checkpoint(
        self,
        path: Path,
        *,
        width: int = 32,
        sets: int = 3,
        a_coefficients: np.ndarray | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "schema": "nwo.phase2.checkpoint.v1",
            "case_id": self.spec.case_id,
            "seed": self.seed,
            "width": int(width),
            "sets": int(sets),
            "use_anchor": self.anchor is not None,
            "anchor_digest": None if self.anchor is None else self.anchor.digest,
            "hamiltonian_digest": self.reference.hamiltonian_digest,
            "reference_digest": self.reference.digest,
            "attempt": self.attempt,
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "refresh_count": self.refresh_count,
            "refresh_rejections": self.refresh_rejections,
            "just_refreshed": self._just_refreshed,
            "model_state_dict": {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in self.family.state_dict().items()
            },
            "model_digest": model_parameter_digest(self.family),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "log_scales": self.log_scales.cpu(),
            "pilot_z_norm": self.pilot_z_norm,
            "block": {
                "U": self.block.U.cpu(),
                "V": None if self.block.V is None else self.block.V.cpu(),
                "energies": self.block.energies.cpu(),
                "downshift": self.block.downshift,
                "version": self.block.version,
                "digest": self.block.digest,
            },
            "lagged_table": None if self.lagged_table is None else self.lagged_table.state_dict(),
            "train_edge_rng": self.train_edge_rng.get_state().cpu(),
            "step_check_edge_rng": self.step_check_edge_rng.get_state().cpu(),
            "refresh_edge_rng": self.refresh_edge_rng.get_state().cpu(),
            "A_coefficients": None if a_coefficients is None else a_coefficients.tolist(),
        }
        atomic_torch_save(path, payload)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema") not in ("nwo.phase2.checkpoint.v1", "nwo.phase1.checkpoint.v1"):
            raise ValueError(f"Unsupported checkpoint schema: {payload.get('schema')!r}")
        if payload["reference_digest"] != self.reference.digest:
            raise ValueError("checkpoint reference_digest mismatch")
        if payload["anchor_digest"] != (None if self.anchor is None else self.anchor.digest):
            raise ValueError("checkpoint anchor_digest mismatch")
        self.family.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.log_scales = payload["log_scales"].to(device=self.device, dtype=torch.float64)
        self.pilot_z_norm = float(payload["pilot_z_norm"])
        blk = payload["block"]
        v_raw = blk.get("V")
        self.block = self.reference.from_ritz_update(
            blk["U"].to(self.device),
            blk["energies"].to(self.device),
            V=None if v_raw is None else v_raw.to(self.device),
            downshift=float(blk["downshift"]),
            version=int(blk["version"]),
        )
        if self.lagged_table is not None and payload.get("lagged_table") is not None:
            self.lagged_table.load_state_dict(payload["lagged_table"])
            self._rebuild_train_policy()
        self.attempt = int(payload["attempt"])
        self.accepted_steps = int(payload["accepted_steps"])
        self.rejected_steps = int(payload["rejected_steps"])
        self.refresh_count = int(payload["refresh_count"])
        self.refresh_rejections = int(payload["refresh_rejections"])
        self._just_refreshed = bool(payload["just_refreshed"])
        self.train_edge_rng.set_state(payload["train_edge_rng"].to(device="cpu", dtype=torch.uint8))
        self.step_check_edge_rng.set_state(
            payload["step_check_edge_rng"].to(device="cpu", dtype=torch.uint8)
        )
        self.refresh_edge_rng.set_state(
            payload["refresh_edge_rng"].to(device="cpu", dtype=torch.uint8)
        )


def _preset_kwargs(preset: str) -> dict[str, Any]:
    if preset == "P1":
        return dict(
            use_preconditioner=False,
            refresh_mode="U_only",
            step_controller="fixed_ladder",
            use_mixture=False,
            use_anchor_cache=False,
            deduplicate_centers=False,
            batched_audit_panels=False,
            lr=0.2,
        )
    if preset == "P1_eng":
        return dict(
            use_preconditioner=False,
            refresh_mode="U_only",
            step_controller="fixed_ladder",
            use_mixture=False,
            use_anchor_cache=True,
            deduplicate_centers=True,
            batched_audit_panels=True,
            lr=0.2,
        )
    if preset == "P1_metric":
        return dict(
            use_preconditioner=True,
            refresh_mode="U_only",
            step_controller="fixed_ladder",
            use_mixture=False,
            use_anchor_cache=True,
            deduplicate_centers=True,
            batched_audit_panels=True,
            lr=0.5,
        )
    if preset == "P1_metric_ctrl":
        return dict(
            use_preconditioner=True,
            refresh_mode="U_only",
            step_controller="variational",
            use_mixture=False,
            use_anchor_cache=True,
            deduplicate_centers=True,
            batched_audit_panels=True,
            lr=0.5,
        )
    if preset == "P1_metric_ctrl_uv":
        return dict(
            use_preconditioner=True,
            refresh_mode="UV",
            step_controller="variational",
            use_mixture=False,
            use_anchor_cache=True,
            deduplicate_centers=True,
            batched_audit_panels=True,
            lr=0.5,
        )
    if preset == "P2":
        return dict(
            use_preconditioner=True,
            refresh_mode="UV",
            step_controller="variational",
            use_mixture=True,
            use_anchor_cache=True,
            deduplicate_centers=True,
            batched_audit_panels=True,
            lr=0.5,
        )
    raise ValueError(f"Unknown preset {preset!r}")


def run_phase2_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--preset",
        choices=["P1", "P1_eng", "P1_metric", "P1_metric_ctrl", "P1_metric_ctrl_uv", "P2"],
        default="P2",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--attempts", type=int, default=120)
    parser.add_argument("--max-wall-s", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--refresh-period", type=int, default=40)
    parser.add_argument("--step-check-period", type=int, default=5)
    parser.add_argument("--train-outer", type=int, default=1024)
    parser.add_argument("--audit-outer", type=int, default=2048)
    parser.add_argument("--train-weak-draws", type=int, default=128)
    parser.add_argument("--audit-weak-draws", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument(
        "--action-method", choices=["exact", "semistochastic"], default="semistochastic"
    )
    parser.add_argument("--a1-groups", type=int, default=8)
    parser.add_argument("--a2-groups", type=int, default=8)
    parser.add_argument("--b-groups", type=int, default=16)
    parser.add_argument("--c-groups", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--sets", type=int, default=3)
    parser.add_argument("--audit-only-anchor", action="store_true")
    parser.add_argument("--skip-final-audit", action="store_true")
    parser.add_argument("--save-attempts", type=int, nargs="*", default=[40, 80, 120])
    args = parser.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t_total_0 = perf_counter()

    spec, manifest, H, ref, anchor, block0 = load_case_bundle(args.input_dir, device=dev)
    t_load_s = perf_counter() - t_total_0

    t_p0 = perf_counter()
    fam = build_case_spin_heads(
        H.space, spec, args.seed, width=args.width, sets=args.sets, device=dev
    )
    ell, pilot_norms, pilot_info = compute_phase2_pilot_scales(
        spec, ref, anchor, fam, seed=args.seed, device=dev
    )
    t_pilot_s = perf_counter() - t_p0

    pkw = _preset_kwargs(args.preset)
    if args.lr is not None:
        pkw["lr"] = float(args.lr)

    trainer = Phase2NWOTrainer(
        spec,
        H,
        ref,
        block0,
        fam,
        ell,
        pilot_norms,
        seed=args.seed,
        anchor=anchor,
        train_outer=args.train_outer,
        audit_outer=args.audit_outer,
        action_method=args.action_method,
        threshold=args.threshold,
        train_weak_draws=args.train_weak_draws,
        audit_weak_draws=args.audit_weak_draws,
        step_check_period=args.step_check_period,
        refresh_period=args.refresh_period,
        device=dev,
        **pkw,
    )

    if args.audit_only_anchor:
        aud0 = trainer.run_abc_audit(
            audit_tag="anchor_only",
            a1_groups=args.a1_groups,
            a2_groups=args.a2_groups,
            b_groups=args.b_groups,
            c_groups=args.c_groups,
            zero_network=True,
        )
        out = {
            "case_id": spec.case_id,
            "preset": f"{args.preset}_anchor_only",
            "seed": args.seed,
            "cold_load_s": t_load_s,
            "audit_seconds": aud0["audit_seconds"],
            "status": aud0["status"],
            "U_C_mEh": aud0.get("U_C_mEh"),
            "B_energies_Eh": aud0.get("B_energies_Eh"),
            "B_gaps_mEh": aud0.get("B_gaps_mEh"),
            "C_residual_mEh": aud0.get("C_residual_mEh"),
            "C_screen": aud0.get("C_screen"),
            "cache_stats": None if trainer.anchor_cache is None else trainer.anchor_cache.stats,
        }
        atomic_write_json(args.out_dir / "anchor_only_audit.json", out)
        print(json.dumps(out, indent=2), flush=True)
        return out

    steps_path = args.out_dir / "steps.jsonl"
    train_s = 0.0
    refresh_s = 0.0
    save_set = set(int(v) for v in args.save_attempts)

    with steps_path.open("w", encoding="utf-8") as fh:
        for att in range(1, int(args.attempts) + 1):
            if args.max_wall_s > 0.0 and (perf_counter() - t_total_0) >= args.max_wall_s:
                break
            rec = trainer.step()
            train_s += rec.seconds
            rf = trainer.maybe_refresh(total_attempts=int(args.attempts))
            if rf.get("triggered"):
                refresh_s += float(rf.get("seconds", 0.0))
            line = {
                "attempt": rec.attempt,
                "accepted": rec.accepted,
                "loss": rec.loss,
                "d_norm": rec.d_norm,
                "eta_eff": rec.eta_eff,
                "applied_eta": rec.applied_eta,
                "realized_displacement": rec.realized_displacement,
                "seconds": rec.seconds,
                "block_version": trainer.block.version,
                "refresh": rf if rf.get("triggered") else None,
            }
            fh.write(json.dumps(line) + "\n")
            if att in save_set:
                trainer.save_checkpoint(
                    args.out_dir / f"ckpt_att{att:03d}.pt", width=args.width, sets=args.sets
                )

    final_audit: dict[str, Any] | None = None
    final_audit_s = 0.0
    if not args.skip_final_audit:
        final_audit = trainer.run_abc_audit(
            audit_tag="final",
            a1_groups=args.a1_groups,
            a2_groups=args.a2_groups,
            b_groups=args.b_groups,
            c_groups=args.c_groups,
        )
        final_audit_s = float(final_audit["audit_seconds"])
    trainer.save_checkpoint(
        args.out_dir / "final_checkpoint.pt",
        width=args.width,
        sets=args.sets,
        a_coefficients=None if final_audit is None else final_audit.get("coefficients"),
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_alloc_mib = float(torch.cuda.max_memory_allocated(dev) / (1024**2))
        peak_res_mib = float(torch.cuda.max_memory_reserved(dev) / (1024**2))
    else:
        peak_alloc_mib = peak_res_mib = 0.0

    total_s = perf_counter() - t_total_0
    summary = {
        "schema": "nwo.phase2.summary.v1",
        "case_id": spec.case_id,
        "preset": args.preset,
        "seed": args.seed,
        "device": str(dev),
        "attempts_completed": trainer.attempt,
        "accepted_steps": trainer.accepted_steps,
        "rejected_steps": trainer.rejected_steps,
        "refresh_count": trainer.refresh_count,
        "refresh_rejections": trainer.refresh_rejections,
        "block_version_final": trainer.block.version,
        "timings_s": {
            "cold_load_s": t_load_s,
            "pilot_s": t_pilot_s,
            "train_s": train_s,
            "refresh_s": refresh_s,
            "train_plus_refresh_s": train_s + refresh_s,
            "final_audit_s": final_audit_s,
            "total_s": total_s,
        },
        "peak_memory_mib": {"allocated": peak_alloc_mib, "reserved": peak_res_mib},
        "pilot_info": pilot_info,
        "workload": trainer.workload,
        "anchor_cache_stats": None if trainer.anchor_cache is None else trainer.anchor_cache.stats,
        "final_audit": None
        if final_audit is None
        else {k: v for k, v in final_audit.items() if k != "coefficients"},
    }
    atomic_write_json(args.out_dir / "summary.json", summary)
    print(
        f"[{spec.case_id} {args.preset} s={args.seed}] att={trainer.attempt} "
        f"acc={trainer.accepted_steps} rf={trainer.refresh_count} "
        f"train+rf={train_s + refresh_s:.1f}s audit={final_audit_s:.1f}s total={total_s:.1f}s "
        f"U_C={None if final_audit is None else final_audit.get('U_C_mEh')} "
        f"C_res={None if final_audit is None else final_audit.get('C_residual_mEh')}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_phase2_cli()
