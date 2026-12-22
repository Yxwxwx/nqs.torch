"""Phase 1 NWO production trainer: shared-panel per-head MinSR, Z^0+F, semistochastic edges,
independent midpoint finite-step check, atomic A1/A2 Schur refresh, checkpoint replay, and A/B/C audit.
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

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver._loop import apply_direction, finite_direction
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOBlock,
    NWOReference,
    QProjectedFamily,
    audit_nwo_abc,
)
from nqs_torch.gradient._amplitude import FrozenSnapshot, RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_design_matrix,
    build_nwo_tangent_operator,
    eval_scaled_amplitudes,
    nwo_design_memory_bytes,
    realify_residual,
)
from nqs_torch.local_energy import anchor_action_on_rows, apply_operator
from nqs_torch.models import StateCollection
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExcitationRankMeasure, MeasureBatch
from tools.validation.nwo_phase0.block import (
    _compute_bounded_step_scale,
    _match_refreshed_columns,
    _validate_finite_model_and_optimizer,
    _verify_primal_solve,
)
from tools.validation.nwo_phase0.common import (
    atomic_torch_save,
    atomic_write_json,
    build_distinct_spin_heads,
    explicit_solver_budget_bytes,
    model_parameter_digest,
    stream_seed,
    verify_disjoint_parameters,
)

from .prepare import load_reference_and_anchor, load_water_hamiltonian


def build_water_rank_measure(
    ref: NWOReference,
    anchor: NWOAnalyticAnchor | None,
    *,
    n_outer: int,
    include_core: bool,
    rank_shares: Sequence[float] = (0.36, 0.32, 0.13, 0.08, 0.05, 0.04, 0.02),
    uniform_floor: float = 0.2,
    anchor_ranks: Sequence[int] = (2, 3),
) -> ExcitationRankMeasure:
    """Build non-enumerative Hansen-Hurwitz excitation-rank sampler for closed-shell H2O."""
    n_orb = len(ref.space.dims)
    na = int((ref.space.fermion_layout[1] + ref.space.fermion_layout[2]) // 2)
    rhf_row = tuple([3] * na + [0] * (n_orb - na))
    anc_tables = (
        anchor.build_rank_anchor_tables(ref.space, rhf_row, ranks=anchor_ranks)
        if anchor is not None
        else ()
    )
    return ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=int(n_outer),
        core_rows=ref.core_rows.cpu() if include_core else None,
        include_core=bool(include_core),
        rank_start=2,
        rank_shares=tuple(float(v) for v in rank_shares),
        uniform_floor=float(uniform_floor),
        anchor_tables=anc_tables,
    )


def compute_phase1_pilot_scales(
    ref: NWOReference,
    anchor: NWOAnalyticAnchor | None,
    family: StateCollection,
    *,
    case_id: str,
    seed: int,
    n_outer_pilot: int = 256,
    target_rel_norm: float = 0.1,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Two-pilot frozen log_scales so initial ||F_i|| ~ target_rel_norm * ||Z^0_i|| (or 1.0 if no anchor)."""
    dev = torch.device(device)
    pol = build_water_rank_measure(ref, anchor, n_outer=n_outer_pilot, include_core=False)
    q_fam = QProjectedFamily(family, ref)
    m = int(family.n_states)

    def _est_norms(pilot_idx: int, ell_t: torch.Tensor) -> torch.Tensor:
        key = stream_seed(
            {"stream": "phase1_pilot", "case": case_id, "seed": seed, "idx": pilot_idx}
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
class Phase1StepRecord:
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


class Phase1NWOTrainer:
    """Shared-panel per-head Phase 1 NWO trainer with Z^0+F, semistochastic edges,
    midpoint finite-step verification, atomic A1/A2 Schur refresh, and full checkpointing.
    """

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
        anchor: NWOAnalyticAnchor | None = None,
        train_outer: int = 1024,
        audit_outer: int = 2048,
        action_method: str = "semistochastic",
        threshold: float = 0.02,
        train_weak_draws: int = 128,
        audit_weak_draws: int = 256,
        lr: float = 0.2,
        relative_ridge: float = 0.002,
        damping_denom: int = 256,
        min_ridge: float = 1e-12,
        fixed_ridges: Sequence[float] | None = None,
        max_param_step: float = 1.2,
        max_rel_tangent_step: float = 0.33,
        step_check_period: int = 5,
        step_check_groups: int = 4,
        step_check_outer: int = 256,
        step_check_scales: Sequence[float] = (1.0, 0.5, 0.25),
        refresh_period: int = 40,
        refresh_groups: int = 4,
        n_guard: int = 2,
        solver_budget_bytes: int | None = None,
        jacobian_chunk_size: int = 64,
        forward_chunk_size: int = 1024,
        device: str | torch.device = "cpu",
    ) -> None:
        if case_id == "W23" and action_method != "semistochastic":
            raise ValueError("W23 must use action_method='semistochastic' (no exact enumeration)")
        if action_method == "semistochastic" and (
            float(threshold) <= 0.0 or int(train_weak_draws) <= 0
        ):
            raise ValueError(
                "semistochastic training requires threshold > 0 and train_weak_draws > 0"
            )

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

        self.log_scales = log_scales.to(device=self.device, dtype=torch.float64).detach().clone()
        self.pilot_z_norm = float(torch.linalg.vector_norm(pilot_z_norms.to(torch.float64)).item())
        self.case_id = str(case_id)
        self.seed = int(seed)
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
        self.fixed_ridges = None if fixed_ridges is None else [float(v) for v in fixed_ridges]
        self.max_param_step = float(max_param_step)
        self.max_rel_tangent_step = float(max_rel_tangent_step)
        self.step_check_period = int(step_check_period)
        self.step_check_groups = int(step_check_groups)
        self.step_check_outer = int(step_check_outer)
        self.step_check_scales = tuple(float(v) for v in step_check_scales)
        self.refresh_period = int(refresh_period)
        self.refresh_groups = int(refresh_groups)
        self.n_guard = int(n_guard)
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

        # Shared frozen policies (built from v=0 anchor, never mutated by refresh).
        self.train_policy = build_water_rank_measure(
            self.reference, self.anchor, n_outer=self.train_outer, include_core=False
        )
        self.step_check_policy = build_water_rank_measure(
            self.reference, self.anchor, n_outer=self.step_check_outer, include_core=False
        )
        self.audit_policy = build_water_rank_measure(
            self.reference, self.anchor, n_outer=self.audit_outer, include_core=True
        )

        # Independent RNG streams per phase (edge RNG on device, center seeds deterministic).
        self.train_edge_rng = torch.Generator(device=self.device)
        self.train_edge_rng.manual_seed(
            stream_seed({"stream": "p1_train_edge", "case": self.case_id, "seed": self.seed})
        )
        self.step_check_edge_rng = torch.Generator(device=self.device)
        self.step_check_edge_rng.manual_seed(
            stream_seed({"stream": "p1_stepcheck_edge", "case": self.case_id, "seed": self.seed})
        )
        self.refresh_edge_rng = torch.Generator(device=self.device)
        self.refresh_edge_rng.manual_seed(
            stream_seed({"stream": "p1_refresh_edge", "case": self.case_id, "seed": self.seed})
        )

        # Cumulative workload counters (non-enumeration proof).
        self.workload = {
            "train_centers": 0,
            "train_distinct_centers": 0,
            "train_anchor_candidate_edges": 0,
            "train_anchor_hits": 0,
            "train_weak_draws_requested": 0,
            "step_check_centers": 0,
            "refresh_centers": 0,
        }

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

    def _midpoint_finite_step_check(
        self,
        snap_before: dict[str, Any],
        global_dir: torch.Tensor,
        eta_eff: float,
        next_attempt: int,
    ) -> tuple[float | None, dict[str, Any]]:
        """Independent midpoint identity Delta L = Re<delta, r + K(Z + 0.5 delta)> across 4 paired groups."""
        # Draw 4 independent validation panels (common random numbers across candidate scales).
        panels = []
        for g in range(self.step_check_groups):
            k_c = stream_seed(
                {
                    "stream": "p1_stepcheck_c",
                    "case": self.case_id,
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

        # Precompute old Z, HZ, source, weights on each validation panel using frozen RNG snapshot for common edges!
        edge_state_base = self.step_check_edge_rng.get_state().clone()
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
                hz0 = (
                    anchor_action_on_rows(
                        self.H, self.anchor.keys, self.anchor.values, x, chunk_size=256
                    )[0]
                    if self.anchor is not None
                    else None
                )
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
                r_x = self.block.source(x)
                base_data.append((x, w, f_old, z_old, hz_old, hz0, r_x))

        # Advance RNG past this step_check event at the end, while reusing identical edge draws for each candidate scale.
        edge_state_after = self.step_check_edge_rng.get_state().clone()
        sigma = self.block.sigma
        trials = []
        chosen_eta: float | None = None

        for sc in self.step_check_scales:
            cand_eta = float(sc) * eta_eff
            snap_before["model"].restore()
            with torch.no_grad():
                for p, delta_p in zip(
                    self.layout.parameters,
                    self.layout.unflatten(cand_eta * global_dir),
                    strict=True,
                ):
                    p.sub_(delta_p)
            # Replay identical edge draws for H F_new!
            self.step_check_edge_rng.set_state(edge_state_base.to(device="cpu", dtype=torch.uint8))
            group_dls = []
            with torch.no_grad():
                for x, w, f_old, z_old, hz_old, hz0, r_x in base_data:
                    f_new = eval_scaled_amplitudes(self.q_family, x, self.log_scales)
                    delta = f_new - f_old  # Z_new - Z_old (Z^0 cancels identically!)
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
                    # Exact midpoint identity: Delta L = Re<delta, r + K(Z_old + 0.5*delta)>
                    z_mid = z_old + 0.5 * delta
                    hz_mid = 0.5 * (hz_old + hz_new)
                    k_mid = hz_mid - z_mid * sigma.to(hz_mid.dtype)[None, :]
                    dl_g = float((w[:, None] * (delta.conj() * (r_x + k_mid)).real).sum().item())
                    group_dls.append(dl_g)

            arr = np.asarray(group_dls, dtype=np.float64)
            mean_dl = float(arr.mean())
            se_dl = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
            passed = bool(np.isfinite(mean_dl) and (mean_dl + se_dl < 0.0))
            trials.append(
                {
                    "scale": float(sc),
                    "cand_eta": cand_eta,
                    "group_dL": group_dls,
                    "mean_dL": mean_dl,
                    "se_dL": se_dl,
                    "passed": passed,
                }
            )
            if passed and chosen_eta is None:
                chosen_eta = cand_eta
                break

        snap_before["model"].restore()
        self.step_check_edge_rng.set_state(edge_state_after.to(device="cpu", dtype=torch.uint8))
        return chosen_eta, {"checked": True, "chosen_eta": chosen_eta, "trials": trials}

    def step(self) -> Phase1StepRecord:
        """Execute one shared-panel per-head Phase 1 NWO step with optional midpoint check & rollback."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        snap = self._snapshot()
        next_attempt = self.attempt + 1

        try:
            # 1. Draw ONE shared center panel for all m heads.
            c_key = stream_seed(
                {
                    "stream": "p1_train_center",
                    "case": self.case_id,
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
            outside = ~self.reference.is_core_mask(x)

            # 2. Compute shared action H(Z^0 + F) once across all m heads (never re-scanning per head!).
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
                if self.anchor is not None:
                    z0_x = self.anchor.lookup(self.reference.space, x).to(f_x.dtype)
                    hz0_x, anc_st = anchor_action_on_rows(
                        self.H, self.anchor.keys, self.anchor.values, x, chunk_size=256
                    )
                    z_x = z0_x + f_x
                    hz_x = hz0_x.to(hf.dtype) + hf
                else:
                    anc_st = {"n_candidate_edges": 0, "n_anchor_hits": 0}
                    z_x = f_x
                    hz_x = hf

                zw = z_x * sqrt_w.to(z_x.dtype)[:, None]
                hzw = hz_x * sqrt_w.to(hz_x.dtype)[:, None]
                rw = self.block.source(x).to(zw.dtype) * sqrt_w.to(zw.dtype)[:, None]
                kw = hzw - zw * self.block.sigma.to(zw.dtype)[None, :]
                y_all = (kw + rw).masked_fill(~outside[:, None], 0.0)
                total_loss = float((zw.conj() * (0.5 * kw + rw)).real.sum().item())
                total_z2 = float((zw.conj() * zw).real.sum().item())

            self.workload["train_centers"] += int(len(x))
            self.workload["train_distinct_centers"] += int(meta["n_unique_rows"])
            self.workload["train_anchor_candidate_edges"] += int(anc_st["n_candidate_edges"])
            self.workload["train_anchor_hits"] += int(anc_st["n_anchor_hits"])
            if self.action_method == "semistochastic":
                self.workload["train_weak_draws_requested"] += int(len(x) * self.train_weak_draws)

            # 3. Per-head uncentered amplitude MinSR on the shared panel (disjoint parameters).
            global_dir = torch.zeros(
                self.layout.n_parameters, dtype=torch.float64, device=self.device
            )
            total_xd2 = 0.0
            head_diags = []
            for i in range(self.n_heads):
                y_i = realify_residual(y_all[:, i : i + 1])
                design_i = build_nwo_design_matrix(
                    self.head_models[i],
                    x,
                    sqrt_w,
                    outside,
                    self.log_scales[i : i + 1],
                    self.head_layouts[i],
                    n_columns=1,
                    force_complex=bool(y_all.is_complex()),
                    chunk_size=self.jacobian_chunk_size,
                )
                force_i = design_i.T @ y_i
                x_frob2 = float((design_i * design_i).sum().item())
                if self.fixed_ridges is not None:
                    ridge = max(self.min_ridge, float(self.fixed_ridges[i]))
                else:
                    ridge = max(
                        self.min_ridge, self.relative_ridge * x_frob2 / float(self.damping_denom)
                    )
                tang_i = build_nwo_tangent_operator(
                    design_i,
                    layout=self.head_layouts[i],
                    parallel=SampleParallel(),
                    residual_shape=(len(x), 1),
                    complex_residual=bool(y_all.is_complex()),
                    design_peak_bytes=nwo_design_memory_bytes(
                        len(x),
                        1,
                        self.head_layouts[i].n_parameters,
                        is_complex=bool(y_all.is_complex()),
                        chunk_size=self.jacobian_chunk_size,
                    ),
                )
                sol = solve_natural_gradient(
                    MinSR(diag_shift=ridge, memory_budget_bytes=self.solver_budget_bytes),
                    force=force_i,
                    tangent=tang_i,
                    target=y_i,
                    parallel=SampleParallel(),
                    memory_budget_bytes=self.solver_budget_bytes,
                )
                d_i, rel_res = _verify_primal_solve(design_i, y_i, force_i, sol.direction, ridge)
                xd_i = design_i @ d_i
                total_xd2 += float((xd_i * xd_i).sum().item())
                tang_i.release_cache()

                pos = 0
                for s_i, e_i in self.head_slices[i]:
                    w_p = e_i - s_i
                    global_dir[s_i:e_i] = d_i[pos : pos + w_p]
                    pos += w_p
                head_diags.append(
                    {
                        "head": i,
                        "ridge": ridge,
                        "force_norm": float(torch.linalg.vector_norm(force_i).item()),
                        "dir_norm": float(torch.linalg.vector_norm(d_i).item()),
                        "primal_rel_res": rel_res,
                    }
                )

            d_norm = float(torch.linalg.vector_norm(global_dir).item())
            eta_eff, clip_info = _compute_bounded_step_scale(
                lr=self.lr,
                d_norm=d_norm,
                xd_norm=float(np.sqrt(max(0.0, total_xd2))),
                z_norm=float(np.sqrt(max(0.0, total_z2))),
                pilot_z_norm=self.pilot_z_norm,
                max_param_step=self.max_param_step,
                max_rel_tangent_step=self.max_rel_tangent_step,
            )

            # 4. Optional independent midpoint finite-step check.
            need_check = self.step_check_period > 0 and (
                self._just_refreshed or (next_attempt % self.step_check_period == 0)
            )
            step_check_info: dict[str, Any] | None = None
            applied_eta = eta_eff
            if need_check:
                chosen_eta, step_check_info = self._midpoint_finite_step_check(
                    snap, global_dir, eta_eff, next_attempt
                )
                if chosen_eta is None:
                    # Reject step: roll back model & optimizer, advance attempt counter & RNG so bad batch isn't replayed.
                    self._restore(snap, keep_attempt_and_rng=True)
                    self.attempt = next_attempt
                    self.rejected_steps += 1
                    self._just_refreshed = False
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    return Phase1StepRecord(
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
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return Phase1StepRecord(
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
        """Atomic independent refresh using A1/A2 Schur selection + negative-curvature probe."""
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
                            "stream": f"p1_refresh_{tag}",
                            "case": self.case_id,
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
            pc = _draw_panels("c", 2)  # minimal C for monitoring only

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
                action_method=self.action_method,
                threshold=self.threshold,
                n_draws=self.audit_weak_draws,
                generators={
                    "A1": self.refresh_edge_rng,
                    "A2": self.refresh_edge_rng,
                    "B": self.refresh_edge_rng,
                    "C_edges": self.refresh_edge_rng,
                },
                n_guard=self.n_guard,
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
            d_p = coeff[: self.reference.p, :]
            u_matched, perm, min_sv, min_ov, ok, reason = _match_refreshed_columns(
                self.block.U, d_p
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

            new_e = torch.tensor(
                [aud["B_energies_Eh"][i] for i in perm], dtype=torch.float64, device=self.device
            )
            new_block = self.reference.from_ritz_update(
                u_matched, new_e, downshift=self.block.downshift, version=self.block.version + 1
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

            # Atomic commit (T, Z^0, log_scales, and family parameters remain untouched!).
            self.block = new_block
            self.refresh_count += 1
            self._just_refreshed = True
            return {
                "triggered": True,
                "accepted": True,
                "status": "refreshed",
                "block_version": self.block.version,
                "min_singular": min_sv,
                "min_overlap": min_ov,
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
        with_repeat_a1: bool = True,
    ) -> dict[str, Any]:
        """Run full independent A1/A2/B/C unbiased audit on the current frozen model."""
        t0 = perf_counter()

        def _draw(stream_name: str, count: int) -> list[MeasureBatch]:
            out = []
            for g in range(count):
                k = stream_seed(
                    {
                        "stream": f"p1_audit_{audit_tag}_{stream_name}",
                        "case": self.case_id,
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
                        "stream": f"p1_audit_edge_{audit_tag}_{stream_name}",
                        "case": self.case_id,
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

        res = audit_nwo_abc(
            self.H,
            reference=self.reference,
            states=self.family,
            log_scales=self.log_scales,
            n_roots=self.n_heads,
            panels_a1=pa1,
            panels_a1_repeat=pa1_rep,
            panels_a2=pa2,
            panels_b=pb,
            panels_c=pc,
            anchor=self.anchor,
            action_method=self.action_method,
            threshold=self.threshold,
            n_draws=self.audit_weak_draws,
            generators={
                "A1": _gen("A1_1"),
                "A1_repeat": _gen("A1_2"),
                "A2": _gen("A2"),
                "B": _gen("B"),
                "C_edges": _gen("C_edges"),
            },
            n_guard=self.n_guard,
            chunk_size=self.forward_chunk_size,
        )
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
            "schema": "nwo.phase1.checkpoint.v1",
            "case_id": self.case_id,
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
                "energies": self.block.energies.cpu(),
                "downshift": self.block.downshift,
                "version": self.block.version,
                "digest": self.block.digest,
            },
            "train_edge_rng": self.train_edge_rng.get_state().cpu(),
            "step_check_edge_rng": self.step_check_edge_rng.get_state().cpu(),
            "refresh_edge_rng": self.refresh_edge_rng.get_state().cpu(),
            "A_coefficients": None if a_coefficients is None else a_coefficients.tolist(),
        }
        atomic_torch_save(path, payload)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema") != "nwo.phase1.checkpoint.v1":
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
        self.block = self.reference.from_ritz_update(
            blk["U"].to(self.device),
            blk["energies"].to(self.device),
            downshift=float(blk["downshift"]),
            version=int(blk["version"]),
        )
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


def run_phase1_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["W9", "W12", "W23"], required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--attempts", type=int, default=120)
    parser.add_argument("--use-anchor", action="store_true", default=False)
    parser.add_argument("--no-anchor", dest="use_anchor", action="store_false")
    parser.add_argument(
        "--action-method", choices=["exact", "semistochastic"], default="semistochastic"
    )
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--train-outer", type=int, default=1024)
    parser.add_argument("--audit-outer", type=int, default=2048)
    parser.add_argument("--train-weak-draws", type=int, default=128)
    parser.add_argument("--audit-weak-draws", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--refresh-period", type=int, default=40)
    parser.add_argument("--step-check-period", type=int, default=5)
    parser.add_argument("--a1-groups", type=int, default=8)
    parser.add_argument("--a2-groups", type=int, default=8)
    parser.add_argument("--b-groups", type=int, default=16)
    parser.add_argument("--c-groups", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--sets", type=int, default=3)
    parser.add_argument("--audit-init", action="store_true")
    parser.add_argument("--save-attempts", type=int, nargs="*", default=[20, 80, 120])
    args = parser.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = perf_counter()

    H, _ = load_water_hamiltonian(args.input_dir / "input.npz")
    ref, anchor_full = load_reference_and_anchor(args.input_dir, H.space, device=dev)
    anchor = anchor_full if args.use_anchor else None
    block0 = ref.initial(n_roots=4, downshift=0.0, version=0)
    fam = build_distinct_spin_heads(
        H.space, 4, args.seed, width=args.width, sets=args.sets, device=dev
    )
    init_digest = model_parameter_digest(fam)

    tp0 = perf_counter()
    ell, pilot_n, pilot_info = compute_phase1_pilot_scales(
        ref, anchor, fam, case_id=args.case, seed=args.seed, device=dev
    )
    pilot_s = perf_counter() - tp0

    trainer = Phase1NWOTrainer(
        H,
        ref,
        block0,
        fam,
        ell,
        pilot_n,
        case_id=args.case,
        seed=args.seed,
        anchor=anchor,
        train_outer=args.train_outer,
        audit_outer=args.audit_outer,
        action_method=args.action_method,
        threshold=args.threshold,
        train_weak_draws=args.train_weak_draws,
        audit_weak_draws=args.audit_weak_draws,
        lr=args.lr,
        refresh_period=args.refresh_period,
        step_check_period=args.step_check_period,
        device=dev,
    )

    init_audit = None
    if args.audit_init:
        init_audit = trainer.run_abc_audit(
            audit_tag="init",
            a1_groups=args.a1_groups,
            a2_groups=args.a2_groups,
            b_groups=args.b_groups,
            c_groups=args.c_groups,
        )
        init_audit_clean = {k: v for k, v in init_audit.items() if k != "coefficients"}
        atomic_write_json(args.out_dir / "audit_init.json", init_audit_clean)

    step_rows = []
    refresh_rows = []
    train_s = 0.0
    refresh_s = 0.0
    save_set = set(args.save_attempts)
    for att in range(1, args.attempts + 1):
        rec = trainer.step()
        train_s += rec.seconds
        step_rows.append(
            {
                "attempt": rec.attempt,
                "accepted": rec.accepted,
                "loss": rec.loss,
                "eta_eff": rec.eta_eff,
                "applied_eta": rec.applied_eta,
                "disp": rec.realized_displacement,
                "seconds": rec.seconds,
                "block_version": rec.diagnostics["block_version"],
            }
        )
        if att in save_set and att < args.attempts:
            trainer.save_checkpoint(
                args.out_dir / f"ckpt_{att:04d}.pt", width=args.width, sets=args.sets
            )
        rf = trainer.maybe_refresh(total_attempts=args.attempts)
        if rf.get("triggered"):
            refresh_s += float(rf.get("seconds", 0.0))
            refresh_rows.append({"attempt": att, **rf})

    final_audit = trainer.run_abc_audit(
        audit_tag="final",
        a1_groups=args.a1_groups,
        a2_groups=args.a2_groups,
        b_groups=args.b_groups,
        c_groups=args.c_groups,
    )
    trainer.save_checkpoint(
        args.out_dir / f"ckpt_{args.attempts:04d}.pt",
        width=args.width,
        sets=args.sets,
        a_coefficients=final_audit.get("coefficients"),
    )
    final_audit_clean = {k: v for k, v in final_audit.items() if k != "coefficients"}
    atomic_write_json(args.out_dir / "audit_final.json", final_audit_clean)

    peak_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    peak_res = int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else 0
    summary = {
        "case": args.case,
        "seed": args.seed,
        "use_anchor": args.use_anchor,
        "action_method": args.action_method,
        "threshold": args.threshold,
        "attempts": args.attempts,
        "accepted_steps": trainer.accepted_steps,
        "rejected_steps": trainer.rejected_steps,
        "refresh_count": trainer.refresh_count,
        "refresh_rejections": trainer.refresh_rejections,
        "init_model_digest": init_digest,
        "final_model_digest": model_parameter_digest(fam),
        "pilot_info": pilot_info,
        "workload": trainer.workload,
        "timings_s": {
            "pilot_s": pilot_s,
            "train_s": train_s,
            "refresh_s": refresh_s,
            "final_audit_s": float(final_audit["audit_seconds"]),
            "total_s": perf_counter() - t0,
        },
        "peak_alloc_MiB": peak_alloc / (1024**2),
        "peak_reserved_MiB": peak_res / (1024**2),
        "refreshes": refresh_rows,
        "init_audit_status": None if init_audit is None else init_audit["status"],
        "init_B_energies_Eh": None if init_audit is None else init_audit.get("B_energies_Eh"),
        "init_C_residual_mEh": None if init_audit is None else init_audit.get("C_residual_mEh"),
        "final_audit_status": final_audit["status"],
        "final_B_energies_Eh": final_audit.get("B_energies_Eh"),
        "final_B_gaps_mEh": final_audit.get("B_gaps_mEh"),
        "final_C_signed_r2_Eh2": final_audit.get("C_signed_r2_Eh2"),
        "final_C_residual_mEh": final_audit.get("C_residual_mEh"),
        "final_C_gate_pass": final_audit.get("C_gate_pass_bonferroni"),
    }
    atomic_write_json(args.out_dir / "summary.json", summary)
    with (args.out_dir / "steps.jsonl").open("w", encoding="utf-8") as fh:
        for row in step_rows:
            fh.write(json.dumps(row) + "\n")
    print(
        f"[Phase1 {args.case} s={args.seed} anc={args.use_anchor} {args.action_method}] "
        f"acc={trainer.accepted_steps}/{args.attempts} rf={trainer.refresh_count} "
        f"status={final_audit['status']} C_res={final_audit.get('C_residual_mEh')} "
        f"t={summary['timings_s']['total_s']:.1f}s alloc={summary['peak_alloc_MiB']:.1f}MiB",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_phase1_cli()
