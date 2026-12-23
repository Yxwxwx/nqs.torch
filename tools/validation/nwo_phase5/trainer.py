"""Production vNWO Trainer implementing the Section 7.2 macro-loop with bit-exact resume.

Features:
  - Fixed stored-coefficient micro-steps (default 8 micro-steps per macro-block) optimizing
    full 3-root Ritz total trace via ``vnwo_fixed_coeff_joint_step`` + dual clipping.
  - Per-micro-step fresh G samples from ``VNWOMixtureSampler`` (persistent chain positions,
    cached model-independent ``Independence`` proposal — never rescanning 850k rows/step).
  - Full 48-dim Ritz reselection on independent A panel every macro-block.
  - Paired Role V validation comparing ``(prev, kept, new)`` with exact Sec 7.2 V-rule,
    atomic rollback, step-cap halving, consecutive-rollback / rank-fail abort guards.
  - Optional M2 bare-F physical-trace warm-up (max 32 steps / 180 s, only if triggered).
  - Full restart checkpoint (``restart.pt``) + standalone deploy checkpoint (``deploy.pt``).
  - Detailed per-stage timing breakdown and CUDA peak allocated/reserved memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    VNWODeployState,
    evaluate_vnwo_action,
)
from nqs_torch.gradient import (
    RealParameterLayout,
    apply_vnwo_dual_cap,
    vnwo_fixed_coeff_joint_step,
)
from nqs_torch.gradient._amplitude import parameter_jacobian_rows
from nqs_torch.gradient._nwo import eval_scaled_amplitudes
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import (
    atomic_torch_save,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import CaseSpec, build_case_spin_heads
from tools.validation.nwo_phase3_repair.born_audit import Independence
from tools.validation.nwo_phase4_repair.selector import exact_b0_ritz
from tools.validation.nwo_phase5.audit import evaluate_paired_v_panel
from tools.validation.nwo_phase5.sampler import (
    VNWOMixtureSampler,
    build_vnwo_guide,
    select_vnwo_full,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@dataclass
class VNWOConfig:
    guide: str = "G0"  # "G0", "G1", "G1_table"
    micro_steps: int = 8
    a_chains: int = 16
    a_keep: int = 128
    a_burn: int = 48
    a_thin: int = 4
    g_chains: int = 16
    g_keep: int = 32
    g_burn: int = 48
    g_thin: int = 2
    v_groups: int = 16
    v_keep: int = 64
    v_burn: int = 24
    v_thin: int = 2
    pilot_outer: int = 2048
    damping: float = 1e-3
    reference_rows: int = 512
    param_cap: float = 0.05
    tangent_cap: float = 0.05
    rtol: float = 1e-6
    rank_relative_eig: float = 1e-10
    action_method: str = "semistochastic"
    threshold: float = 0.02
    train_weak_draws: int = 128
    chunk_size: int = 1024
    jac_chunk_size: int = 128
    abort_consecutive_rollbacks: int = 3
    abort_consecutive_rank_fail: int = 2
    warm_enabled: bool = False
    warm_steps: int = 32
    warm_time_s: float = 180.0
    tail_reserve_s: float = 35.0


class VNWOTrainer:
    """Resumable Phase V vNWO production trainer."""

    def __init__(
        self,
        spec: CaseSpec,
        H: Any,
        ref: NWOReference,
        anchor: NWOAnalyticAnchor,
        blocks: dict[str, np.ndarray],
        *,
        seed: int,
        width: int = 92,
        sets: int = 4,
        cfg: VNWOConfig | None = None,
        device: torch.device | str = "cpu",
        lock_id: str = "dev_v1",
        initial_model: torch.nn.Module | None = None,
        initial_log_scales: torch.Tensor | None = None,
    ) -> None:
        self.spec = spec
        self.H = H
        self.ref = ref
        self.anchor = anchor
        self.blocks = blocks
        self.seed = int(seed)
        self.width = int(width)
        self.sets = int(sets)
        self.cfg = cfg or VNWOConfig()
        self.device = torch.device(device)
        self.lock_id = str(lock_id)

        self.b0 = exact_b0_ritz(blocks, spec.n_roots)
        self.center_Eh = float(np.mean(self.b0["energies_Eh"]))
        self.anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=self.device)
        self.proposal = Independence(ref, anchor)

        if initial_model is not None:
            self.model = initial_model.to(self.device)
        else:
            self.model = build_case_spin_heads(
                H.space, spec, self.seed, width=self.width, sets=self.sets, device=self.device
            )
        self.model.eval()
        self.heads = list(self.model.states)
        self.layouts = [RealParameterLayout(head) for head in self.heads]
        self.n_params = sum(lay.n_parameters for lay in self.layouts)

        if initial_log_scales is not None:
            self.log_scales = initial_log_scales.to(device=self.device, dtype=torch.float64).clone()
        else:
            self.log_scales = torch.zeros(len(self.heads), dtype=torch.float64, device=self.device)

        self.D_T = torch.tensor(self.b0["D_T"], dtype=torch.float64, device=self.device)
        self.D_Z = torch.tensor(self.b0["D_Z"], dtype=torch.float64, device=self.device)
        self.W = torch.zeros(
            (len(self.heads), spec.n_roots), dtype=torch.float64, device=self.device
        )
        self.last_a_result: dict[str, Any] | None = None

        self.sampler = VNWOMixtureSampler(
            ref,
            anchor,
            self.proposal,
            n_chains=self.cfg.g_chains,
            device=self.device,
            seed=stream_seed(
                {"lock": self.lock_id, "case": spec.case_id, "seed": self.seed, "role": "G_mh"}
            ),
        )

        self.macro_step: int = 0
        self.attempt: int = 0
        self.accepted_blocks: int = 0
        self.rejected_blocks: int = 0
        self.consecutive_rollbacks: int = 0
        self.consecutive_rank_fail: int = 0
        self.current_param_cap: float = float(self.cfg.param_cap)
        self.current_tangent_cap: float = float(self.cfg.tangent_cap)
        self.elapsed_wall_s: float = 0.0
        self.warm_done: bool = False
        self.aborted_reason: str | None = None
        self.initialized_a0: bool = False

    def current_deploy_state(self, *, mask_core: bool = True, label: str = "V") -> VNWODeployState:
        return VNWODeployState(
            n_roots=self.spec.n_roots,
            D_T=self.D_T.detach().clone(),
            D_Z=self.D_Z.detach().clone(),
            W=self.W.detach().clone(),
            log_scales=self.log_scales.detach().clone(),
            model=self.model,
            mask_core=mask_core,
            label=label,
            metadata={
                "case_id": self.spec.case_id,
                "seed": self.seed,
                "macro_step": self.macro_step,
                "attempt": self.attempt,
                "model_digest": model_parameter_digest(self.model),
            },
        )

    @torch.no_grad()
    def _pack_params(self) -> list[torch.Tensor]:
        return [lay.pack_parameters().detach().clone() for lay in self.layouts]

    @torch.no_grad()
    def _load_params(self, packed: list[torch.Tensor]) -> None:
        for lay, theta in zip(self.layouts, packed, strict=True):
            for p, v in zip(lay.parameters, lay.unflatten(theta), strict=True):
                p.copy_(v)

    def _compute_head_jacobians(
        self, rows: torch.Tensor, *, mask_core: bool = True
    ) -> list[torch.Tensor]:
        active = (
            ~self.ref.is_core_mask(rows)
            if mask_core
            else torch.ones(len(rows), dtype=torch.bool, device=rows.device)
        )
        n_act = int(active.sum().item())
        jlist: list[torch.Tensor] = []
        for ih, (head, lay) in enumerate(zip(self.heads, self.layouts, strict=True)):
            j_mat = torch.zeros(
                (len(rows), lay.n_parameters), dtype=torch.float64, device=self.device
            )
            if n_act > 0:
                ls_i = self.log_scales[ih]

                def _func(
                    mod: torch.nn.Module, a: torch.Tensor, ls_i: torch.Tensor = ls_i
                ) -> torch.Tensor:
                    return eval_scaled_amplitudes(mod, a, ls_i).real

                def _eval(a: torch.Tensor, _func=_func, head=head) -> torch.Tensor:
                    return _func(head, a)

                jj = parameter_jacobian_rows(
                    _eval,
                    rows[active],
                    lay,
                    chunk_size=self.cfg.jac_chunk_size,
                    functional_eval=_func,
                )
                j_mat[active] = jj.detach().reshape(n_act, -1).to(torch.float64)
            jlist.append(j_mat)
        return jlist

    def run_bare_f_warmup(self) -> dict[str, Any]:
        """Optional M2 bare-F physical-trace warm-up (max 32 steps or 180 s, Sec 4 M2)."""
        _sync_cuda(self.device)
        t0 = perf_counter()
        k = len(self.heads)
        m = self.spec.n_roots
        assert k == m
        bare_state = VNWODeployState(
            n_roots=m,
            D_T=None,
            D_Z=None,
            W=torch.eye(m, dtype=torch.float64, device=self.device),
            log_scales=self.log_scales,
            model=self.model,
            mask_core=False,
            label="bare_F_warm",
        )
        _, h_fn = build_vnwo_guide(
            bare_state,
            self.ref,
            self.anchor,
            self.blocks,
            {},
            kind="bare_F",
            pilot_seed_tag={"lock": self.lock_id, "seed": self.seed, "role": "warm_guide"},
            pilot_outer=self.cfg.pilot_outer,
            chunk_size=self.cfg.chunk_size,
        )
        steps_done = 0
        for st_idx in range(self.cfg.warm_steps):
            if (perf_counter() - t0) >= self.cfg.warm_time_s:
                break
            samp = self.sampler.sample(
                h_fn,
                samples_per_chain=self.cfg.g_keep,
                burn_in=self.cfg.g_burn if st_idx == 0 else 0,
                thin=self.cfg.g_thin,
                reinit=(st_idx == 0),
            )
            rows = samp["rows"]
            weights = samp["weights"]
            gen_act = torch.Generator(device=self.device).manual_seed(
                stream_seed(
                    {"lock": self.lock_id, "seed": self.seed, "role": "warm_act", "step": st_idx}
                )
            )
            X, HX = evaluate_vnwo_action(
                bare_state,
                self.H,
                self.ref,
                self.anchor,
                self.anchor_cache,
                rows,
                method=self.cfg.action_method,
                threshold=self.cfg.threshold,
                draws=self.cfg.train_weak_draws,
                generator=gen_act,
                chunk_size=self.cfg.chunk_size,
            )
            jlist = self._compute_head_jacobians(rows, mask_core=False)
            try:
                res = vnwo_fixed_coeff_joint_step(
                    X.to(torch.float64),
                    HX.to(torch.float64),
                    bare_state.W,
                    jlist,
                    weights,
                    damping=self.cfg.damping,
                    reference_rows=self.cfg.reference_rows,
                    rtol=self.cfg.rtol,
                )
            except (ValueError, ArithmeticError):
                continue
            eta, scaled, _, _ = apply_vnwo_dual_cap(
                res.steps,
                res.tangent_norm,
                max_param_norm=self.current_param_cap,
                max_tangent_norm=self.current_tangent_cap,
            )
            cur = self._pack_params()
            self._load_params([p + s for p, s in zip(cur, scaled, strict=True)])
            steps_done += 1
        _sync_cuda(self.device)
        self.warm_done = True
        dt = perf_counter() - t0
        self.elapsed_wall_s += dt
        return {"warm_steps_done": steps_done, "warm_s": dt}

    def initialize_a0(self) -> dict[str, Any]:
        """Run initial full 48-dim Ritz selection A0."""
        _sync_cuda(self.device)
        t0 = perf_counter()
        a0 = select_vnwo_full(
            self.model,
            self.log_scales,
            self.H,
            self.ref,
            self.anchor,
            self.anchor_cache,
            self.blocks,
            seed_tag={
                "lock": self.lock_id,
                "case": self.spec.case_id,
                "seed": self.seed,
                "role": "A0",
            },
            device=self.device,
            n_roots=self.spec.n_roots,
            n_chains=self.cfg.a_chains,
            samples_per_chain=self.cfg.a_keep,
            burn_in=self.cfg.a_burn,
            thin=self.cfg.a_thin,
            pilot_outer=self.cfg.pilot_outer,
            action_method=self.cfg.action_method,
            threshold=self.cfg.threshold,
            weak_draws=self.cfg.train_weak_draws,
            rank_relative_eig=self.cfg.rank_relative_eig,
            chunk_size=self.cfg.chunk_size,
            cached_proposal=self.proposal,
        )
        if a0["status"] == "ok":
            self.D_T = torch.tensor(a0["D_T"], dtype=torch.float64, device=self.device)
            self.D_Z = torch.tensor(a0["D_Z"], dtype=torch.float64, device=self.device)
            self.W = torch.tensor(a0["W"], dtype=torch.float64, device=self.device)
        self.last_a_result = a0
        self.initialized_a0 = True
        _sync_cuda(self.device)
        dt = perf_counter() - t0
        self.elapsed_wall_s += dt
        return a0

    def run_macro_block(self) -> dict[str, Any]:
        """Execute one full Sec 7.2 macro-block: freeze guide -> 8 micro-steps -> A -> paired V."""
        if not self.initialized_a0:
            self.initialize_a0()

        _sync_cuda(self.device)
        t_blk0 = perf_counter()
        self.attempt += 1
        att = self.attempt
        timings = {
            "guide_s": 0.0,
            "mh_s": 0.0,
            "action_s": 0.0,
            "jac_s": 0.0,
            "solve_s": 0.0,
            "A_s": 0.0,
            "V_s": 0.0,
        }

        # Atomic snapshot of prev state (params + D_T, D_Z, W)
        prev_params = self._pack_params()
        prev_dt = self.D_T.detach().clone()
        prev_dz = self.D_Z.detach().clone()
        prev_w = self.W.detach().clone()
        prev_a = self.last_a_result

        # Freeze guide for this macro-block
        tg0 = perf_counter()
        prev_deploy = self.current_deploy_state(label="prev")
        guide_spec, h_fn = build_vnwo_guide(
            prev_deploy,
            self.ref,
            self.anchor,
            self.blocks,
            prev_a or {},
            kind=self.cfg.guide,
            H=self.H,
            anchor_cache=self.anchor_cache,
            pilot_seed_tag={"lock": self.lock_id, "seed": self.seed, "attempt": att},
            pilot_outer=self.cfg.pilot_outer,
            chunk_size=self.cfg.chunk_size,
        )
        _sync_cuda(self.device)
        timings["guide_s"] = perf_counter() - tg0

        micro_logs: list[dict[str, Any]] = []
        micro_ok = 0
        for ms in range(self.cfg.micro_steps):
            tm0 = perf_counter()
            samp = self.sampler.sample(
                h_fn,
                samples_per_chain=self.cfg.g_keep,
                burn_in=self.cfg.g_burn if (att == 1 and ms == 0) else (8 if ms == 0 else 0),
                thin=self.cfg.g_thin,
                reinit=(att == 1 and ms == 0),
            )
            _sync_cuda(self.device)
            timings["mh_s"] += perf_counter() - tm0

            rows = samp["rows"]
            weights = samp["weights"]

            ta0 = perf_counter()
            cur_state = self.current_deploy_state(label="micro")
            gen_act = torch.Generator(device=self.device).manual_seed(
                stream_seed(
                    {"lock": self.lock_id, "seed": self.seed, "role": "G_act", "att": att, "ms": ms}
                )
            )
            X, HX = evaluate_vnwo_action(
                cur_state,
                self.H,
                self.ref,
                self.anchor,
                self.anchor_cache,
                rows,
                method=self.cfg.action_method,
                threshold=self.cfg.threshold,
                draws=self.cfg.train_weak_draws,
                generator=gen_act,
                chunk_size=self.cfg.chunk_size,
            )
            _sync_cuda(self.device)
            timings["action_s"] += perf_counter() - ta0

            tj0 = perf_counter()
            jlist = self._compute_head_jacobians(rows, mask_core=True)
            _sync_cuda(self.device)
            timings["jac_s"] += perf_counter() - tj0

            ts0 = perf_counter()
            try:
                step_res = vnwo_fixed_coeff_joint_step(
                    X.to(torch.float64),
                    HX.to(torch.float64),
                    self.W,
                    jlist,
                    weights,
                    damping=self.cfg.damping,
                    reference_rows=self.cfg.reference_rows,
                    rtol=self.cfg.rtol,
                )
            except (ValueError, ArithmeticError) as exc:
                _sync_cuda(self.device)
                timings["solve_s"] += perf_counter() - ts0
                micro_logs.append({"ms": ms, "status": "solve_fail", "reason": str(exc)})
                continue

            eta, scaled, p_norm, clip_by = apply_vnwo_dual_cap(
                step_res.steps,
                step_res.tangent_norm,
                max_param_norm=self.current_param_cap,
                max_tangent_norm=self.current_tangent_cap,
            )
            cur_p = self._pack_params()
            self._load_params([p + s for p, s in zip(cur_p, scaled, strict=True)])
            _sync_cuda(self.device)
            timings["solve_s"] += perf_counter() - ts0
            micro_ok += 1
            micro_logs.append(
                {
                    "ms": ms,
                    "status": "ok",
                    "n_unique": samp["n_unique"],
                    "unique_ratio": samp["unique_ratio"],
                    "accept_local": samp["accept_local"],
                    "accept_global": samp["accept_global"],
                    "ridge": step_res.ridge,
                    "predicted_slope": step_res.predicted_slope,
                    "param_norm": p_norm,
                    "tangent_norm": step_res.tangent_norm,
                    "eta": eta,
                    "clipped_by": clip_by,
                    "normal_error": step_res.normal_error,
                    "physical_cond": step_res.physical_cond,
                }
            )

        # Kept state = updated network with old D_T, D_Z, W
        kept_deploy = self.current_deploy_state(label="kept")

        # Full 48-dim Ritz reselection on independent A panel
        ta_sel0 = perf_counter()
        new_a = select_vnwo_full(
            self.model,
            self.log_scales,
            self.H,
            self.ref,
            self.anchor,
            self.anchor_cache,
            self.blocks,
            seed_tag={
                "lock": self.lock_id,
                "case": self.spec.case_id,
                "seed": self.seed,
                "role": "A",
                "att": att,
            },
            device=self.device,
            n_roots=self.spec.n_roots,
            n_chains=self.cfg.a_chains,
            samples_per_chain=self.cfg.a_keep,
            burn_in=self.cfg.a_burn,
            thin=self.cfg.a_thin,
            pilot_outer=self.cfg.pilot_outer,
            action_method=self.cfg.action_method,
            threshold=self.cfg.threshold,
            weak_draws=self.cfg.train_weak_draws,
            rank_relative_eig=self.cfg.rank_relative_eig,
            chunk_size=self.cfg.chunk_size,
            cached_proposal=self.proposal,
        )
        _sync_cuda(self.device)
        timings["A_s"] = perf_counter() - ta_sel0

        new_deploy: VNWODeployState | None = None
        if new_a["status"] == "ok":
            self.consecutive_rank_fail = 0
            new_deploy = VNWODeployState(
                n_roots=self.spec.n_roots,
                D_T=torch.tensor(new_a["D_T"], dtype=torch.float64, device=self.device),
                D_Z=torch.tensor(new_a["D_Z"], dtype=torch.float64, device=self.device),
                W=torch.tensor(new_a["W"], dtype=torch.float64, device=self.device),
                log_scales=self.log_scales.detach().clone(),
                model=self.model,
                mask_core=True,
                label="new",
            )
        else:
            self.consecutive_rank_fail += 1

        # Paired Role V comparing (prev, kept, new) on a fresh independent V panel!
        # Note: prev_deploy needs prev_params; we temporarily build a lightweight clone or
        # evaluate prev first? Since evaluate_paired_v_panel evaluates all states on the same
        # rows, we make a lightweight model copy ONLY for prev_deploy during V evaluation!
        tv0 = perf_counter()
        prev_model_copy = build_case_spin_heads(
            self.H.space, self.spec, self.seed, width=self.width, sets=self.sets, device=self.device
        )
        prev_model_copy.eval()
        with torch.no_grad():
            for lay_c, theta in zip(
                [RealParameterLayout(h) for h in prev_model_copy.states], prev_params, strict=True
            ):
                for p, v in zip(lay_c.parameters, lay_c.unflatten(theta), strict=True):
                    p.copy_(v)
        prev_eval_state = VNWODeployState(
            n_roots=self.spec.n_roots,
            D_T=prev_dt,
            D_Z=prev_dz,
            W=prev_w,
            log_scales=self.log_scales.detach().clone(),
            model=prev_model_copy,
            mask_core=True,
            label="prev",
        )
        v_check = evaluate_paired_v_panel(
            prev_eval_state,
            kept_deploy,
            new_deploy,
            self.H,
            self.ref,
            self.anchor,
            self.anchor_cache,
            seed_tag={
                "lock": self.lock_id,
                "case": self.spec.case_id,
                "seed": self.seed,
                "role": "V",
                "att": att,
            },
            device=self.device,
            center_Eh=self.center_Eh,
            n_groups=self.cfg.v_groups,
            samples_per_group=self.cfg.v_keep,
            burn_in=self.cfg.v_burn,
            thin=self.cfg.v_thin,
            action_method=self.cfg.action_method,
            threshold=self.cfg.threshold,
            weak_draws=self.cfg.train_weak_draws,
            chunk_size=self.cfg.chunk_size,
            cached_proposal=self.proposal,
        )
        del prev_model_copy
        _sync_cuda(self.device)
        timings["V_s"] = perf_counter() - tv0

        # Apply exact Section 7.2 V-rule:
        # 1) Choose candidate between new and kept:
        #    Prefer new unless new failed or new_minus_kept trace LCB95 > 0.
        use_new = False
        if new_deploy is not None and v_check.get("new_minus_kept", {}).get("status") == "ok":
            nmk = v_check["new_minus_kept"]
            if nmk["d_trace_lcb95_mEh"] <= 0.0:
                use_new = True

        cand_key = "new_minus_prev" if use_new else "kept_minus_prev"
        cmp_prev = v_check.get(cand_key, {"status": "unresolved"})
        accepted = False
        decision_reason = "unresolved_v"

        if cmp_prev.get("status") == "ok":
            trace_degraded = cmp_prev["d_trace_lcb95_mEh"] > 0.0
            gs_degraded = cmp_prev["d_gs_lcb95_mEh"] > 1.0
            if trace_degraded or gs_degraded:
                accepted = False
                decision_reason = (
                    "rollback_trace_degraded" if trace_degraded else "rollback_gs_degraded"
                )
            else:
                accepted = True
                decision_reason = "accept_new" if use_new else "accept_kept"

        if accepted:
            self.macro_step += 1
            self.accepted_blocks += 1
            self.consecutive_rollbacks = 0
            if use_new and new_deploy is not None:
                self.D_T = new_deploy.D_T.detach().clone()
                self.D_Z = new_deploy.D_Z.detach().clone()
                self.W = new_deploy.W.detach().clone()
                self.last_a_result = new_a
            else:
                # Keep updated network parameters and previous D_T, D_Z, W
                self.D_T = prev_dt
                self.D_Z = prev_dz
                self.W = prev_w
        else:
            # Atomic rollback to prev!
            self._load_params(prev_params)
            self.D_T = prev_dt
            self.D_Z = prev_dz
            self.W = prev_w
            self.last_a_result = prev_a
            self.rejected_blocks += 1
            self.consecutive_rollbacks += 1
            self.current_param_cap *= 0.5
            self.current_tangent_cap *= 0.5

        if self.consecutive_rollbacks >= self.cfg.abort_consecutive_rollbacks:
            self.aborted_reason = f"consecutive_rollbacks_{self.consecutive_rollbacks}"
        elif self.consecutive_rank_fail >= self.cfg.abort_consecutive_rank_fail:
            self.aborted_reason = f"consecutive_rank_fail_{self.consecutive_rank_fail}"

        _sync_cuda(self.device)
        dt_blk = perf_counter() - t_blk0
        self.elapsed_wall_s += dt_blk
        timings["total_s"] = dt_blk

        peak_alloc_mib = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024**2))
            if self.device.type == "cuda"
            else 0.0
        )
        peak_res_mib = (
            float(torch.cuda.max_memory_reserved(self.device) / (1024**2))
            if self.device.type == "cuda"
            else 0.0
        )

        return {
            "attempt": att,
            "macro_step": self.macro_step,
            "accepted": accepted,
            "decision_reason": decision_reason,
            "guide_kind": guide_spec.kind,
            "micro_ok": micro_ok,
            "micro_steps": self.cfg.micro_steps,
            "a_status": new_a["status"],
            "a_energies_Eh": new_a.get("energies_Eh"),
            "a_external_mass_exc": new_a.get("external_mass_exc_mean"),
            "a_wave_op_sigma_min_A": new_a.get("wave_op_sigma_min_A"),
            "v_check": v_check,
            "current_param_cap": self.current_param_cap,
            "current_tangent_cap": self.current_tangent_cap,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "consecutive_rank_fail": self.consecutive_rank_fail,
            "aborted_reason": self.aborted_reason,
            "elapsed_wall_s": self.elapsed_wall_s,
            "timings": timings,
            "peak_alloc_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
            "model_digest": model_parameter_digest(self.model),
            "micro_logs": micro_logs,
        }

    def save_deploy(self, path: Path) -> None:
        payload = {
            "schema": "nqs.vnwo.phase5.deploy.v1",
            "lock_id": self.lock_id,
            "case_id": self.spec.case_id,
            "seed": self.seed,
            "width": self.width,
            "sets": self.sets,
            "n_roots": self.spec.n_roots,
            "macro_step": self.macro_step,
            "attempt": self.attempt,
            "elapsed_wall_s": self.elapsed_wall_s,
            "reference_digest": self.ref.digest,
            "anchor_digest": self.anchor.digest,
            "model_digest": model_parameter_digest(self.model),
            "model_state_dict": {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in self.model.state_dict().items()
            },
            "log_scales": self.log_scales.detach().cpu().clone(),
            "D_T": self.D_T.detach().cpu().clone(),
            "D_Z": self.D_Z.detach().cpu().clone(),
            "W": self.W.detach().cpu().clone(),
            "mask_core": True,
        }
        atomic_torch_save(path, payload)

    def save_restart(self, path: Path) -> None:
        # Strip large numpy arrays from last_a_result except S_full, L_Z needed for guide
        a_min = None
        if self.last_a_result is not None:
            a_min = {
                "status": self.last_a_result.get("status"),
                "neural_rank": self.last_a_result.get("neural_rank", 0),
                "L_Z": self.last_a_result.get("L_Z"),
                "S_full": self.last_a_result.get("S_full"),
            }
        payload = {
            "schema": "nqs.vnwo.phase5.restart.v1",
            "lock_id": self.lock_id,
            "case_id": self.spec.case_id,
            "seed": self.seed,
            "width": self.width,
            "sets": self.sets,
            "macro_step": self.macro_step,
            "attempt": self.attempt,
            "accepted_blocks": self.accepted_blocks,
            "rejected_blocks": self.rejected_blocks,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "consecutive_rank_fail": self.consecutive_rank_fail,
            "current_param_cap": self.current_param_cap,
            "current_tangent_cap": self.current_tangent_cap,
            "elapsed_wall_s": self.elapsed_wall_s,
            "warm_done": self.warm_done,
            "initialized_a0": self.initialized_a0,
            "aborted_reason": self.aborted_reason,
            "reference_digest": self.ref.digest,
            "anchor_digest": self.anchor.digest,
            "model_digest": model_parameter_digest(self.model),
            "model_state_dict": {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in self.model.state_dict().items()
            },
            "log_scales": self.log_scales.detach().cpu().clone(),
            "D_T": self.D_T.detach().cpu().clone(),
            "D_Z": self.D_Z.detach().cpu().clone(),
            "W": self.W.detach().cpu().clone(),
            "last_a_min": a_min,
            "sampler_state": self.sampler.state_dict(),
            "torch_cpu_rng": torch.get_rng_state().cpu(),
            "torch_cuda_rng": (
                torch.cuda.get_rng_state(self.device).cpu() if self.device.type == "cuda" else None
            ),
        }
        atomic_torch_save(path, payload)

    def load_restart(self, path: Path) -> dict[str, Any]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("schema") != "nqs.vnwo.phase5.restart.v1":
            raise ValueError(f"Unsupported vNWO restart schema: {ck.get('schema')}")
        if int(ck["seed"]) != self.seed or str(ck["case_id"]) != self.spec.case_id:
            raise ValueError("vNWO restart identity mismatch")
        if ck["reference_digest"] != self.ref.digest or ck["anchor_digest"] != self.anchor.digest:
            raise ValueError("vNWO restart reference/anchor digest mismatch")
        self.model.load_state_dict(
            {
                k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in ck["model_state_dict"].items()
            }
        )
        if model_parameter_digest(self.model) != ck["model_digest"]:
            raise ValueError("vNWO restart model digest mismatch")
        self.log_scales = ck["log_scales"].to(device=self.device, dtype=torch.float64)
        self.D_T = ck["D_T"].to(device=self.device, dtype=torch.float64)
        self.D_Z = ck["D_Z"].to(device=self.device, dtype=torch.float64)
        self.W = ck["W"].to(device=self.device, dtype=torch.float64)
        self.macro_step = int(ck["macro_step"])
        self.attempt = int(ck["attempt"])
        self.accepted_blocks = int(ck["accepted_blocks"])
        self.rejected_blocks = int(ck["rejected_blocks"])
        self.consecutive_rollbacks = int(ck["consecutive_rollbacks"])
        self.consecutive_rank_fail = int(ck["consecutive_rank_fail"])
        self.current_param_cap = float(ck["current_param_cap"])
        self.current_tangent_cap = float(ck["current_tangent_cap"])
        self.elapsed_wall_s = float(ck["elapsed_wall_s"])
        self.warm_done = bool(ck["warm_done"])
        self.initialized_a0 = bool(ck["initialized_a0"])
        self.aborted_reason = ck.get("aborted_reason")
        self.last_a_result = ck.get("last_a_min")
        self.sampler.load_state_dict(ck["sampler_state"])
        if ck.get("torch_cpu_rng") is not None:
            torch.set_rng_state(ck["torch_cpu_rng"].to(dtype=torch.uint8, device="cpu"))
        if self.device.type == "cuda" and ck.get("torch_cuda_rng") is not None:
            torch.cuda.set_rng_state(
                ck["torch_cuda_rng"].to(dtype=torch.uint8, device="cpu"), device=self.device
            )
        return ck

    def train_until_budget(
        self,
        out_dir: Path,
        *,
        max_wall_s: float = 1200.0,
        max_blocks: int = 1000,
        checkpoints_s: tuple[float, ...] = (300.0, 600.0, 1200.0),
    ) -> dict[str, Any]:
        """Run or resume training up to ``max_wall_s`` (including save/tail reserve)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        restart_path = out_dir / "restart.pt"
        deploy_path = out_dir / "deploy.pt"
        traj_path = out_dir / "trajectory.jsonl"

        if restart_path.exists() and self.attempt == 0 and not self.initialized_a0:
            self.load_restart(restart_path)

        if self.cfg.warm_enabled and not self.warm_done:
            self.run_bare_f_warmup()

        if not self.initialized_a0:
            self.initialize_a0()
            self.save_deploy(out_dir / "deploy_0000s.pt")
            self.save_deploy(deploy_path)
            self.save_restart(restart_path)

        saved_marks = {c for c in checkpoints_s if (out_dir / f"deploy_{int(c):04d}s.pt").exists()}
        est_block_s = 15.0

        with traj_path.open("a", encoding="utf-8") as fh:
            while (
                self.attempt < max_blocks
                and self.aborted_reason is None
                and (self.elapsed_wall_s + est_block_s + self.cfg.tail_reserve_s) <= max_wall_s
            ):
                rec = self.run_macro_block()
                est_block_s = float(rec["timings"]["total_s"])
                fh.write(json.dumps(rec) + "\n")
                fh.flush()

                t_io0 = perf_counter()
                self.save_deploy(deploy_path)
                self.save_restart(restart_path)
                for mark in checkpoints_s:
                    if mark not in saved_marks and self.elapsed_wall_s >= mark:
                        self.save_deploy(out_dir / f"deploy_{int(mark):04d}s.pt")
                        saved_marks.add(mark)
                self.elapsed_wall_s += perf_counter() - t_io0

        # Always save final checkpoint at end of budget
        self.save_deploy(deploy_path)
        self.save_restart(restart_path)
        if checkpoints_s and checkpoints_s[-1] not in saved_marks:
            self.save_deploy(out_dir / f"deploy_{int(checkpoints_s[-1]):04d}s.pt")

        return {
            "seed": self.seed,
            "lock_id": self.lock_id,
            "attempt": self.attempt,
            "macro_step": self.macro_step,
            "accepted_blocks": self.accepted_blocks,
            "rejected_blocks": self.rejected_blocks,
            "elapsed_wall_s": self.elapsed_wall_s,
            "aborted_reason": self.aborted_reason,
            "model_digest": model_parameter_digest(self.model),
        }
