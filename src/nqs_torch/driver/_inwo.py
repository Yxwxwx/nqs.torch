"""Iterative Neural Wave Operator (iNWO) macro-iteration driver.

Implements the finite-capacity iCI-inspired NWO workflow (Phase 4):
  - Fixed minimal spin-complete core T and analytic anchor Z^0 (B_0 = [T, Z^0]).
  - Dynamic committed state X_k = T D_T + Z^0 D_Z + Q F_{theta_k} W_k (1 deployable group).
  - Residual-driven independent-head correction Xi = Q_k G_phi under positive pattern-mean
    diagonal preconditioner M_i(x) = max(bar{D}_{omega(x)} - eps_i, delta).
  - Nested two-stage metric/force estimation (b_J metric rows, b_H source rows, common Q).
  - Secondary block Theta = (P_k - P_{X_k}) H Xi and protected 3m-dim variational Ritz.
  - Lossless Cycle-1 algebraic fold and Cycle >= 2 finite-capacity student distillation
    (at most 2 live network groups, at most 1 trainable).
  - Atomic commit / full rollback with strict attempt accounting and self-contained deployable
    checkpoints.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import torch

from nqs_torch.estimator._inwo import (
    INWODeployState,
    build_secondary_columns,
    evaluate_inwo_action,
    evaluate_inwo_state,
    evaluate_paired_validation_groups,
    fit_frozen_projection,
    fold_first_cycle_coefficients,
    solve_inwo_variational_ritz,
)
from nqs_torch.estimator._nwo import NWOReference, _evaluate_model_amplitudes
from nqs_torch.estimator._nwo_phase1 import (
    NWOAnalyticAnchor,
    QProjectedFamily,
    pattern_mean_diagonal,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._inwo import (
    align_teacher_clusters_procrustes,
    inwo_projected_design_and_force,
    merge_duplicate_rows,
    solve_distill_linear_coefficients,
    solve_inwo_linear_step,
)
from nqs_torch.local_energy import AnchorActionCache, apply_operator


@dataclass(frozen=True)
class INWOActionConfig:
    """Hamiltonian action configuration for training and macro-step panels."""

    method: str = "semistochastic"
    threshold: float = 0.02
    train_weak_draws: int = 128
    eval_weak_draws: int = 128
    chunk_size: int = 1024


@dataclass(frozen=True)
class INWOSamplingConfig:
    """Center panel configuration supporting both exact small systems and non-enumerative MC."""

    mode: str = "mc"  # "exact" (small systems only) or "mc" (non-enumerative)
    b_source: int = 512
    metric_ratio: int = 1  # b_J / b_H in {1, 2, 4}
    center_mode: str = "nested_common_projector"  # "same" or "nested_common_projector"
    eval_outer: int = 512
    eval_groups: int = 4
    distill_outer: int = 512
    allow_exact_enumeration: bool = False
    max_exact_dim: int = 20000


@dataclass(frozen=True)
class INWOCorrectionConfig:
    """Independent-head correction solver configuration."""

    floor_Eh: float = 0.05
    ridge_trace_over_params: float = 1e-3
    micro_steps: int = 4
    max_param_step: float = 0.5
    max_amp_change: float = 0.5
    backtrack_factors: tuple[float, ...] = (1.0, 0.5, 0.25)
    jacobian_chunk_size: int = 256
    cluster_mean_precond: bool = False
    rtol: float = 1e-9


@dataclass(frozen=True)
class INWOCompressionConfig:
    """Finite-capacity restart / student distillation configuration."""

    min_keep: float = 0.70
    ground_tolerance_mEh: float = 1.0
    first_round_fold_rel_tol: float = 1e-9
    distill_steps: int = 8
    distill_ridge: float = 1e-4
    distill_lr: float = 0.8
    distill_max_param_step: float = 0.5
    clusters: tuple[tuple[int, ...], ...] | None = None
    min_repeat_cos_sq: float = 0.90
    accept_tolerance_mEh: float = 0.0


@dataclass
class INWOCycleReport:
    """Structured per-attempt report for an iNWO macro-cycle."""

    attempt: int
    cycle_before: int
    cycle_after: int
    commit_version: int
    status: str  # "committed", "rejected", "unresolved", "numerical_failure"
    reason: str
    folded_lossless: bool
    old_energies_Eh: list[float]
    teacher_energies_Eh: list[float]
    student_energies_Eh: list[float]
    L_trace_gain_mEh: float
    N_trace_gain_mEh: float
    L_exc_gain_mEh: float
    N_exc_gain_mEh: float
    ground_drift_mEh: float
    fold_rel_error: float | None = None
    repeat_min_cos2: float | None = None
    timings_s: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _clone_model(model: torch.nn.Module) -> torch.nn.Module:
    cloned = copy.deepcopy(model)
    cloned.eval()
    return cloned


def _eval_q_model(
    model: torch.nn.Module,
    ref: NWOReference,
    x: torch.Tensor,
    log_scales: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    amp = _evaluate_model_amplitudes(model, x, log_scales.to(x.device), chunk_size=chunk_size)
    cm = ref.is_core_mask(x)
    return amp.masked_fill(cm[:, None], 0.0)


def _subspace_trace_and_energies(
    X: torch.Tensor,
    HX: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[float, torch.Tensor]:
    """Compute Re Tr(S^{-1} K) and diagonal Rayleigh quotients for frozen columns X."""
    dtype = torch.promote_types(X.dtype, HX.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    sw = (
        torch.ones(len(X), dtype=torch.float64, device=X.device)
        if weights is None
        else weights.to(device=X.device, dtype=torch.float64).sqrt()
    ).to(dtype)
    xw = X.to(dtype) * sw[:, None]
    hxw = HX.to(dtype) * sw[:, None]
    S = 0.5 * (xw.mH @ xw + (xw.mH @ xw).mH)
    K = 0.5 * (xw.mH @ hxw + (xw.mH @ hxw).mH)
    s_inv_k = torch.linalg.solve(S, K)
    trace = float(torch.trace(s_inv_k).real.item())
    diag_e = (K.diagonal().real / S.diagonal().real.clamp_min(1e-30)).to(torch.float64)
    return trace, diag_e


class IterativeNeuralWaveOperator:
    """Composable iNWO driver with exact small-system and non-enumerative MC paths."""

    def __init__(
        self,
        *,
        hamiltonian: Any,
        reference: NWOReference,
        anchor: NWOAnalyticAnchor,
        states: torch.nn.Module,
        n_roots: int,
        action: INWOActionConfig = INWOActionConfig(),
        sampling: INWOSamplingConfig = INWOSamplingConfig(),
        correction: INWOCorrectionConfig = INWOCorrectionConfig(),
        compression: INWOCompressionConfig = INWOCompressionConfig(),
        panel_sampler: Callable[[int, torch.Generator, str], tuple[torch.Tensor, torch.Tensor]]
        | None = None,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.H = hamiltonian
        self.ref = reference
        self.anchor = anchor
        self.device = torch.device(device)
        self.n_roots = int(n_roots)
        self.action_cfg = action
        self.sampling_cfg = sampling
        self.correction_cfg = correction
        self.compression_cfg = compression
        self.seed = int(seed)
        self._panel_sampler = panel_sampler

        # Enforce non-enumerative safety guard unless explicitly opted in for tiny systems.
        if sampling.mode == "exact":
            if not sampling.allow_exact_enumeration:
                raise ValueError(
                    "Exact enumeration mode requires allow_exact_enumeration=True (small systems only)"
                )
            dim = int(reference.space.index.dimension)
            if dim > int(sampling.max_exact_dim):
                raise MemoryError(
                    f"Exact mode refused: Hilbert dimension {dim} > max_exact_dim {sampling.max_exact_dim}"
                )

        self._initial_template = _clone_model(states).to(self.device)
        self._anchor_cache = AnchorActionCache.from_anchor(reference, anchor, device=self.device)
        self._rng = torch.Generator(device="cpu").manual_seed(self.seed)
        self._action_rng = torch.Generator(device="cpu").manual_seed(self.seed + 100003)

        self.committed: INWODeployState | None = None
        self.attempt: int = 0
        self.commit_version: int = 0
        self._exact_rows: torch.Tensor | None = None
        self._exact_weights: torch.Tensor | None = None
        self._exact_B0: torch.Tensor | None = None
        self._exact_HB0: torch.Tensor | None = None

        if self.compression_cfg.clusters is None:
            self._clusters: tuple[tuple[int, ...], ...] = tuple((i,) for i in range(self.n_roots))
        else:
            self._clusters = self.compression_cfg.clusters

    def _next_stream_gen(
        self, tag: str, *, device: torch.device | str | None = None
    ) -> torch.Generator:
        # Derive stream seed deterministically from (seed, attempt, tag) so that:
        # 1) Exact segmented resume reproduces identical streams;
        # 2) After rollback, incrementing attempt guarantees fresh panels (no identical retry loop).
        h = hashlib.sha256(f"{self.seed}:{self.attempt}:{tag}".encode("utf-8")).digest()
        s = int.from_bytes(h[:8], "little") & ((1 << 63) - 1)
        dev = "cpu" if device is None else device
        return torch.Generator(device=dev).manual_seed(s)

    def _draw_panel(self, n_outer: int, role: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x [B, L], weights [B])`` with exact core rows + outer draws."""
        if self.sampling_cfg.mode == "exact":
            if self._exact_rows is None:
                dim = int(self.ref.space.index.dimension)
                idx = torch.arange(dim, dtype=torch.int64)
                self._exact_rows = self.ref.space.index.unrank(idx).to(self.device)
                self._exact_weights = torch.ones(dim, dtype=torch.float64, device=self.device)
            assert self._exact_rows is not None and self._exact_weights is not None
            return self._exact_rows, self._exact_weights

        gen = self._next_stream_gen(f"panel_{role}")
        if self._panel_sampler is not None:
            return self._panel_sampler(int(n_outer), gen, role)

        # Built-in non-enumerative stratified panel: exact core + anchor/uniform mixture outer.
        core_rows = self.ref.space.index.unrank(self.ref.core_keys.cpu()).to(self.device)
        n_core = len(core_rows)
        anc_keys = self.anchor.keys.cpu()
        anc_mass = self.anchor.values.detach().abs().square().sum(dim=-1).double().cpu()
        anc_prob = anc_mass / anc_mass.sum().clamp_min(1e-30)
        dim = int(self.ref.space.index.dimension)

        # Mixture on outer: 0.80 anchor support + 0.20 uniform sector (excluding core via rejection).
        n_anc_draw = int(round(0.80 * n_outer))
        n_uni_draw = max(1, int(n_outer) - n_anc_draw)
        anc_idx = torch.multinomial(anc_prob, max(1, n_anc_draw), replacement=True, generator=gen)
        drawn_anc = anc_keys[anc_idx]
        drawn_uni = torch.randint(0, dim, (n_uni_draw,), dtype=torch.int64, generator=gen)
        outer_keys = torch.cat((drawn_anc, drawn_uni), dim=0)
        outer_rows = self.ref.space.index.unrank(outer_keys).to(self.device)
        is_core = self.ref.is_core_mask(outer_rows)
        outer_rows = outer_rows[~is_core]
        outer_keys = outer_keys[~is_core.cpu()]

        # Compute exact mixture point probability q(k) = 0.80 * p_anc(k) + 0.20 / dim.
        pos = torch.searchsorted(anc_keys, outer_keys).clamp_max(len(anc_keys) - 1)
        in_anc = anc_keys[pos] == outer_keys
        p_anc = torch.where(in_anc, anc_prob[pos], torch.zeros_like(anc_prob[pos]))
        q_prob = 0.80 * p_anc + 0.20 / float(dim)
        w_outer = (1.0 / (float(max(1, len(outer_rows))) * q_prob.clamp_min(1e-300))).to(
            self.device
        )

        x_all = torch.cat((core_rows, outer_rows), dim=0)
        w_all = torch.cat(
            (torch.ones(n_core, dtype=torch.float64, device=self.device), w_outer), dim=0
        )
        x_m, w_m, _ = merge_duplicate_rows(x_all, w_all)
        return x_m, w_m

    @torch.no_grad()
    def _eval_B0_and_HB0(
        self, x: torch.Tensor, gen: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T_x = self.ref.lookup_T(x)
        HT_x = self.ref.lookup_HT(x)
        Z_x = self.anchor.lookup(self.ref.space, x)
        HZ_x, _ = self._anchor_cache.evaluate(
            self.H,
            self.anchor.keys,
            self.anchor.values,
            x,
            chunk_size=min(256, self.action_cfg.chunk_size),
        )
        return torch.cat((T_x, Z_x), dim=1), torch.cat((HT_x, HZ_x), dim=1)

    @torch.no_grad()
    def _calibrate_log_scales(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        w: torch.Tensor,
        *,
        target_norm: float = 0.05,
    ) -> torch.Tensor:
        """Calibrate per-head log scales so weighted L2 norm ||D_w Q psi_j||_2 ~= target_norm."""
        ext = ~self.ref.is_core_mask(x)
        if bool(ext.any()):
            x_ext = x[ext]
            w_ext = w[ext].to(device=self.device, dtype=torch.float64).clamp_min(1e-300)
        else:
            x_ext = x
            w_ext = w.to(device=self.device, dtype=torch.float64).clamp_min(1e-300)
        log_w = w_ext.log()
        m = int(getattr(model, "n_states", self.n_roots))
        scales = torch.zeros(m, dtype=torch.float64, device=self.device)
        outs = []
        for chunk in x_ext.split(max(1, self.action_cfg.chunk_size)):
            lp = model(chunk)
            if lp.ndim == 1:
                lp = lp.unsqueeze(1)
            outs.append(lp.real.to(torch.float64))
        vals = torch.cat(outs, dim=0)
        finite = torch.isfinite(vals)
        log_target = math.log(max(float(target_norm), 1e-12))
        for j in range(m):
            mask_j = finite[:, j]
            if bool(mask_j.any()):
                log_norm = 0.5 * torch.logsumexp(2.0 * vals[mask_j, j] + log_w[mask_j], dim=0)
                scales[j] = log_norm - log_target
        return scales

    @torch.no_grad()
    def initialize(
        self,
        *,
        start: str = "anchor",
        warm_state: INWODeployState | None = None,
        exact_blocks: dict[str, Any] | None = None,
    ) -> INWODeployState:
        """Initialize committed state from exact ``[T, Z^0]``, sampled anchor, or warm state."""
        if start == "warm":
            if warm_state is None:
                raise ValueError("warm_state must be provided when start='warm'")
            self.committed = copy.deepcopy(warm_state)
            return self.committed
        if start == "exact_anchor":
            if exact_blocks is None:
                raise ValueError("exact_blocks (A, S_ZZ, K_ZZ, K_TZ) required for exact_anchor")
            A = torch.as_tensor(exact_blocks["A"], dtype=torch.float64, device=self.device)
            S_ZZ = torch.as_tensor(exact_blocks["S_ZZ"], dtype=torch.float64, device=self.device)
            K_ZZ = torch.as_tensor(exact_blocks["K_ZZ"], dtype=torch.float64, device=self.device)
            K_TZ = torch.as_tensor(exact_blocks["K_TZ"], dtype=torch.float64, device=self.device)
            p = int(A.shape[0])
            m = int(S_ZZ.shape[0])
            S_tz = torch.eye(p + m, dtype=torch.float64, device=self.device)
            S_tz[p:, p:] = 0.5 * (S_ZZ + S_ZZ.mH)
            K_tz = torch.zeros((p + m, p + m), dtype=torch.float64, device=self.device)
            K_tz[:p, :p] = 0.5 * (A + A.mH)
            K_tz[:p, p:] = K_TZ
            K_tz[p:, :p] = K_TZ.mH
            K_tz[p:, p:] = 0.5 * (K_ZZ + K_ZZ.mH)
            s_ev, s_vec = torch.linalg.eigh(S_tz)
            w_mat = s_vec / s_ev.clamp_min(1e-14).sqrt()[None, :]
            k_w = 0.5 * (w_mat.mH @ K_tz @ w_mat + (w_mat.mH @ K_tz @ w_mat).mH)
            e_tz, r_tz = torch.linalg.eigh(k_w)
            c_tz = w_mat @ r_tz[:, : self.n_roots]
            x_cal, w_cal = self._draw_panel(self.sampling_cfg.eval_outer, "init_scale_cal")
            log_scales = self._calibrate_log_scales(self._initial_template, x_cal, w_cal)
            self.committed = INWODeployState(
                D_T=c_tz[:p, :].clone(),
                D_Z=c_tz[p:, :].clone(),
                W=None,
                log_scales=log_scales,
                model=None,
                energies_Eh=e_tz[: self.n_roots].real.to(torch.float64).clone(),
                cycle=0,
                commit_version=0,
                metadata={"start": "exact_anchor", "init_rank": p + m},
            )
            return self.committed
        if start != "anchor":
            raise ValueError(f"Unsupported start mode: {start!r}")

        x, w = self._draw_panel(self.sampling_cfg.eval_outer, "init_anchor")
        gen = self._next_stream_gen("init_action", device=self.device)
        B0, HB0 = self._eval_B0_and_HB0(x, gen=gen)
        ritz = solve_inwo_variational_ritz(
            B0,
            HB0,
            n_roots=self.n_roots,
            n_protected=0,
            weights=w,
            rtol=self.correction_cfg.rtol,
        )
        if ritz.status != "ok":
            raise RuntimeError(f"Anchor initialization failed: {ritz.reason}")

        p = self.ref.p
        D_T = ritz.coefficients[:p, :].clone()
        D_Z = ritz.coefficients[p:, :].clone()
        log_scales = self._calibrate_log_scales(self._initial_template, x, w)
        self.committed = INWODeployState(
            D_T=D_T,
            D_Z=D_Z,
            W=None,
            log_scales=log_scales,
            model=None,
            energies_Eh=ritz.energies.clone(),
            cycle=0,
            commit_version=0,
            metadata={"start": "anchor", "init_rank": ritz.effective_rank},
        )
        return self.committed

    def _snapshot_rngs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._rng.get_state().clone(), self._action_rng.get_state().clone()

    def _restore_rngs(self, snap: tuple[torch.Tensor, torch.Tensor]) -> None:
        self._rng.set_state(snap[0])
        self._action_rng.set_state(snap[1])

    def _build_B_and_HB(
        self,
        old: INWODeployState,
        x: torch.Tensor,
        *,
        action_draws: int,
        gen: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(B_k, HB_k, X_k, HX_k)`` where ``B_k = [T, Z^0]`` (cycle 0) or ``[T, Z^0, X_k]``."""
        T_x = self.ref.lookup_T(x)
        HT_x = self.ref.lookup_HT(x)
        Z_x = self.anchor.lookup(self.ref.space, x)
        HZ_x, _ = self._anchor_cache.evaluate(
            self.H,
            self.anchor.keys,
            self.anchor.values,
            x,
            chunk_size=min(256, self.action_cfg.chunk_size),
        )
        B0 = torch.cat((T_x, Z_x), dim=1)
        HB0 = torch.cat((HT_x, HZ_x), dim=1)
        dtype = torch.promote_types(B0.dtype, old.D_T.dtype)
        dtype = torch.complex128 if dtype.is_complex else torch.float64
        D0 = torch.cat((old.D_T, old.D_Z), dim=0).to(device=x.device, dtype=dtype)
        X_k = B0.to(dtype) @ D0
        HX_k = HB0.to(dtype) @ D0
        if old.has_neural_columns:
            assert old.model is not None and old.W is not None
            log_sc = old.log_scales.to(x.device)
            q_fam = QProjectedFamily(old.model, self.ref)
            F_x = q_fam.amplitude(x, log_scale=log_sc[None, :])
            HF_x = apply_operator(
                self.H,
                q_fam,
                x,
                log_scale=log_sc[None, :],
                method=self.action_cfg.method,
                threshold=self.action_cfg.threshold,
                n_draws=action_draws,
                generator=gen,
                chunk_size=self.action_cfg.chunk_size,
            )
            w_m = old.W.to(device=x.device, dtype=dtype)
            X_k = X_k + F_x.to(dtype) @ w_m
            HX_k = HX_k + HF_x.to(dtype) @ w_m
            B_k = torch.cat((B0.to(dtype), X_k), dim=1)
            HB_k = torch.cat((HB0.to(dtype), HX_k), dim=1)
        else:
            B_k = B0.to(dtype)
            HB_k = HB0.to(dtype)
        return B_k, HB_k, X_k, HX_k

    def _fit_correction_heads(
        self,
        work_model: torch.nn.Module,
        log_scales: torch.Tensor,
        x_pool: torch.Tensor,
        w_pool: torch.Tensor,
        B_pool: torch.Tensor,
        h_src_pool: torch.Tensor,
        M_pool: torch.Tensor,
        outside_mask: torch.Tensor,
        source_multiplier: torch.Tensor | None,
    ) -> dict[str, Any]:
        """Run ``micro_steps`` of projected amplitude MinSR independently on each head."""
        cfg = self.correction_cfg
        heads = list(getattr(work_model, "states", [work_model]))
        if len(heads) != self.n_roots:
            raise ValueError(f"Expected {self.n_roots} independent heads, got {len(heads)}")

        head_diags = []
        for i, head in enumerate(heads):
            layout = RealParameterLayout(head)
            base_ridge = None
            accepted_micro = 0
            last_rel_res = 0.0
            for _step in range(max(1, int(cfg.micro_steps))):
                sys = inwo_projected_design_and_force(
                    head,
                    x_pool,
                    B_pool,
                    h_src_pool[:, i],
                    M_pool[:, i],
                    w_pool,
                    outside_mask,
                    log_scales[i],
                    layout,
                    source_multiplier=source_multiplier,
                    chunk_size=cfg.jacobian_chunk_size,
                    rtol=cfg.rtol,
                )
                if base_ridge is None:
                    base_ridge = max(
                        1e-12,
                        float(cfg.ridge_trace_over_params) * sys.trace_gram / max(1, sys.n_params),
                    )
                sol = solve_inwo_linear_step(
                    sys.A_real,
                    sys.g_real,
                    ridge=base_ridge,
                    y_same_panel=sys.y_same_panel,
                )
                last_rel_res = sol.rel_residual
                d = sol.step
                d_norm = float(d.norm().item())
                if not torch.isfinite(d).all() or d_norm == 0.0:
                    break
                # Dual clip: parameter norm and linearized amplitude change.
                scale = 1.0
                if d_norm > cfg.max_param_step:
                    scale = min(scale, cfg.max_param_step / d_norm)
                amp_chg = float((sys.A_real @ (d * scale)).norm().item())
                if amp_chg > cfg.max_amp_change and amp_chg > 0.0:
                    scale = min(scale, cfg.max_amp_change / amp_chg)

                # Apply step with simple finite-value safeguard and backtracking.
                orig_vec = layout.pack_parameters().clone()
                applied = False
                for factor in cfg.backtrack_factors:
                    trial_vec = orig_vec + (scale * float(factor)) * d
                    if not torch.isfinite(trial_vec).all():
                        continue
                    with torch.no_grad():
                        for p0, val in zip(
                            layout.parameters, layout.unflatten(trial_vec), strict=True
                        ):
                            p0.copy_(val)
                    accepted_micro += 1
                    applied = True
                    break
                if not applied:
                    with torch.no_grad():
                        for p0, val in zip(
                            layout.parameters, layout.unflatten(orig_vec), strict=True
                        ):
                            p0.copy_(val)
                    break
            head_diags.append(
                {
                    "head": i,
                    "ridge": float(base_ridge or 0.0),
                    "accepted_micro": accepted_micro,
                    "last_rel_residual": last_rel_res,
                }
            )
        return {"heads": head_diags}

    def _distill_student(
        self,
        student_model: torch.nn.Module,
        log_scales: torch.Tensor,
        x_dist: torch.Tensor,
        w_dist: torch.Tensor,
        B0_dist: torch.Tensor,
        X_teacher_dist: torch.Tensor,
        X_old_dist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Compress teacher into single-group student ``B_0 D + Q F_student W``."""
        cfg = self.compression_cfg
        outside_mask = ~self.ref.is_core_mask(x_dist)
        X_target = align_teacher_clusters_procrustes(
            X_old_dist, X_teacher_dist, clusters=self._clusters, weights=w_dist
        )

        # Initial linear fit (D, W) for current student amplitudes.
        with torch.no_grad():
            F_cur = _eval_q_model(
                student_model, self.ref, x_dist, log_scales, self.action_cfg.chunk_size
            )
            D_s, W_s, lin_info = solve_distill_linear_coefficients(
                B0_dist, F_cur, X_target, weights=w_dist, rtol=self.correction_cfg.rtol
            )

        heads = list(getattr(student_model, "states", [student_model]))
        unit_M = torch.ones(len(x_dist), dtype=torch.float64, device=x_dist.device)
        for _step in range(max(0, int(cfg.distill_steps))):
            with torch.no_grad():
                F_cur = _eval_q_model(
                    student_model, self.ref, x_dist, log_scales, self.action_cfg.chunk_size
                )
                # Target for F_student @ W is Q_{B0} X_target; residual = F W - X_target.
                # Per-head pullback without inverting W: for head i, h_eff_i = (B0 D + F W - X_target) W[i,:]^H
                # Wait: projected on B0^perp, B0 D vanishes, so we minimize ||Q_{B0} D_w (F W - X_target)||_F^2.
                # For each head i, linear term in F_i is sum_j W_{ij}^* (F_other W + B0 D - X_target)_j.
                res_all = B0_dist @ D_s + F_cur @ W_s - X_target

            for i, head in enumerate(heads):
                w_row = W_s[i, :]  # [m]
                w_norm2 = float((w_row.conj() * w_row).real.sum().item())
                if w_norm2 <= 1e-14:
                    continue
                # Residual excluding head i's own contribution:
                # res_all = F_i w_row + res_minus_i
                # d/dF_i (0.5 ||Q (F_i w_row + res_minus_i)||^2) = Q (w_norm2 F_i + res_minus_i w_row^H)
                res_minus_i = res_all - F_cur[:, i : i + 1] @ w_row[None, :]
                h_eff = (res_minus_i @ w_row.conj()[:, None]).reshape(-1) / w_norm2
                layout = RealParameterLayout(head)
                sys = inwo_projected_design_and_force(
                    head,
                    x_dist,
                    B0_dist,
                    h_eff,
                    unit_M,
                    w_dist,
                    outside_mask,
                    log_scales[i],
                    layout,
                    chunk_size=self.correction_cfg.jacobian_chunk_size,
                    rtol=self.correction_cfg.rtol,
                )
                ridge = max(1e-12, float(cfg.distill_ridge) * sys.trace_gram / max(1, sys.n_params))
                sol = solve_inwo_linear_step(
                    sys.A_real, sys.g_real, ridge=ridge, y_same_panel=sys.y_same_panel
                )
                d = sol.step
                d_norm = float(d.norm().item())
                if torch.isfinite(d).all() and d_norm > 0.0:
                    step_scale = float(cfg.distill_lr)
                    if d_norm * step_scale > cfg.distill_max_param_step:
                        step_scale = cfg.distill_max_param_step / d_norm
                    with torch.no_grad():
                        new_vec = layout.pack_parameters() + step_scale * d
                        for p0, val in zip(
                            layout.parameters, layout.unflatten(new_vec), strict=True
                        ):
                            p0.copy_(val)

            with torch.no_grad():
                F_cur = _eval_q_model(
                    student_model, self.ref, x_dist, log_scales, self.action_cfg.chunk_size
                )
                D_s, W_s, lin_info = solve_distill_linear_coefficients(
                    B0_dist, F_cur, X_target, weights=w_dist, rtol=self.correction_cfg.rtol
                )
        return D_s, W_s, lin_info

    def run_cycle(self) -> INWOCycleReport:
        """Execute one complete atomic iNWO macro-iteration (commit or full rollback)."""
        if self.committed is None:
            raise RuntimeError("Call initialize() before run_cycle()")

        t_cycle0 = perf_counter()
        self.attempt += 1
        att = self.attempt
        rng_snap = self._snapshot_rngs()
        old = self.committed
        cycle_before = old.cycle
        timings: dict[str, float] = {}

        try:
            # 1. Draw metric pool (b_J) and nested force subsample (b_H).
            t0 = perf_counter()
            ratio = max(1, int(self.sampling_cfg.metric_ratio))
            b_h = int(self.sampling_cfg.b_source)
            b_j = b_h * ratio
            x_pool, w_pool = self._draw_panel(b_j, f"train_pool_a{att}")
            outside_mask = ~self.ref.is_core_mask(x_pool)

            source_mult: torch.Tensor | None = None
            if (
                self.sampling_cfg.mode != "exact"
                and ratio > 1
                and self.sampling_cfg.center_mode == "nested_common_projector"
            ):
                # Subsample b_H outer rows from x_pool uniformly with replacement on outer positions.
                ext_idx = outside_mask.nonzero(as_tuple=False).reshape(-1)
                if len(ext_idx) > 0:
                    sub_gen = self._next_stream_gen(f"nested_sub_a{att}")
                    picks = torch.randint(0, len(ext_idx), (b_h,), generator=sub_gen)
                    counts = torch.bincount(picks, minlength=len(ext_idx)).to(
                        device=self.device, dtype=torch.float64
                    )
                    source_mult = torch.ones(len(x_pool), dtype=torch.float64, device=self.device)
                    source_mult[ext_idx] = (float(len(ext_idx)) / float(b_h)) * counts
            timings["sample_pool_s"] = perf_counter() - t0

            # 2. Evaluate old basis B_k and source HX_k on the pool (only active rows if thinned).
            t0 = perf_counter()
            act_gen = self._next_stream_gen(f"train_action_a{att}", device=self.device)
            if source_mult is not None:
                # Only call expensive H action on rows with nonzero source_mult!
                active_idx = (source_mult > 0).nonzero(as_tuple=False).reshape(-1)
                # Still need B_k on all x_pool (cheap amplitudes only, no H!).
                T_p = self.ref.lookup_T(x_pool)
                Z_p = self.anchor.lookup(self.ref.space, x_pool)
                B0_p = torch.cat((T_p, Z_p), dim=1)
                dtype_b = torch.promote_types(B0_p.dtype, old.D_T.dtype)
                dtype_b = torch.complex128 if dtype_b.is_complex else torch.float64
                if old.has_neural_columns:
                    X_p = evaluate_inwo_state(
                        old, self.ref, self.anchor, x_pool, chunk_size=self.action_cfg.chunk_size
                    )
                    B_pool = torch.cat((B0_p.to(dtype_b), X_p.to(dtype_b)), dim=1)
                else:
                    D0 = torch.cat((old.D_T, old.D_Z), dim=0).to(device=self.device, dtype=dtype_b)
                    X_p = B0_p.to(dtype_b) @ D0
                    B_pool = B0_p.to(dtype_b)
                _, HX_act = evaluate_inwo_action(
                    old,
                    self.H,
                    self.ref,
                    self.anchor,
                    self._anchor_cache,
                    x_pool[active_idx],
                    method=self.action_cfg.method,
                    threshold=self.action_cfg.threshold,
                    draws=self.action_cfg.train_weak_draws,
                    generator=act_gen,
                    chunk_size=self.action_cfg.chunk_size,
                )
                HX_pool = torch.zeros(
                    (len(x_pool), self.n_roots), dtype=HX_act.dtype, device=self.device
                )
                HX_pool[active_idx] = HX_act
            else:
                B_pool, _, X_p, HX_pool = self._build_B_and_HB(
                    old, x_pool, action_draws=self.action_cfg.train_weak_draws, gen=act_gen
                )

            old_e = (
                old.energies_Eh.to(self.device)
                if old.energies_Eh is not None
                else torch.zeros(self.n_roots, dtype=torch.float64, device=self.device)
            )
            h_src_pool = HX_pool - X_p * old_e[None, :]
            diag_bar = pattern_mean_diagonal(self.H, x_pool).to(self.device)
            if self.correction_cfg.cluster_mean_precond and len(self._clusters) > 0:
                eps_pre = old_e.clone()
                for cl in self._clusters:
                    idx_cl = list(cl)
                    eps_pre[idx_cl] = old_e[idx_cl].mean()
            else:
                eps_pre = old_e
            M_pool = (diag_bar[:, None] - eps_pre[None, :]).clamp_min(
                float(self.correction_cfg.floor_Eh)
            )
            timings["source_action_s"] = perf_counter() - t0

            # 3. Create working correction model (at most 2 live groups: frozen old + working).
            t0 = perf_counter()
            if old.model is not None:
                work_model = _clone_model(old.model)
                work_scales = old.log_scales.clone()
            else:
                work_model = _clone_model(self._initial_template)
                work_scales = old.log_scales.clone()

            corr_diag = self._fit_correction_heads(
                work_model,
                work_scales,
                x_pool,
                w_pool,
                B_pool,
                h_src_pool,
                M_pool,
                outside_mask,
                source_mult,
            )
            timings["fit_correction_s"] = perf_counter() - t0

            # 4. Freeze projection C_F on projection panel.
            t0 = perf_counter()
            x_proj, w_proj = self._draw_panel(self.sampling_cfg.eval_outer, f"proj_a{att}")
            with torch.no_grad():
                T_pr = self.ref.lookup_T(x_proj)
                Z_pr = self.anchor.lookup(self.ref.space, x_proj)
                B0_pr = torch.cat((T_pr, Z_pr), dim=1)
                if old.has_neural_columns:
                    X_pr = evaluate_inwo_state(
                        old, self.ref, self.anchor, x_proj, chunk_size=self.action_cfg.chunk_size
                    )
                    B_pr = torch.cat((B0_pr.to(X_pr.dtype), X_pr), dim=1)
                else:
                    B_pr = B0_pr
                G_pr = _eval_q_model(
                    work_model, self.ref, x_proj, work_scales, self.action_cfg.chunk_size
                )
                proj_res = fit_frozen_projection(
                    B_pr, G_pr, weights=w_proj, rtol=self.correction_cfg.rtol
                )
            C_F = proj_res.C_F
            timings["projection_s"] = perf_counter() - t0

            # 5. Construct secondary block Theta on independent M panel.
            t0 = perf_counter()
            x_M, w_M = self._draw_panel(self.sampling_cfg.eval_outer, f"M_a{att}")
            gen_M = self._next_stream_gen(f"M_action_a{att}", device=self.device)
            with torch.no_grad():
                B_M, HB_M, X_M, HX_M = self._build_B_and_HB(
                    old, x_M, action_draws=self.action_cfg.eval_weak_draws, gen=gen_M
                )
                G_M = _eval_q_model(
                    work_model, self.ref, x_M, work_scales, self.action_cfg.chunk_size
                )
                Xi_M = G_M.to(B_M.dtype) - B_M @ C_F.to(B_M.dtype)
                sec_res = build_secondary_columns(
                    B_M, HB_M, X_M, HX_M, Xi_M, weights=w_M, rtol=self.correction_cfg.rtol
                )
            timings["secondary_M_s"] = perf_counter() - t0

            # 6. Solve 3m-dim variational Ritz on independent A panel (+ A' check).
            t0 = perf_counter()

            def _eval_V_and_HV(
                x_ev: torch.Tensor, gen_ev: torch.Generator
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                B_ev, HB_ev, X_ev, HX_ev = self._build_B_and_HB(
                    old, x_ev, action_draws=self.action_cfg.eval_weak_draws, gen=gen_ev
                )
                log_sc = work_scales.to(x_ev.device)
                q_work = QProjectedFamily(work_model, self.ref)
                G_ev = q_work.amplitude(x_ev, log_scale=log_sc[None, :])
                HG_ev = apply_operator(
                    self.H,
                    q_work,
                    x_ev,
                    log_scale=log_sc[None, :],
                    method=self.action_cfg.method,
                    threshold=self.action_cfg.threshold,
                    n_draws=self.action_cfg.eval_weak_draws,
                    generator=gen_ev,
                    chunk_size=self.action_cfg.chunk_size,
                )
                dt = B_ev.dtype
                cf = C_F.to(dt)
                Xi_ev = G_ev.to(dt) - B_ev @ cf
                HXi_ev = HG_ev.to(dt) - HB_ev @ cf
                cb = sec_res.coeff_B.to(dt)
                cx = sec_res.coeff_X.to(dt)
                Theta_ev = B_ev @ cb - X_ev @ cx
                HTheta_ev = HB_ev @ cb - HX_ev @ cx
                V_ev = torch.cat((X_ev, Xi_ev, Theta_ev), dim=1)
                HV_ev = torch.cat((HX_ev, HXi_ev, HTheta_ev), dim=1)
                return V_ev, HV_ev, X_ev, HX_ev

            x_A, w_A = self._draw_panel(self.sampling_cfg.eval_outer, f"A_a{att}")
            gen_A = self._next_stream_gen(f"A_action_a{att}", device=self.device)
            with torch.no_grad():
                V_A, HV_A, _, _ = _eval_V_and_HV(x_A, gen_A)
                ritz_A = solve_inwo_variational_ritz(
                    V_A,
                    HV_A,
                    n_roots=self.n_roots,
                    n_protected=self.n_roots,
                    weights=w_A,
                    rtol=self.correction_cfg.rtol,
                )
            timings["ritz_A_s"] = perf_counter() - t0

            if ritz_A.status != "ok":
                self._restore_rngs(rng_snap)
                timings["total_s"] = perf_counter() - t_cycle0
                return INWOCycleReport(
                    attempt=att,
                    cycle_before=cycle_before,
                    cycle_after=cycle_before,
                    commit_version=self.commit_version,
                    status="unresolved",
                    reason=f"ritz_A:{ritz_A.reason}",
                    folded_lossless=False,
                    old_energies_Eh=old_e.cpu().tolist(),
                    teacher_energies_Eh=[float("nan")] * self.n_roots,
                    student_energies_Eh=[float("nan")] * self.n_roots,
                    L_trace_gain_mEh=0.0,
                    N_trace_gain_mEh=0.0,
                    L_exc_gain_mEh=0.0,
                    N_exc_gain_mEh=0.0,
                    ground_drift_mEh=0.0,
                    timings_s=timings,
                    diagnostics={"correction": corr_diag},
                )

            C_teacher = ritz_A.coefficients

            # 7 & 8. Cycle-1 lossless fold vs Cycle >= 2 (V0 screen -> V1 paired validation).
            # Strictly NEVER compare train_ritz (panel A) against held-out validation panels!
            t0_comp = perf_counter()
            p = self.ref.p
            fold_rel_err: float | None = None
            folded_lossless = False
            n_val_groups = (
                1
                if self.sampling_cfg.mode == "exact"
                else max(2, int(self.sampling_cfg.eval_groups))
            )

            def _group_sk(
                X_g: torch.Tensor, HX_g: torch.Tensor, w_g: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                dt_g = torch.promote_types(X_g.dtype, HX_g.dtype)
                dt_g = torch.complex128 if dt_g.is_complex else torch.float64
                sw_g = w_g.to(device=X_g.device, dtype=torch.float64).sqrt().to(dt_g)
                xw = X_g.to(dt_g) * sw_g[:, None]
                hxw = HX_g.to(dt_g) * sw_g[:, None]
                return xw.mH @ xw, xw.mH @ hxw

            if not old.has_neural_columns:
                # Lossless Cycle-1 algebraic fold: X^+ = B_0 D^+ + G W^+ identically!
                D_old_full = torch.cat((old.D_T, old.D_Z), dim=0)
                D_plus, W_plus = fold_first_cycle_coefficients(
                    D_old_full,
                    C_F,
                    C_teacher,
                    coeff_B=sec_res.coeff_B,
                    coeff_X=sec_res.coeff_X,
                )
                candidate = INWODeployState(
                    D_T=D_plus[:p, :].clone(),
                    D_Z=D_plus[p:, :].clone(),
                    W=W_plus.clone(),
                    log_scales=work_scales.clone(),
                    model=work_model,
                    energies_Eh=ritz_A.energies.clone(),
                    cycle=cycle_before + 1,
                    commit_version=self.commit_version + 1,
                    metadata={"folded_lossless": True, "attempt": att},
                )
                with torch.no_grad():
                    X_teach_chk = V_A @ C_teacher
                    X_fold_chk = evaluate_inwo_state(
                        candidate, self.ref, self.anchor, x_A, chunk_size=self.action_cfg.chunk_size
                    )
                    fold_rel_err = float(
                        (
                            (X_teach_chk - X_fold_chk).norm() / X_teach_chk.norm().clamp_min(1e-30)
                        ).item()
                    )
                if fold_rel_err > float(self.compression_cfg.first_round_fold_rel_tol):
                    raise RuntimeError(
                        f"Cycle-1 lossless fold error {fold_rel_err:.3e} exceeds tolerance "
                        f"{self.compression_cfg.first_round_fold_rel_tol:.1e}"
                    )
                folded_lossless = True
                timings["compress_s"] = perf_counter() - t0_comp

                # Same-panel paired V1 validation (teacher == folded student identically).
                t0_val = perf_counter()
                old_v1: list[tuple[torch.Tensor, torch.Tensor]] = []
                stu_v1: list[tuple[torch.Tensor, torch.Tensor]] = []
                with torch.no_grad():
                    for g in range(n_val_groups):
                        x_vg, w_vg = self._draw_panel(
                            self.sampling_cfg.eval_outer, f"V1_g{g}_a{att}"
                        )
                        gen_o = self._next_stream_gen(f"V1_act_g{g}_a{att}", device=self.device)
                        gen_s = self._next_stream_gen(f"V1_act_g{g}_a{att}", device=self.device)
                        Xo_g, HXo_g = evaluate_inwo_action(
                            old,
                            self.H,
                            self.ref,
                            self.anchor,
                            self._anchor_cache,
                            x_vg,
                            method=self.action_cfg.method,
                            threshold=self.action_cfg.threshold,
                            draws=self.action_cfg.eval_weak_draws,
                            generator=gen_o,
                            chunk_size=self.action_cfg.chunk_size,
                        )
                        Xs_g, HXs_g = evaluate_inwo_action(
                            candidate,
                            self.H,
                            self.ref,
                            self.anchor,
                            self._anchor_cache,
                            x_vg,
                            method=self.action_cfg.method,
                            threshold=self.action_cfg.threshold,
                            draws=self.action_cfg.eval_weak_draws,
                            generator=gen_s,
                            chunk_size=self.action_cfg.chunk_size,
                        )
                        old_v1.append(_group_sk(Xo_g, HXo_g, w_vg))
                        stu_v1.append(_group_sk(Xs_g, HXs_g, w_vg))
                pv = evaluate_paired_validation_groups(
                    old_v1,
                    stu_v1,
                    stu_v1,
                    keep_fraction=float(self.compression_cfg.min_keep),
                )
                timings["validate_s"] = perf_counter() - t0_val
            else:
                # Cycle >= 2: Evaluate old and teacher on shared V1 panels BEFORE overwriting
                # work_model in-place (keeps <= 2 live network groups at all times!).
                t0_val = perf_counter()
                v1_panels: list[tuple[torch.Tensor, torch.Tensor]] = []
                old_v1 = []
                teach_v1: list[tuple[torch.Tensor, torch.Tensor]] = []
                with torch.no_grad():
                    for g in range(n_val_groups):
                        x_vg, w_vg = self._draw_panel(
                            self.sampling_cfg.eval_outer, f"V1_g{g}_a{att}"
                        )
                        v1_panels.append((x_vg, w_vg))
                        gen_t = self._next_stream_gen(f"V1_act_g{g}_a{att}", device=self.device)
                        V_vg, HV_vg, Xo_vg, HXo_vg = _eval_V_and_HV(x_vg, gen_t)
                        Xt_vg = V_vg @ C_teacher.to(V_vg.dtype)
                        HXt_vg = HV_vg @ C_teacher.to(HV_vg.dtype)
                        old_v1.append(_group_sk(Xo_vg, HXo_vg, w_vg))
                        teach_v1.append(_group_sk(Xt_vg, HXt_vg, w_vg))

                pv_pre = evaluate_paired_validation_groups(
                    old_v1, teach_v1, teach_v1, keep_fraction=float(self.compression_cfg.min_keep)
                )
                teacher_has_gain = pv_pre.status == "ok" and (
                    pv_pre.L_trace_mEh > float(self.compression_cfg.accept_tolerance_mEh)
                    if self.sampling_cfg.mode == "exact"
                    else pv_pre.L_trace_lcb95_mEh > 0.0
                )
                if not teacher_has_gain:
                    timings["compress_s"] = 0.0
                    timings["validate_s"] = perf_counter() - t0_val
                    timings["total_s"] = perf_counter() - t_cycle0
                    self._restore_rngs(rng_snap)
                    return INWOCycleReport(
                        attempt=att,
                        cycle_before=cycle_before,
                        cycle_after=cycle_before,
                        commit_version=self.commit_version,
                        status="unresolved" if pv_pre.status != "ok" else "rejected",
                        reason=(
                            f"v0_unresolved:{pv_pre.reason}"
                            if pv_pre.status != "ok"
                            else f"v0_teacher_no_gain:L={pv_pre.L_trace_mEh:.3f}mEh,lcb95={pv_pre.L_trace_lcb95_mEh:.3f}mEh"
                        ),
                        folded_lossless=False,
                        old_energies_Eh=pv_pre.old_rayleigh_Eh,
                        teacher_energies_Eh=pv_pre.teacher_rayleigh_Eh,
                        student_energies_Eh=pv_pre.old_rayleigh_Eh,
                        L_trace_gain_mEh=pv_pre.L_trace_mEh,
                        N_trace_gain_mEh=0.0,
                        L_exc_gain_mEh=pv_pre.L_exc_mEh,
                        N_exc_gain_mEh=0.0,
                        ground_drift_mEh=0.0,
                        timings_s=timings,
                        diagnostics={
                            "correction": corr_diag,
                            "train_ritz_Eh": ritz_A.energies.cpu().tolist(),
                            "skipped_distillation": True,
                        },
                    )
                t_val_part1 = perf_counter() - t0_val

                t0_d = perf_counter()
                x_d, w_d = self._draw_panel(self.sampling_cfg.distill_outer, f"distill_a{att}")
                with torch.no_grad():
                    T_d = self.ref.lookup_T(x_d)
                    Z_d = self.anchor.lookup(self.ref.space, x_d)
                    B0_d = torch.cat((T_d, Z_d), dim=1)
                    X_old_d = evaluate_inwo_state(
                        old, self.ref, self.anchor, x_d, chunk_size=self.action_cfg.chunk_size
                    )
                    B_d = torch.cat((B0_d.to(X_old_d.dtype), X_old_d), dim=1)
                    G_d = _eval_q_model(
                        work_model, self.ref, x_d, work_scales, self.action_cfg.chunk_size
                    )
                    Xi_d = G_d.to(B_d.dtype) - B_d @ C_F.to(B_d.dtype)
                    Theta_d = B_d @ sec_res.coeff_B.to(B_d.dtype) - X_old_d @ sec_res.coeff_X.to(
                        B_d.dtype
                    )
                    V_d = torch.cat((X_old_d, Xi_d, Theta_d), dim=1)
                    X_teach_d = V_d @ C_teacher.to(V_d.dtype)

                D_s, W_s, dist_info = self._distill_student(
                    work_model, work_scales, x_d, w_d, B0_d, X_teach_d, X_old_d
                )
                candidate = INWODeployState(
                    D_T=D_s[:p, :].clone(),
                    D_Z=D_s[p:, :].clone(),
                    W=W_s.clone(),
                    log_scales=work_scales.clone(),
                    model=work_model,
                    energies_Eh=None,
                    cycle=cycle_before + 1,
                    commit_version=self.commit_version + 1,
                    metadata={"folded_lossless": False, "attempt": att, "distill": dist_info},
                )
                timings["compress_s"] = perf_counter() - t0_d

                t0_v2 = perf_counter()
                stu_v1 = []
                with torch.no_grad():
                    for g, (x_vg, w_vg) in enumerate(v1_panels):
                        gen_s = self._next_stream_gen(f"V1_act_g{g}_a{att}", device=self.device)
                        Xs_g, HXs_g = evaluate_inwo_action(
                            candidate,
                            self.H,
                            self.ref,
                            self.anchor,
                            self._anchor_cache,
                            x_vg,
                            method=self.action_cfg.method,
                            threshold=self.action_cfg.threshold,
                            draws=self.action_cfg.eval_weak_draws,
                            generator=gen_s,
                            chunk_size=self.action_cfg.chunk_size,
                        )
                        stu_v1.append(_group_sk(Xs_g, HXs_g, w_vg))
                pv = evaluate_paired_validation_groups(
                    old_v1,
                    teach_v1,
                    stu_v1,
                    keep_fraction=float(self.compression_cfg.min_keep),
                )
                timings["validate_s"] = t_val_part1 + (perf_counter() - t0_v2)

            L_gain = pv.L_trace_mEh
            N_gain = pv.N_trace_mEh
            L_exc = pv.L_exc_mEh
            N_exc = pv.N_exc_mEh
            gs_drift = pv.gs_drift_mEh

            if pv.status != "ok":
                accept = False
                reason_str = f"v1_unresolved:{pv.reason}"
            elif self.sampling_cfg.mode == "exact":
                keep_ok = True
                if not folded_lossless and L_gain > 1e-6:
                    keep_ok = pv.D_trace_070_mEh >= 0.0
                accept = (
                    (N_gain > float(self.compression_cfg.accept_tolerance_mEh))
                    and (gs_drift <= float(self.compression_cfg.ground_tolerance_mEh))
                    and keep_ok
                )
                reason_parts = []
                if N_gain <= float(self.compression_cfg.accept_tolerance_mEh):
                    reason_parts.append(f"N_gain={N_gain:.3f}mEh<=tol")
                if gs_drift > float(self.compression_cfg.ground_tolerance_mEh):
                    reason_parts.append(f"gs_drift={gs_drift:.3f}mEh")
                if not keep_ok:
                    reason_parts.append(
                        f"D_trace={pv.D_trace_070_mEh:.3f}mEh<0(keep={self.compression_cfg.min_keep})"
                    )
                reason_str = "ok" if accept else ";".join(reason_parts)
            else:
                keep_ok = True if folded_lossless else (pv.D_trace_070_lcb95_mEh >= 0.0)
                n_ok = pv.N_trace_lcb95_mEh > float(self.compression_cfg.accept_tolerance_mEh)
                gs_ok = pv.gs_drift_ucb95_mEh <= float(self.compression_cfg.ground_tolerance_mEh)
                accept = n_ok and gs_ok and keep_ok
                reason_parts = []
                if not n_ok:
                    reason_parts.append(f"N_lcb95={pv.N_trace_lcb95_mEh:.3f}mEh<=tol")
                if not gs_ok:
                    reason_parts.append(f"gs_ucb95={pv.gs_drift_ucb95_mEh:.3f}mEh")
                if not keep_ok:
                    reason_parts.append(f"D_lcb95={pv.D_trace_070_lcb95_mEh:.3f}mEh<0")
                reason_str = "ok" if accept else ";".join(reason_parts)

            timings["total_s"] = perf_counter() - t_cycle0

            if accept:
                candidate.energies_Eh = torch.tensor(
                    pv.student_rayleigh_Eh, dtype=torch.float64, device=self.device
                )
                self.committed = candidate
                self.commit_version += 1
                return INWOCycleReport(
                    attempt=att,
                    cycle_before=cycle_before,
                    cycle_after=candidate.cycle,
                    commit_version=self.commit_version,
                    status="committed",
                    reason="ok",
                    folded_lossless=folded_lossless,
                    old_energies_Eh=pv.old_rayleigh_Eh,
                    teacher_energies_Eh=pv.teacher_rayleigh_Eh,
                    student_energies_Eh=pv.student_rayleigh_Eh,
                    L_trace_gain_mEh=L_gain,
                    N_trace_gain_mEh=N_gain,
                    L_exc_gain_mEh=L_exc,
                    N_exc_gain_mEh=N_exc,
                    ground_drift_mEh=gs_drift,
                    fold_rel_error=fold_rel_err,
                    timings_s=timings,
                    diagnostics={
                        "correction": corr_diag,
                        "train_ritz_Eh": ritz_A.energies.cpu().tolist(),
                        "ritz_rank": ritz_A.effective_rank,
                        "ritz_cond": ritz_A.condition_number,
                        "anti_hermitian_defect": ritz_A.anti_hermitian_defect,
                        "paired_v1": {
                            "L_se_mEh": pv.L_trace_se_mEh,
                            "N_se_mEh": pv.N_trace_se_mEh,
                            "D_070_lcb95_mEh": pv.D_trace_070_lcb95_mEh,
                            "D_060_lcb95_mEh": pv.D_trace_060_lcb95_mEh,
                            "gs_ucb95_mEh": pv.gs_drift_ucb95_mEh,
                        },
                    },
                )

            # Rejected: restore RNG and committed state; attempt counter remains incremented!
            self._restore_rngs(rng_snap)
            return INWOCycleReport(
                attempt=att,
                cycle_before=cycle_before,
                cycle_after=cycle_before,
                commit_version=self.commit_version,
                status="unresolved" if pv.status != "ok" else "rejected",
                reason=reason_str or "validation_failed",
                folded_lossless=folded_lossless,
                old_energies_Eh=pv.old_rayleigh_Eh,
                teacher_energies_Eh=pv.teacher_rayleigh_Eh,
                student_energies_Eh=pv.student_rayleigh_Eh,
                L_trace_gain_mEh=L_gain,
                N_trace_gain_mEh=N_gain,
                L_exc_gain_mEh=L_exc,
                N_exc_gain_mEh=N_exc,
                ground_drift_mEh=gs_drift,
                fold_rel_error=fold_rel_err,
                timings_s=timings,
                diagnostics={
                    "correction": corr_diag,
                    "train_ritz_Eh": ritz_A.energies.cpu().tolist(),
                    "paired_v1": {
                        "L_se_mEh": pv.L_trace_se_mEh,
                        "N_se_mEh": pv.N_trace_se_mEh,
                        "D_070_lcb95_mEh": pv.D_trace_070_lcb95_mEh,
                        "D_060_lcb95_mEh": pv.D_trace_060_lcb95_mEh,
                        "gs_ucb95_mEh": pv.gs_drift_ucb95_mEh,
                    },
                },
            )
        except Exception as exc:
            self._restore_rngs(rng_snap)
            timings["total_s"] = perf_counter() - t_cycle0
            return INWOCycleReport(
                attempt=att,
                cycle_before=cycle_before,
                cycle_after=cycle_before,
                commit_version=self.commit_version,
                status="numerical_failure",
                reason=f"{type(exc).__name__}:{exc}",
                folded_lossless=False,
                old_energies_Eh=(
                    old.energies_Eh.cpu().tolist()
                    if old.energies_Eh is not None
                    else [float("nan")] * self.n_roots
                ),
                teacher_energies_Eh=[float("nan")] * self.n_roots,
                student_energies_Eh=[float("nan")] * self.n_roots,
                L_trace_gain_mEh=0.0,
                N_trace_gain_mEh=0.0,
                L_exc_gain_mEh=0.0,
                N_exc_gain_mEh=0.0,
                ground_drift_mEh=0.0,
                timings_s=timings,
            )

    def run(
        self, *, max_cycles: int = 10, max_wall_s: float | None = None
    ) -> list[INWOCycleReport]:
        """Run up to ``max_cycles`` attempts (bounded by optional ``max_wall_s``)."""
        if self.committed is None:
            self.initialize(start="anchor")
        t0 = perf_counter()
        reports: list[INWOCycleReport] = []
        for _ in range(int(max_cycles)):
            if max_wall_s is not None and (perf_counter() - t0) >= float(max_wall_s):
                break
            reports.append(self.run_cycle())
        return reports

    def save_checkpoint(self, path: str | Path, *, deploy_only: bool = False) -> None:
        """Save either a self-contained deployable single-group state or a full resumable state."""
        if self.committed is None:
            raise RuntimeError("No committed state to save")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        st = self.committed
        deploy_payload: dict[str, Any] = {
            "schema": "nqs.inwo.deploy.v1" if deploy_only else "nqs.inwo.checkpoint.v1",
            "deploy_only": bool(deploy_only),
            "n_roots": self.n_roots,
            "cycle": int(st.cycle),
            "commit_version": int(self.commit_version),
            "D_T": st.D_T.detach().cpu().clone(),
            "D_Z": st.D_Z.detach().cpu().clone(),
            "W": None if st.W is None else st.W.detach().cpu().clone(),
            "log_scales": st.log_scales.detach().cpu().clone(),
            "energies_Eh": None
            if st.energies_Eh is None
            else st.energies_Eh.detach().cpu().clone(),
            "model_state_dict": (
                None
                if st.model is None
                else {
                    k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                    for k, v in st.model.state_dict().items()
                }
            ),
            "metadata": dict(st.metadata),
        }
        if not deploy_only:
            deploy_payload.update(
                {
                    "attempt": int(self.attempt),
                    "seed": int(self.seed),
                    "rng_state": self._rng.get_state().cpu().clone(),
                    "action_rng_state": self._action_rng.get_state().cpu().clone(),
                }
            )
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save(deploy_payload, tmp)
        tmp.replace(p)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Load a deployable or full resumable iNWO checkpoint."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        schema = ckpt.get("schema")
        if schema not in ("nqs.inwo.deploy.v1", "nqs.inwo.checkpoint.v1"):
            raise ValueError(f"Unsupported iNWO checkpoint schema: {schema!r}")
        if int(ckpt["n_roots"]) != self.n_roots:
            raise ValueError(f"n_roots mismatch: {ckpt['n_roots']} != {self.n_roots}")

        model: torch.nn.Module | None = None
        if ckpt.get("model_state_dict") is not None:
            model = _clone_model(self._initial_template)
            model.load_state_dict(
                {
                    k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                    for k, v in ckpt["model_state_dict"].items()
                }
            )
        self.committed = INWODeployState(
            D_T=ckpt["D_T"].to(self.device),
            D_Z=ckpt["D_Z"].to(self.device),
            W=None if ckpt.get("W") is None else ckpt["W"].to(self.device),
            log_scales=ckpt["log_scales"].to(self.device),
            model=model,
            energies_Eh=None
            if ckpt.get("energies_Eh") is None
            else ckpt["energies_Eh"].to(self.device),
            cycle=int(ckpt.get("cycle", 0)),
            commit_version=int(ckpt.get("commit_version", 0)),
            metadata=dict(ckpt.get("metadata", {})),
        )
        self.commit_version = int(ckpt.get("commit_version", 0))
        if not ckpt.get("deploy_only", False):
            self.attempt = int(ckpt.get("attempt", 0))
            if ckpt.get("rng_state") is not None:
                self._rng.set_state(ckpt["rng_state"].to(dtype=torch.uint8, device="cpu"))
            if ckpt.get("action_rng_state") is not None:
                self._action_rng.set_state(
                    ckpt["action_rng_state"].to(dtype=torch.uint8, device="cpu")
                )
        return ckpt
