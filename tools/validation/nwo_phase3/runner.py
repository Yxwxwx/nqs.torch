"""Phase 3 closed-loop SDS-NWO and Full-P NWO trainer with full segmented resume.

Key Phase 3 contracts:
  - Exterior columns are separated in readout: V = [T, Z^0, F].
  - Training target uses Y_tr = Z^0 @ a + F (a = I_m or per-root anchor Galerkin).
  - Physical readout coefficients (Az, W) never enter autograd.
  - Production SDS constructs Theta strictly from its own independent M-panel
    (never from Full-P).
  - Guarded downshift ladder checks support denominators, precond denominators,
    anchor curvature, negative-curvature probe, and split-half projected [Z^0, F]
    curvature before committing a refresh.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOBlock,
    NWOReference,
    QProjectedFamily,
    anchor_exact_gram_and_b_overlap,
    build_sds_basis_map,
    check_projected_curvature,
    collect_split_panel_moments,
    pattern_mean_diagonal,
    select_nwo_a1_a2,
    solve_anchor_galerkin,
    track_roots_by_u,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_preconditioned_design_and_target,
    nwo_block_jacobi_metric_and_pullback,
    unpreconditioned_tangent_change,
)
from nqs_torch.local_energy import AnchorActionCache, apply_operator
from nqs_torch.sampler import ExcitationRankMeasure, MeasureBatch
from tools.validation.nwo_phase0.common import (
    atomic_torch_save,
    atomic_write_json,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import CaseSpec


@dataclass(frozen=True)
class Phase3StepRecord:
    attempt: int
    accepted: bool
    reason: str
    loss_proxy: float
    realized_displacement: float
    applied_scale: float
    max_rel_tangent: float
    min_precond_denom: float
    max_ridge: float
    max_primal_defect: float
    downshift_Eh: float
    refresh_version: int
    checked: bool
    check_delta_L: float | None
    seconds: float
    n_outer_rows: int
    n_unique_ext_rows: int


def _frozen_anchor_rank_shares(
    spec: CaseSpec,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    *,
    rank_start: int = 0,
    uniform_rank_floor: float = 0.2,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Compute frozen full-support rank_shares from Z^0 mass + uniform floor across all ranks."""
    n_sites = len(spec.rhf_row)
    na = sum(1 for v in spec.rhf_row if (v & 1) != 0)
    nb = sum(1 for v in spec.rhf_row if (v & 2) != 0)
    max_rank = min(na, n_sites - na) + min(nb, n_sites - nb)
    all_ranks = tuple(range(int(rank_start), max_rank + 1))
    if not all_ranks:
        return (0,), (1.0,)
    z0_mass = np.zeros(len(all_ranks), dtype=np.float64)
    if anchor.n_support_rows > 0:
        rows = ref.space.index.unrank(anchor.keys.detach().cpu())
        rhf_t = torch.tensor(list(spec.rhf_row), dtype=torch.int64)
        da = ((rows & 1) != (rhf_t[None, :] & 1)).sum(dim=1) // 2
        db = (((rows >> 1) & 1) != ((rhf_t[None, :] >> 1) & 1)).sum(dim=1) // 2
        d_arr = (da + db).numpy()
        w2 = (anchor.values.detach().cpu().abs() ** 2).sum(dim=1).to(torch.float64).numpy()
        tot = float(w2.sum())
        if tot > 0.0:
            for idx, r in enumerate(all_ranks):
                z0_mass[idx] = float(w2[d_arr == r].sum()) / tot
    u_floor = float(uniform_rank_floor)
    shares = u_floor / float(len(all_ranks)) + (1.0 - u_floor) * z0_mass
    shares = shares / float(shares.sum())
    return all_ranks, tuple(float(v) for v in shares.tolist())


def build_phase3_rank_measure(
    spec: CaseSpec,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    *,
    n_outer: int,
    include_core: bool,
    rank_start: int = 0,
    uniform_floor: float = 0.2,
    zero_core_in_random_ranks: bool = True,
) -> ExcitationRankMeasure:
    all_ranks, rank_shares = _frozen_anchor_rank_shares(
        spec, ref, anchor, rank_start=rank_start, uniform_rank_floor=0.2
    )
    anc_tables = anchor.build_rank_anchor_tables(ref.space, spec.rhf_row, ranks=all_ranks)
    return ExcitationRankMeasure(
        rhf_row=spec.rhf_row,
        n_outer=int(n_outer),
        core_rows=ref.core_rows.cpu(),
        include_core=bool(include_core),
        rank_start=int(rank_start),
        rank_shares=rank_shares,
        zero_core_in_random_ranks=bool(zero_core_in_random_ranks),
        uniform_floor=float(uniform_floor),
        anchor_tables=anc_tables,
    )


def compute_phase3_pilot_scales(
    spec: CaseSpec,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    family: torch.nn.Module,
    *,
    seed: int,
    pilot_rel_norm: float = 0.1,
    n_outer_pilot: int = 512,
    chunk_size: int = 1024,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, list[float], dict[str, Any]]:
    """Compute frozen log_scales on two independent pilot panels so ||F_i|| ~= pilot_rel_norm * ||Z0_i||."""
    dev = torch.device(device)
    ref_d = ref.to(dev)
    anc_d = anchor.to(dev)
    q_fam = QProjectedFamily(family, ref_d)
    pol = build_phase3_rank_measure(spec, ref_d, anc_d, n_outer=n_outer_pilot, include_core=False)
    m = spec.n_roots
    z0_norms = torch.linalg.vector_norm(anc_d.values, dim=0).to(torch.float64).clamp(min=1e-12)

    panel_ell: list[torch.Tensor] = []
    panel_f_norms: list[list[float]] = []
    with torch.no_grad():
        for p_idx in range(2):
            bat = pol.draw(
                ref_d.space,
                stream_seed(
                    {"stream": "p3_pilot_scale", "case": spec.case_id, "seed": seed, "p": p_idx}
                ),
                device=dev,
            )
            x = bat.configurations
            w = (-bat.log_measure.to(torch.float64)).exp()
            logs = family(x).real.to(torch.float64)
            finite_logs = torch.where(torch.isfinite(logs), logs, torch.full_like(logs, -1e9))
            ell_init = finite_logs.amax(dim=0)
            f_raw = q_fam.amplitude(x, log_scale=ell_init.reshape(1, m))
            f_n2 = (w[:, None] * (f_raw.conj() * f_raw).real).sum(dim=0).clamp(min=1e-30)
            f_n = f_n2.sqrt()
            target_n = float(pilot_rel_norm) * z0_norms
            # exp(-(ell_init + delta)) * f_n = target_n => delta = log(f_n / target_n)
            ell = ell_init + torch.log(f_n / target_n)
            panel_ell.append(ell)
            panel_f_norms.append([float(v) for v in f_n.detach().cpu().tolist()])

    ell_final = 0.5 * (panel_ell[0] + panel_ell[1])
    z0_n_list = [float(v) for v in z0_norms.detach().cpu().tolist()]
    return (
        ell_final.detach(),
        z0_n_list,
        {
            "pilot_rel_norm": float(pilot_rel_norm),
            "ell_panel0": [float(v) for v in panel_ell[0].detach().cpu().tolist()],
            "ell_panel1": [float(v) for v in panel_ell[1].detach().cpu().tolist()],
            "ell_final": [float(v) for v in ell_final.detach().cpu().tolist()],
            "z0_exact_norms": z0_n_list,
        },
    )


class Phase3NWOTrainer:
    """Closed-loop Phase 3 NWO trainer supporting ``arm='sds'`` and ``arm='full'``."""

    def __init__(
        self,
        spec: CaseSpec,
        H,
        reference: NWOReference,
        anchor: NWOAnalyticAnchor,
        block0: NWOBlock,
        family: torch.nn.Module,
        log_scales: torch.Tensor,
        *,
        arm: str,
        seed: int,
        anchor_kzz: dict[str, Any],
        target: str = "galerkin",
        response_shift: str = "guarded_ladder",
        ladder_Eh: Sequence[float] = (0.0, 0.05, 0.15, 0.3, 0.6, 1.0),
        train_outer: int = 768,
        action_method: str = "semistochastic",
        threshold: float = 0.02,
        train_weak_draws: int = 128,
        forward_chunk: int = 1024,
        lr: float = 0.2,
        relative_ridge: float = 0.002,
        damping_denom: int = 256,
        min_ridge: float = 1e-12,
        max_param_step: float = 1.2,
        max_rel_tangent_step: float = 0.33,
        check_period: int = 5,
        check_scales: Sequence[float] = (1.0, 0.5, 0.25),
        check_groups: int = 4,
        check_outer: int = 256,
        refresh_period: int = 100,
        refresh_groups: int = 4,
        refresh_outer: int = 1024,
        rank_tol: float = 1e-10,
        guard_tol: float = 1e-7,
        cluster_tol: float = 1e-3,
        secondary_min_gap: float = 1e-6,
        anchor_cache_max_entries: int = 131072,
        device: str | torch.device = "cpu",
    ) -> None:
        if arm not in ("sds", "full"):
            raise ValueError(f"Phase3NWOTrainer arm must be 'sds' or 'full', got {arm!r}")
        if target not in ("galerkin", "unit"):
            raise ValueError(f"target must be 'galerkin' or 'unit', got {target!r}")
        if action_method == "semistochastic" and (
            float(threshold) <= 0.0 or int(train_weak_draws) <= 0
        ):
            raise ValueError("semistochastic NWO requires threshold > 0 and train_weak_draws > 0")

        self.spec = spec
        self.H = H
        self.device = torch.device(device)
        self.reference = reference.to(self.device)
        self.anchor = anchor.to(self.device)
        self.block = block0.to(self.device)
        self.family = family.to(self.device)
        self.q_family = QProjectedFamily(self.family, self.reference)
        self.log_scales = log_scales.to(device=self.device, dtype=torch.float64).detach().clone()

        self.arm = arm
        self.seed = int(seed)
        self.target = target
        self.response_shift = response_shift
        self.ladder_Eh = tuple(sorted(float(v) for v in ladder_Eh))
        self.downshift = float(self.block.downshift)

        self.train_outer = int(train_outer)
        self.action_method = str(action_method)
        self.threshold = float(threshold)
        self.train_weak_draws = int(train_weak_draws)
        self.forward_chunk = int(forward_chunk)

        self.lr = float(lr)
        self.relative_ridge = float(relative_ridge)
        self.damping_denom = int(damping_denom)
        self.min_ridge = float(min_ridge)
        self.max_param_step = float(max_param_step)
        self.max_rel_tangent_step = float(max_rel_tangent_step)

        self.check_period = int(check_period)
        self.check_scales = tuple(float(v) for v in check_scales)
        self.check_groups = int(check_groups)
        self.check_outer = int(check_outer)

        self.refresh_period = int(refresh_period)
        self.refresh_groups = int(refresh_groups)
        self.refresh_outer = int(refresh_outer)
        self.rank_tol = float(rank_tol)
        self.guard_tol = float(guard_tol)
        self.cluster_tol = float(cluster_tol)
        self.secondary_min_gap = float(secondary_min_gap)

        # Anchor Galerkin small matrices (exact S_zz and Z0^H B, pilot K_zz).
        s_zz_t, z0_b_t = anchor_exact_gram_and_b_overlap(self.reference, self.anchor)
        self.S_zz_np = s_zz_t.detach().cpu().numpy()
        self.Z0_dag_B_np = z0_b_t.detach().cpu().numpy()
        self.K_zz_np = np.asarray(anchor_kzz["K_zz_mc"], dtype=np.float64)

        evals_a, evecs_a = torch.linalg.eigh(self.reference.A.detach().cpu())
        self.A_evals_np = evals_a.to(torch.float64).numpy()
        self.A_evecs_np = evecs_a.numpy()

        # Precompute pattern-mean diagonal on anchor support keys for fast shift safety checks.
        with torch.no_grad():
            anc_rows = self.reference.space.index.unrank(self.anchor.keys)
            self._anc_dbar_min = float(pattern_mean_diagonal(self.H, anc_rows).min().item())

        # Per-head parameter layouts.
        self.heads = list(self.family.states)
        self.layouts = [RealParameterLayout(h) for h in self.heads]
        self.anchor_cache = AnchorActionCache(
            hamiltonian_digest=self.reference.hamiltonian_digest,
            anchor_digest=self.anchor.digest,
            n_roots=self.anchor.n_roots,
            dtype=self.anchor.dtype,
            max_entries=int(anchor_cache_max_entries),
        )

        # Policies (lagged_mixture=False by Phase 3 contract).
        self.train_policy = build_phase3_rank_measure(
            self.spec, self.reference, self.anchor, n_outer=self.train_outer, include_core=False
        )
        self.check_policy = build_phase3_rank_measure(
            self.spec, self.reference, self.anchor, n_outer=self.check_outer, include_core=False
        )
        self.refresh_policy = build_phase3_rank_measure(
            self.spec, self.reference, self.anchor, n_outer=self.refresh_outer, include_core=True
        )

        # Independent RNG streams for training weak edges, midpoint check, and refresh.
        self.train_gen = torch.Generator(device=self.device)
        self.train_gen.manual_seed(
            stream_seed(
                {"stream": "p3_train_edges", "arm": arm, "case": spec.case_id, "seed": seed}
            )
        )
        self.check_gen = torch.Generator(device=self.device)
        self.check_gen.manual_seed(
            stream_seed(
                {"stream": "p3_check_edges", "arm": arm, "case": spec.case_id, "seed": seed}
            )
        )
        self.refresh_gen = torch.Generator(device=self.device)
        self.refresh_gen.manual_seed(
            stream_seed(
                {"stream": "p3_refresh_edges", "arm": arm, "case": spec.case_id, "seed": seed}
            )
        )

        # Initialize anchor target matrix a_mat [m, m].
        self.a_mat = self._compute_a_mat(self.block)

        # Counters & state.
        self.attempt = 0
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.exception_steps = 0
        self.refresh_attempts = 0
        self.refresh_accepted = 0
        self.refresh_version = 0
        self.post_refresh_check_due = False
        self.check_counter = 0

    def _compute_a_mat(self, blk: NWOBlock) -> torch.Tensor:
        m = self.spec.n_roots
        if self.target == "unit":
            return torch.eye(m, dtype=blk.dtype, device=self.device)
        a_np, diag = solve_anchor_galerkin(
            self.S_zz_np,
            self.K_zz_np,
            self.Z0_dag_B_np,
            blk.U,
            blk.sigma,
            rank_tol=self.rank_tol,
        )
        if a_np is None:
            raise RuntimeError(f"Initial anchor Galerkin failed: {diag}")
        return torch.from_numpy(np.ascontiguousarray(a_np)).to(device=self.device, dtype=blk.dtype)

    def _snapshot_params(self) -> list[torch.Tensor]:
        return [lay.pack_parameters().detach().clone() for lay in self.layouts]

    @staticmethod
    def _write_flat(lay: RealParameterLayout, vec: torch.Tensor) -> None:
        for p, v in zip(lay.parameters, lay.unflatten(vec), strict=True):
            p.copy_(v)

    def _restore_params(self, saved: Sequence[torch.Tensor]) -> None:
        with torch.no_grad():
            for lay, vec in zip(self.layouts, saved, strict=True):
                self._write_flat(lay, vec)

    def _eval_midpoint_delta_L(
        self,
        panels: Sequence[MeasureBatch],
        saved_params: Sequence[torch.Tensor],
        cand_delta: Sequence[torch.Tensor],
        scale: float,
        gen_state: torch.Tensor,
    ) -> float:
        """Exact fixed-source midpoint identity: L(Y+d) - L(Y) = Re <d, R(Y + d/2)>."""
        self.check_gen.set_state(gen_state.clone())
        m = self.spec.n_roots
        ell = self.log_scales
        sigma = self.block.sigma
        a_t = self.a_mat
        total_dl = 0.0
        n_p = float(len(panels))

        with torch.no_grad():
            for bat in panels:
                x = bat.configurations
                w = (-bat.log_measure.to(torch.float64)).exp()
                outside = ~self.reference.is_core_mask(x)
                # Evaluate F_old at saved_params.
                self._restore_params(saved_params)
                f_old = self.q_family.amplitude(x, log_scale=ell.reshape(1, m))
                # Evaluate F_new at saved_params - scale * cand_delta.
                for lay, p0, dp in zip(self.layouts, saved_params, cand_delta, strict=True):
                    self._write_flat(lay, p0 - float(scale) * dp)
                f_new = self.q_family.amplitude(x, log_scale=ell.reshape(1, m))
                delta_f = (f_new - f_old).masked_fill(~outside[:, None], 0.0)
                f_mid = 0.5 * (f_old + f_new)

                # Evaluate H(F_old) and H(F_new) with the SAME generator draw for H(F_mid) = 0.5(HF_old+HF_new).
                st_panel = self.check_gen.get_state().clone()
                self._restore_params(saved_params)
                hf_old = apply_operator(
                    self.H,
                    self.q_family,
                    x,
                    log_scale=ell.reshape(1, m),
                    chunk_size=self.forward_chunk,
                    method=self.action_method,
                    threshold=self.threshold,
                    n_draws=self.train_weak_draws,
                    generator=self.check_gen,
                )
                self.check_gen.set_state(st_panel)
                for lay, p0, dp in zip(self.layouts, saved_params, cand_delta, strict=True):
                    self._write_flat(lay, p0 - float(scale) * dp)
                hf_new = apply_operator(
                    self.H,
                    self.q_family,
                    x,
                    log_scale=ell.reshape(1, m),
                    chunk_size=self.forward_chunk,
                    method=self.action_method,
                    threshold=self.threshold,
                    n_draws=self.train_weak_draws,
                    generator=self.check_gen,
                )
                hf_mid = 0.5 * (hf_old + hf_new)
                z0_x = self.anchor.lookup(self.reference.space, x).to(f_mid.dtype)
                hz0_x, _ = self.anchor_cache.evaluate(
                    self.H,
                    self.anchor.keys,
                    self.anchor.values,
                    x,
                    hamiltonian_digest=self.reference.hamiltonian_digest,
                    anchor_digest=self.anchor.digest,
                    chunk_size=min(256, self.forward_chunk),
                )
                src = self.block.source(x).to(f_mid.dtype)
                y_mid = z0_x @ a_t.to(f_mid.dtype) + f_mid
                hy_mid = hz0_x.to(f_mid.dtype) @ a_t.to(f_mid.dtype) + hf_mid
                r_mid = (src + hy_mid - y_mid * sigma[None, :]).masked_fill(~outside[:, None], 0.0)
                dl_p = float(
                    (w[:, None] * (delta_f.conj() * r_mid).real).sum().detach().cpu().item()
                )
                total_dl += dl_p
        return total_dl / n_p

    def step(self) -> Phase3StepRecord:
        """Execute one training attempt (with optional midpoint check and atomic rollback)."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        self.attempt += 1
        att = self.attempt
        m = self.spec.n_roots
        ell = self.log_scales
        sigma = self.block.sigma
        a_t = self.a_mat
        saved_params = self._snapshot_params()

        try:
            bat = self.train_policy.draw(
                self.reference.space,
                stream_seed(
                    {
                        "stream": "p3_train_center",
                        "arm": self.arm,
                        "case": self.spec.case_id,
                        "seed": self.seed,
                        "attempt": att,
                    }
                ),
                device=self.device,
            )
            x = bat.configurations
            w = (-bat.log_measure.to(torch.float64)).exp()
            outside = ~self.reference.is_core_mask(x)

            with torch.no_grad():
                f_x = self.q_family.amplitude(x, log_scale=ell.reshape(1, m))
                z0_x = self.anchor.lookup(self.reference.space, x).to(f_x.dtype)
                hz0_x, _ = self.anchor_cache.evaluate(
                    self.H,
                    self.anchor.keys,
                    self.anchor.values,
                    x,
                    hamiltonian_digest=self.reference.hamiltonian_digest,
                    anchor_digest=self.anchor.digest,
                    chunk_size=min(256, self.forward_chunk),
                )
                hf_x = apply_operator(
                    self.H,
                    self.q_family,
                    x,
                    log_scale=ell.reshape(1, m),
                    chunk_size=self.forward_chunk,
                    method=self.action_method,
                    threshold=self.threshold,
                    n_draws=self.train_weak_draws,
                    generator=self.train_gen,
                )
                src = self.block.source(x).to(f_x.dtype)
                y_tr = z0_x @ a_t.to(f_x.dtype) + f_x
                hy_tr = hz0_x.to(f_x.dtype) @ a_t.to(f_x.dtype) + hf_x
                res = (src + hy_tr - y_tr * sigma[None, :]).masked_fill(~outside[:, None], 0.0)
                loss_proxy = float(
                    (
                        w[:, None]
                        * (
                            0.5 * (y_tr.conj() * (hy_tr - y_tr * sigma[None, :])).real
                            + (y_tr.conj() * src).real
                        )
                    )
                    .masked_fill(~outside[:, None], 0.0)
                    .sum()
                    .detach()
                    .cpu()
                    .item()
                )
                dbar = pattern_mean_diagonal(self.H, x)
                diag_pre = dbar[:, None] - sigma[None, :]
                ext_pre = diag_pre[outside]
                min_pre = float(ext_pre.min().item()) if ext_pre.numel() > 0 else 1.0
                if not np.isfinite(min_pre) or min_pre <= 1e-9:
                    self.rejected_steps += 1
                    return Phase3StepRecord(
                        attempt=att,
                        accepted=False,
                        reason=f"nonpositive_precond_denom:{min_pre:.3e}",
                        loss_proxy=loss_proxy,
                        realized_displacement=0.0,
                        applied_scale=0.0,
                        max_rel_tangent=0.0,
                        min_precond_denom=min_pre,
                        max_ridge=0.0,
                        max_primal_defect=0.0,
                        downshift_Eh=self.downshift,
                        refresh_version=self.refresh_version,
                        checked=False,
                        check_delta_L=None,
                        seconds=perf_counter() - t0,
                        n_outer_rows=len(x),
                        n_unique_ext_rows=0,
                    )
                metric, pullback = nwo_block_jacobi_metric_and_pullback(res, diag_pre, None)

            # Per-head sample-space MinSR with fixed damping reference denominator (256).
            cand_deltas: list[torch.Tensor] = []
            max_ridge = 0.0
            max_defect = 0.0
            max_rel_tan = 0.0
            n_uniq_ext = 0
            for a_idx in range(m):
                x_pre, t_pre, sqrt_m, u_w = build_nwo_preconditioned_design_and_target(
                    self.heads[a_idx],
                    x,
                    w,
                    outside,
                    ell[a_idx],
                    self.layouts[a_idx],
                    metric_col=metric[:, a_idx],
                    pullback_col=pullback[:, a_idx],
                    space=self.reference.space,
                    chunk_size=min(256, self.forward_chunk),
                    deduplicate_centers=True,
                )
                n_uniq_ext = max(n_uniq_ext, int(len(u_w)))
                if x_pre.shape[0] == 0:
                    cand_deltas.append(torch.zeros_like(saved_params[a_idx]))
                    continue
                frob2 = float((x_pre * x_pre).sum().item())
                lam = max(self.min_ridge, self.relative_ridge * frob2 / float(self.damping_denom))
                max_ridge = max(max_ridge, lam)
                g_dual = x_pre @ x_pre.T
                g_dual.diagonal().add_(lam)
                sol = torch.linalg.solve(g_dual, t_pre)
                d_a = x_pre.T @ sol
                # Primal residual check: ||(X^T X + lam I) d_a - X^T t_pre|| / ||X^T t_pre||.
                rhs_p = x_pre.T @ t_pre
                lhs_p = x_pre.T @ (x_pre @ d_a) + lam * d_a
                defect = float(
                    torch.linalg.vector_norm(lhs_p - rhs_p).item()
                    / max(float(torch.linalg.vector_norm(rhs_p).item()), 1e-30)
                )
                max_defect = max(max_defect, defect)

                # Scale by lr and apply parameter & physical tangent caps.
                step_a = self.lr * d_a
                p_norm = float(torch.linalg.vector_norm(step_a).item())
                if p_norm > self.max_param_step:
                    step_a = step_a * (self.max_param_step / p_norm)
                # Exact unpreconditioned physical tangent change norm.
                tan_vec = unpreconditioned_tangent_change(x_pre, step_a, sqrt_m, is_complex=False)
                tan_norm = float(torch.linalg.vector_norm(tan_vec).item())
                y_norm = float(
                    ((w * (y_tr[:, a_idx].conj() * y_tr[:, a_idx]).real).masked_fill(~outside, 0.0))
                    .sum()
                    .clamp(min=1e-12)
                    .sqrt()
                    .item()
                )
                rel_tan = tan_norm / max(y_norm, 1e-12)
                if rel_tan > self.max_rel_tangent_step:
                    step_a = step_a * (self.max_rel_tangent_step / rel_tan)
                    rel_tan = self.max_rel_tangent_step
                max_rel_tan = max(max_rel_tan, rel_tan)
                cand_deltas.append(step_a)

            do_check = bool(
                self.post_refresh_check_due
                or (self.check_period > 0 and att % self.check_period == 0)
            )
            applied_scale = 1.0
            check_dl: float | None = None
            accepted = True
            reason = "ok"

            if do_check:
                self.check_counter += 1
                chk_panels = [
                    self.check_policy.draw(
                        self.reference.space,
                        stream_seed(
                            {
                                "stream": "p3_check_center",
                                "arm": self.arm,
                                "case": self.spec.case_id,
                                "seed": self.seed,
                                "chk": self.check_counter,
                                "g": g,
                            }
                        ),
                        device=self.device,
                    )
                    for g in range(self.check_groups)
                ]
                base_gen_state = self.check_gen.get_state().clone()
                accepted = False
                reason = "midpoint_check_no_descent"
                end_gen_state = base_gen_state
                for sc in self.check_scales:
                    dl = self._eval_midpoint_delta_L(
                        chk_panels, saved_params, cand_deltas, sc, base_gen_state
                    )
                    end_gen_state = self.check_gen.get_state().clone()
                    check_dl = dl
                    if np.isfinite(dl) and dl < 0.0:
                        applied_scale = sc
                        accepted = True
                        reason = f"midpoint_ok_scale_{sc:g}"
                        break
                # Advance check_gen once cleanly.
                self.check_gen.set_state(end_gen_state)
                if accepted:
                    self.post_refresh_check_due = False
                else:
                    self._restore_params(saved_params)
                    self.rejected_steps += 1
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    return Phase3StepRecord(
                        attempt=att,
                        accepted=False,
                        reason=reason,
                        loss_proxy=loss_proxy,
                        realized_displacement=0.0,
                        applied_scale=0.0,
                        max_rel_tangent=max_rel_tan,
                        min_precond_denom=min_pre,
                        max_ridge=max_ridge,
                        max_primal_defect=max_defect,
                        downshift_Eh=self.downshift,
                        refresh_version=self.refresh_version,
                        checked=True,
                        check_delta_L=check_dl,
                        seconds=perf_counter() - t0,
                        n_outer_rows=len(x),
                        n_unique_ext_rows=n_uniq_ext,
                    )

            # Commit accepted update and verify all parameters remain finite.
            with torch.no_grad():
                disp2 = 0.0
                for lay, p0, dp in zip(self.layouts, saved_params, cand_deltas, strict=True):
                    new_p = p0 - applied_scale * dp
                    if not bool(torch.isfinite(new_p).all().item()):
                        raise RuntimeError("nonfinite_parameters_after_update")
                    self._write_flat(lay, new_p)
                    disp2 += float(((applied_scale * dp) ** 2).sum().item())
            self.accepted_steps += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return Phase3StepRecord(
                attempt=att,
                accepted=True,
                reason=reason,
                loss_proxy=loss_proxy,
                realized_displacement=float(np.sqrt(disp2)),
                applied_scale=applied_scale,
                max_rel_tangent=max_rel_tan,
                min_precond_denom=min_pre,
                max_ridge=max_ridge,
                max_primal_defect=max_defect,
                downshift_Eh=self.downshift,
                refresh_version=self.refresh_version,
                checked=do_check,
                check_delta_L=check_dl,
                seconds=perf_counter() - t0,
                n_outer_rows=len(x),
                n_unique_ext_rows=n_uniq_ext,
            )
        except Exception as exc:
            self._restore_params(saved_params)
            self.exception_steps += 1
            self.rejected_steps += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return Phase3StepRecord(
                attempt=att,
                accepted=False,
                reason=f"exception:{type(exc).__name__}:{exc}",
                loss_proxy=float("nan"),
                realized_displacement=0.0,
                applied_scale=0.0,
                max_rel_tangent=0.0,
                min_precond_denom=float("nan"),
                max_ridge=0.0,
                max_primal_defect=0.0,
                downshift_Eh=self.downshift,
                refresh_version=self.refresh_version,
                checked=False,
                check_delta_L=None,
                seconds=perf_counter() - t0,
                n_outer_rows=0,
                n_unique_ext_rows=0,
            )

    def _candidate_downshifts(self) -> list[float]:
        """Return candidate downshifts: at most 1 rung down in ladder_Eh, then current rung."""
        cur = float(self.downshift)
        if self.response_shift != "guarded_ladder":
            return [cur]
        lower = [v for v in self.ladder_Eh if v < cur - 1e-12]
        if lower:
            return [lower[-1], cur]
        return [cur]

    def maybe_refresh(self, *, total_attempts: int) -> dict[str, Any]:
        """Perform an independent training-only refresh every refresh_period attempts."""
        if (
            self.refresh_period <= 0
            or self.attempt <= 0
            or self.attempt >= int(total_attempts)
            or (self.attempt % self.refresh_period) != 0
        ):
            return {"triggered": False}

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        self.refresh_attempts += 1
        r_idx = self.refresh_attempts
        m = self.spec.n_roots
        p = self.reference.p

        def _draw_rf(tag: str) -> list[MeasureBatch]:
            return [
                self.refresh_policy.draw(
                    self.reference.space,
                    stream_seed(
                        {
                            "stream": f"p3_refresh_{tag}",
                            "arm": self.arm,
                            "case": self.spec.case_id,
                            "seed": self.seed,
                            "r": r_idx,
                            "g": g,
                        }
                    ),
                    device=self.device,
                )
                for g in range(self.refresh_groups)
            ]

        panels_m = _draw_rf("M")
        panels_a1 = _draw_rf("A1")
        panels_a2 = _draw_rf("A2")

        sm_g, km_g, _ = collect_split_panel_moments(
            self.H,
            reference=self.reference,
            anchor=self.anchor,
            q_family=self.q_family,
            log_scales=self.log_scales,
            panels=panels_m,
            anchor_cache=self.anchor_cache,
            action_method=self.action_method,
            threshold=self.threshold,
            n_draws=self.train_weak_draws,
            generator=self.refresh_gen,
            chunk_size=self.forward_chunk,
        )
        sa1_g, ka1_g, _ = collect_split_panel_moments(
            self.H,
            reference=self.reference,
            anchor=self.anchor,
            q_family=self.q_family,
            log_scales=self.log_scales,
            panels=panels_a1,
            anchor_cache=self.anchor_cache,
            action_method=self.action_method,
            threshold=self.threshold,
            n_draws=self.train_weak_draws,
            generator=self.refresh_gen,
            chunk_size=self.forward_chunk,
        )
        sa2_g, ka2_g, _ = collect_split_panel_moments(
            self.H,
            reference=self.reference,
            anchor=self.anchor,
            q_family=self.q_family,
            log_scales=self.log_scales,
            panels=panels_a2,
            anchor_cache=self.anchor_cache,
            action_method=self.action_method,
            threshold=self.threshold,
            n_draws=self.train_weak_draws,
            generator=self.refresh_gen,
            chunk_size=self.forward_chunk,
        )

        # Build basis map strictly for this arm ('sds' or 'full') from independent M.
        bmap = build_sds_basis_map(
            sm_g.mean(axis=0),
            km_g.mean(axis=0),
            self.A_evals_np,
            self.A_evecs_np,
            m=m,
            mode=self.arm,
            rank_tol=self.rank_tol,
            secondary_min_gap=self.secondary_min_gap,
        )
        if bmap.status != "ok" or bmap.L is None:
            return {
                "triggered": True,
                "attempt": self.attempt,
                "accepted": False,
                "reason": f"basis_map_failed:{bmap.status}:{bmap.reason}",
                "refresh_version": self.refresh_version,
                "seconds": perf_counter() - t0,
            }

        L = bmap.L
        sa1_p = L.conj().T @ sa1_g.mean(axis=0) @ L
        ka1_p = L.conj().T @ ka1_g.mean(axis=0) @ L
        sa2_p = L.conj().T @ sa2_g.mean(axis=0) @ L
        ka2_p = L.conj().T @ ka2_g.mean(axis=0) @ L
        eff_guard = min(self.spec.n_guard, max(0, bmap.total_dim - m))
        sel = select_nwo_a1_a2(
            sa1_p,
            ka1_p,
            sa2_p,
            ka2_p,
            n_roots=m,
            n_guard=eff_guard,
            rank_tol=self.rank_tol,
            guard_tol=self.guard_tol,
            cluster_tol=self.cluster_tol,
        )
        if sel.status != "ok" or sel.coefficients is None:
            return {
                "triggered": True,
                "attempt": self.attempt,
                "accepted": False,
                "reason": f"selection_failed:{sel.reason}",
                "refresh_version": self.refresh_version,
                "seconds": perf_counter() - t0,
            }

        coeff_raw = L @ sel.coefficients  # [p + 2m, m]
        # Rayleigh energies on A2 for the selected raw coefficients.
        e_a2_num = np.einsum("ai,ab,bi->i", coeff_raw.conj(), ka2_g.mean(axis=0), coeff_raw).real
        e_a2_den = np.einsum("ai,ab,bi->i", coeff_raw.conj(), sa2_g.mean(axis=0), coeff_raw).real
        if np.any(e_a2_den <= 0.0) or not np.isfinite(e_a2_num).all():
            return {
                "triggered": True,
                "attempt": self.attempt,
                "accepted": False,
                "reason": "nonpositive_refresh_energy_den",
                "refresh_version": self.refresh_version,
                "seconds": perf_counter() - t0,
            }
        # Normalize physical state columns so U retains its true physical norm (not rescaled to 1).
        col_norms = np.sqrt(e_a2_den)
        coeff_raw_normed = coeff_raw / col_norms[None, :]
        e_a2 = e_a2_num / e_a2_den
        u_new = coeff_raw_normed[:p, :]

        perm, _, u_aligned, e_aligned, min_ov, track_ok = track_roots_by_u(
            self.block.U, u_new, e_a2, min_overlap=0.2
        )
        if not track_ok:
            return {
                "triggered": True,
                "attempt": self.attempt,
                "accepted": False,
                "reason": f"low_u_tracking_overlap:{min_ov:.3f}",
                "min_overlap": min_ov,
                "refresh_version": self.refresh_version,
                "seconds": perf_counter() - t0,
            }

        # Precompute A2 exterior min(bar_D) for shift safety check.
        with torch.no_grad():
            a2_rows = torch.cat([b.configurations for b in panels_a2], dim=0)
            a2_ext = ~self.reference.is_core_mask(a2_rows)
            a2_min_dbar = (
                float(pattern_mean_diagonal(self.H, a2_rows[a2_ext]).min().item())
                if bool(a2_ext.any().item())
                else self._anc_dbar_min
            )

        # Split-half A2 external moments for independent projected curvature check.
        half = max(1, len(sa2_g) // 2)
        s_dd_h1 = sa2_g[:half, p:, p:].mean(axis=0)
        k_dd_h1 = ka2_g[:half, p:, p:].mean(axis=0)
        s_dd_h2 = sa2_g[half:, p:, p:].mean(axis=0)
        k_dd_h2 = ka2_g[half:, p:, p:].mean(axis=0)

        u_t = torch.from_numpy(np.ascontiguousarray(u_aligned)).to(
            device=self.device, dtype=self.block.dtype
        )
        e_t = torch.from_numpy(np.ascontiguousarray(e_aligned)).to(
            device=self.device, dtype=torch.float64
        )

        # Guarded downshift ladder: try 1 rung down, then current rung.
        reject_reasons: list[str] = []
        for s_cand in self._candidate_downshifts():
            sig_cand = e_aligned - float(s_cand)
            max_sig = float(np.max(sig_cand))
            if self._anc_dbar_min - max_sig <= 1e-4:
                reject_reasons.append(
                    f"s={s_cand}:support_denom={self._anc_dbar_min - max_sig:.3e}"
                )
                continue
            if a2_min_dbar - max_sig <= 1e-4:
                reject_reasons.append(f"s={s_cand}:a2_precond_denom={a2_min_dbar - max_sig:.3e}")
                continue
            # Anchor curvature check (always) + Galerkin solve if target == 'galerkin'.
            a_cand_np, a_diag = solve_anchor_galerkin(
                self.S_zz_np,
                self.K_zz_np,
                self.Z0_dag_B_np,
                u_aligned,
                sig_cand,
                rank_tol=self.rank_tol,
            )
            if a_cand_np is None:
                reject_reasons.append(f"s={s_cand}:anchor_curv:{a_diag.get('reason')}")
                continue
            # Split-half projected curvature check on [Z^0, F].
            c_h1 = check_projected_curvature(s_dd_h1, k_dd_h1, sig_cand, rank_tol=self.rank_tol)
            c_h2 = check_projected_curvature(s_dd_h2, k_dd_h2, sig_cand, rank_tol=self.rank_tol)
            if not (c_h1["positive"] and c_h2["positive"]):
                reject_reasons.append(
                    f"s={s_cand}:proj_curv(h1={c_h1['margin_Eh']},h2={c_h2['margin_Eh']})"
                )
                continue
            cand_blk = self.reference.from_ritz_update(
                u_t, e_t, V=None, downshift=float(s_cand), version=self.refresh_version + 1
            )
            probe = self.reference.check_negative_curvature_probe(self.H, cand_blk)
            if probe.get("negative_curvature", False):
                reject_reasons.append(f"s={s_cand}:neg_curv_probe(margin={probe.get('margin_Eh')})")
                continue

            # Atomic commit!
            self.block = cand_blk
            self.downshift = float(s_cand)
            self.refresh_version += 1
            self.refresh_accepted += 1
            self.a_mat = (
                torch.eye(m, dtype=cand_blk.dtype, device=self.device)
                if self.target == "unit"
                else torch.from_numpy(np.ascontiguousarray(a_cand_np)).to(
                    device=self.device, dtype=cand_blk.dtype
                )
            )
            self.post_refresh_check_due = True
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return {
                "triggered": True,
                "attempt": self.attempt,
                "accepted": True,
                "reason": "ok",
                "arm": self.arm,
                "refresh_version": self.refresh_version,
                "downshift_Eh": self.downshift,
                "energies_Eh": [float(v) for v in e_aligned.tolist()],
                "u_norms": [float(v) for v in np.linalg.norm(u_aligned, axis=0).tolist()],
                "min_overlap": min_ov,
                "perm": [int(v) for v in perm.tolist()],
                "basis_dim": bmap.total_dim,
                "r_sec": bmap.r_sec,
                "min_secondary_gap_Eh": bmap.min_secondary_gap_Eh,
                "anchor_min_curv_Eh": a_diag.get("min_curvature_Eh"),
                "proj_curv_h1_Eh": c_h1["margin_Eh"],
                "proj_curv_h2_Eh": c_h2["margin_Eh"],
                "probe_margin_Eh": probe.get("margin_Eh"),
                "prior_candidate_rejections": reject_reasons,
                "seconds": perf_counter() - t0,
            }

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "triggered": True,
            "attempt": self.attempt,
            "accepted": False,
            "reason": "all_shift_candidates_rejected",
            "candidate_rejections": reject_reasons,
            "refresh_version": self.refresh_version,
            "downshift_Eh": self.downshift,
            "seconds": perf_counter() - t0,
        }

    def save_checkpoint(
        self, path: Path, *, width: int, sets: int, extra: dict[str, Any] | None = None
    ) -> None:
        payload = {
            "schema": "nwo.phase3.checkpoint.v1",
            "case_id": self.spec.case_id,
            "arm": self.arm,
            "seed": self.seed,
            "width": int(width),
            "sets": int(sets),
            "target": self.target,
            "reference_digest": self.reference.digest,
            "anchor_digest": self.anchor.digest,
            "attempt": self.attempt,
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "exception_steps": self.exception_steps,
            "refresh_attempts": self.refresh_attempts,
            "refresh_accepted": self.refresh_accepted,
            "refresh_version": self.refresh_version,
            "post_refresh_check_due": self.post_refresh_check_due,
            "check_counter": self.check_counter,
            "downshift": self.downshift,
            "log_scales": self.log_scales.detach().cpu(),
            "a_mat": self.a_mat.detach().cpu(),
            "block_U": self.block.U.detach().cpu(),
            "block_energies": self.block.energies.detach().cpu(),
            "block_downshift": self.block.downshift,
            "block_version": self.block.version,
            "block_digest": self.block.digest,
            "model_state_dict": {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in self.family.state_dict().items()
            },
            "model_digest": model_parameter_digest(self.family),
            "train_gen_state": self.train_gen.get_state().cpu(),
            "check_gen_state": self.check_gen.get_state().cpu(),
            "refresh_gen_state": self.refresh_gen.get_state().cpu(),
            "extra": extra or {},
        }
        atomic_torch_save(path, payload)

    def load_checkpoint(self, path: Path) -> dict[str, Any]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("schema") != "nwo.phase3.checkpoint.v1":
            raise ValueError(f"Unsupported checkpoint schema: {ckpt.get('schema')}")
        if ckpt["arm"] != self.arm or int(ckpt["seed"]) != self.seed:
            raise ValueError(
                f"Checkpoint identity mismatch: ({ckpt['arm']}, {ckpt['seed']}) != ({self.arm}, {self.seed})"
            )
        if (
            ckpt["reference_digest"] != self.reference.digest
            or ckpt["anchor_digest"] != self.anchor.digest
        ):
            raise ValueError("Checkpoint reference/anchor digest mismatch")

        self.family.load_state_dict(
            {
                k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in ckpt["model_state_dict"].items()
            }
        )
        self.log_scales = ckpt["log_scales"].to(device=self.device, dtype=torch.float64)
        self.a_mat = ckpt["a_mat"].to(device=self.device, dtype=self.block.dtype)
        self.block = self.reference.from_ritz_update(
            ckpt["block_U"].to(device=self.device, dtype=self.block.dtype),
            ckpt["block_energies"].to(device=self.device, dtype=torch.float64),
            V=None,
            downshift=float(ckpt["block_downshift"]),
            version=int(ckpt["block_version"]),
        )
        self.attempt = int(ckpt["attempt"])
        self.accepted_steps = int(ckpt["accepted_steps"])
        self.rejected_steps = int(ckpt["rejected_steps"])
        self.exception_steps = int(ckpt["exception_steps"])
        self.refresh_attempts = int(ckpt["refresh_attempts"])
        self.refresh_accepted = int(ckpt["refresh_accepted"])
        self.refresh_version = int(ckpt["refresh_version"])
        self.post_refresh_check_due = bool(ckpt["post_refresh_check_due"])
        self.check_counter = int(ckpt["check_counter"])
        self.downshift = float(ckpt["downshift"])

        # Restore RNG states (GPU generators require ByteTensor on CPU for set_state).
        self.train_gen.set_state(ckpt["train_gen_state"].to(dtype=torch.uint8, device="cpu"))
        self.check_gen.set_state(ckpt["check_gen_state"].to(dtype=torch.uint8, device="cpu"))
        self.refresh_gen.set_state(ckpt["refresh_gen_state"].to(dtype=torch.uint8, device="cpu"))
        return ckpt


def run_nwo_segment(
    trainer: Phase3NWOTrainer,
    *,
    out_dir: Path,
    total_attempts: int,
    save_attempts: Sequence[int],
    width: int,
    sets: int,
    max_segment_attempts: int | None = None,
    checkpoint_every: int = 200,
) -> dict[str, Any]:
    """Run (or resume) a Phase 3 NWO trajectory up to ``total_attempts`` or segment limit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_path = out_dir / "steps.jsonl"
    refresh_path = out_dir / "refresh.jsonl"
    latest_ckpt = out_dir / "latest_checkpoint.pt"
    save_set = set(int(v) for v in save_attempts)

    if latest_ckpt.exists() and trainer.attempt == 0:
        trainer.load_checkpoint(latest_ckpt)

    if trainer.attempt == 0 and 0 in save_set:
        snap0 = out_dir / "snapshot_0000.pt"
        if not snap0.exists():
            trainer.save_checkpoint(snap0, width=width, sets=sets)

    target_attempt = int(total_attempts)
    if max_segment_attempts is not None:
        target_attempt = min(target_attempt, trainer.attempt + int(max_segment_attempts))

    seg_t0 = perf_counter()
    train_s = 0.0
    refresh_s = 0.0
    io_s = 0.0

    with (
        steps_path.open("a", encoding="utf-8") as fh_s,
        refresh_path.open("a", encoding="utf-8") as fh_r,
    ):
        while trainer.attempt < target_attempt:
            rec = trainer.step()
            train_s += rec.seconds
            fh_s.write(json.dumps(asdict(rec)) + "\n")
            fh_s.flush()

            # Save snapshot BEFORE refresh at scheduled checkpoint attempts, matching contract.
            if trainer.attempt in save_set:
                ti0 = perf_counter()
                trainer.save_checkpoint(
                    out_dir / f"snapshot_{trainer.attempt:04d}.pt", width=width, sets=sets
                )
                io_s += perf_counter() - ti0

            rf = trainer.maybe_refresh(total_attempts=total_attempts)
            if rf.get("triggered"):
                refresh_s += float(rf.get("seconds", 0.0))
                fh_r.write(json.dumps(rf) + "\n")
                fh_r.flush()

            if checkpoint_every > 0 and (
                trainer.attempt % checkpoint_every == 0 or trainer.attempt == target_attempt
            ):
                ti0 = perf_counter()
                trainer.save_checkpoint(latest_ckpt, width=width, sets=sets)
                io_s += perf_counter() - ti0

    if trainer.attempt == int(total_attempts):
        ti0 = perf_counter()
        trainer.save_checkpoint(out_dir / "final_checkpoint.pt", width=width, sets=sets)
        trainer.save_checkpoint(latest_ckpt, width=width, sets=sets)
        io_s += perf_counter() - ti0

    summary = {
        "schema": "nwo.phase3.train_segment.v1",
        "case_id": trainer.spec.case_id,
        "arm": trainer.arm,
        "seed": trainer.seed,
        "attempt": trainer.attempt,
        "total_attempts": int(total_attempts),
        "complete": bool(trainer.attempt >= int(total_attempts)),
        "accepted_steps": trainer.accepted_steps,
        "rejected_steps": trainer.rejected_steps,
        "exception_steps": trainer.exception_steps,
        "refresh_attempts": trainer.refresh_attempts,
        "refresh_accepted": trainer.refresh_accepted,
        "refresh_version": trainer.refresh_version,
        "downshift_Eh": trainer.downshift,
        "model_digest": model_parameter_digest(trainer.family),
        "segment_timings_s": {
            "train_s": train_s,
            "refresh_s": refresh_s,
            "io_s": io_s,
            "wall_s": perf_counter() - seg_t0,
        },
    }
    atomic_write_json(out_dir / "train_state.json", summary)
    return summary
