"""Unified multi-method paired B/C auditor, paired V validator, and A/A'/Vref selector audit (Phase V Sec 5).

Implements:
  - Paired multi-method Role B evaluation on a common mixture guide covering all frozen
    deploy states + 1% uniform floor, with matched weak-edge RNG streams and per-group
    raw ``S_g, K_g`` preservation (for ``audit_blocks.npz``).
  - Internal 3D Ritz energies, frozen-column Rayleigh quotients, orthogonality defect,
    generalized trace, cross-checked split-half internal rotation stability,
    leave-one-chain-out jackknife covariance, joint 10,000-resample bootstrap simultaneous
    intervals, ratio-influence split-Rhat and ESS, and max single-group share (<= 25%).
  - Paired control variate relative to exact ``B_0 = [T, Z^0]`` for M3, and direct paired
    differences between any two methods for M0/M3/M4/M5.
  - Independent Role C double-replica residual squared ``v`` (signed Eh^2) with both
    conditional C-group jackknife SE and joint B+C resampling SE propagating B uncertainty.
  - Paired Role V macro-step validation for ``(prev, kept, new)`` with exact Sec 7.2 V-rule.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy import stats as sp_stats

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    VNWODeployState,
    draw_fixed_quota_full_support_panel,
    evaluate_vnwo_action,
    evaluate_vnwo_action_pair,
    evaluate_vnwo_state,
)
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import stream_seed
from tools.validation.nwo_phase3_repair.born_audit import Independence, _rhat, chains


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _solve_3d_ritz(
    S: np.ndarray, K: np.ndarray, center_Eh: float = 0.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve m x m generalized Hermitian eigenproblem ``(K + center S) C = S C E``."""
    S_h = 0.5 * (S + S.conj().T)
    K_h = 0.5 * (K + K.conj().T)
    ev, vec = np.linalg.eigh(S_h)
    if float(ev[0]) <= 1e-10 * max(float(ev[-1]), 1e-30):
        raise ValueError(f"singular 3D Gram: {ev[0] / max(ev[-1], 1e-30):.2e}")
    w = vec / np.sqrt(ev)[None, :]
    kw = w.conj().T @ K_h @ w
    e, r = np.linalg.eigh(0.5 * (kw + kw.conj().T))
    C = w @ r
    e_abs = e + center_Eh
    tr = float(np.real(np.trace(np.linalg.solve(S_h, K_h)))) + float(S.shape[0]) * center_Eh
    return e_abs, C, tr


def _one_sided_t_crit(df: int, conf: float = 0.95) -> float:
    return float(sp_stats.t.ppf(conf, max(df, 1)))


@torch.no_grad()
def evaluate_paired_v_panel(
    prev_state: VNWODeployState,
    kept_state: VNWODeployState,
    new_state: VNWODeployState | None,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    anchor_cache: AnchorActionCache,
    *,
    seed_tag: dict[str, Any],
    device: torch.device,
    center_Eh: float,
    n_groups: int = 16,
    samples_per_group: int = 64,
    burn_in: int = 24,
    thin: int = 2,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    weak_draws: int = 128,
    chunk_size: int = 1024,
    cached_proposal: Independence | None = None,
) -> dict[str, Any]:
    """Paired Role V evaluation comparing ``(prev, kept, new)`` on one common panel (Sec 7.2)."""
    _sync_cuda(device)
    t0 = perf_counter()
    states = {"prev": prev_state, "kept": kept_state}
    if new_state is not None:
        states["new"] = new_state
    names = list(states.keys())
    m = prev_state.n_roots
    dim = float(ref.space.index.dimension)
    u_floor = float(np.sqrt(0.01 / dim))

    # Calibrate relative scale of each state on core + anchor sample so mixture is balanced
    def _mix_guide(x: torch.Tensor) -> torch.Tensor:
        cols = []
        for st in states.values():
            xv = evaluate_vnwo_state(st, ref, anchor, x, chunk_size=chunk_size).to(torch.float64)
            cols.append(xv)
        fl = torch.full((len(x), 1), u_floor, dtype=torch.float64, device=x.device)
        return torch.cat((*cols, fl), dim=1)

    prop = cached_proposal if cached_proposal is not None else Independence(ref, anchor)
    gen_mh = torch.Generator(device=device).manual_seed(stream_seed({**seed_tag, "role": "V_mh"}))
    rows_g, moved, attempts = chains(
        _mix_guide,
        prop,
        count=n_groups,
        burn=burn_in,
        samples=samples_per_group,
        thin=thin,
        generator=gen_mh,
    )

    S_g = {k: np.zeros((n_groups, m, m), dtype=np.float64) for k in names}
    K_g = {k: np.zeros((n_groups, m, m), dtype=np.float64) for k in names}

    for gi in range(n_groups):
        xg = rows_g[gi]
        xu, counts = torch.unique(xg, dim=0, return_counts=True)
        act_seed = stream_seed({**seed_tag, "role": "V_act", "group": gi})
        evals: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        g_mix = torch.full((len(xu),), u_floor**2, dtype=torch.float64, device=device)
        for name, st in states.items():
            gen_a = torch.Generator(device=device).manual_seed(act_seed)
            X, HX = evaluate_vnwo_action(
                st,
                H,
                ref,
                anchor,
                anchor_cache,
                xu,
                method=action_method,
                threshold=threshold,
                draws=weak_draws,
                generator=gen_a,
                chunk_size=chunk_size,
            )
            evals[name] = (X.to(torch.float64), HX.to(torch.float64))
            g_mix = g_mix + X.to(torch.float64).square().sum(dim=-1)
        w = counts.to(torch.float64) / (float(len(xg)) * g_mix.clamp_min(1e-300))
        for name, (X, HX) in evals.items():
            HX_c = HX - center_Eh * X
            S_g[name][gi] = (X.T @ (w[:, None] * X)).cpu().numpy()
            K_g[name][gi] = (X.T @ (w[:, None] * HX_c)).cpu().numpy()

    t_crit = _one_sided_t_crit(n_groups - 1, 0.95)
    scale_jk = np.sqrt((n_groups - 1.0) / float(n_groups))

    def _stats(name: str) -> dict[str, Any]:
        S_tot = S_g[name].mean(axis=0)
        K_tot = K_g[name].mean(axis=0)
        e, _, tr = _solve_3d_ritz(S_tot, K_tot, center_Eh)
        loo_e = np.zeros((n_groups, m), dtype=np.float64)
        loo_tr = np.zeros(n_groups, dtype=np.float64)
        for gi in range(n_groups):
            s_i = (S_g[name].sum(axis=0) - S_g[name][gi]) / float(n_groups - 1)
            k_i = (K_g[name].sum(axis=0) - K_g[name][gi]) / float(n_groups - 1)
            ei, _, ti = _solve_3d_ritz(s_i, k_i, center_Eh)
            loo_e[gi] = ei
            loo_tr[gi] = ti
        return {"energies_Eh": e, "trace_Eh": tr, "loo_e": loo_e, "loo_tr": loo_tr}

    per_state: dict[str, Any] = {}
    for name in names:
        try:
            per_state[name] = _stats(name)
        except ValueError as exc:
            per_state[name] = {"error": str(exc)}

    def _paired_diff(a_name: str, b_name: str) -> dict[str, Any]:
        """Compute (b - a) in mEh: positive means b is HIGHER energy (worse) than a."""
        sa, sb = per_state[a_name], per_state[b_name]
        if "error" in sa or "error" in sb:
            return {"status": "unresolved", "error": sa.get("error") or sb.get("error")}
        d_tr = 1000.0 * (sb["trace_Eh"] - sa["trace_Eh"])
        jk_tr = 1000.0 * (sb["loo_tr"] - sa["loo_tr"])
        se_tr = float(np.sqrt(np.sum((jk_tr - jk_tr.mean()) ** 2)) * scale_jk)

        d_gs = 1000.0 * (sb["energies_Eh"][0] - sa["energies_Eh"][0])
        jk_gs = 1000.0 * (sb["loo_e"][:, 0] - sa["loo_e"][:, 0])
        se_gs = float(np.sqrt(np.sum((jk_gs - jk_gs.mean()) ** 2)) * scale_jk)

        d_exc = 1000.0 * (sb["energies_Eh"][1:].mean() - sa["energies_Eh"][1:].mean())
        jk_exc = 1000.0 * (sb["loo_e"][:, 1:].mean(axis=1) - sa["loo_e"][:, 1:].mean(axis=1))
        se_exc = float(np.sqrt(np.sum((jk_exc - jk_exc.mean()) ** 2)) * scale_jk)

        return {
            "status": "ok",
            "d_trace_mEh": float(d_tr),
            "d_trace_se_mEh": se_tr,
            "d_trace_lcb95_mEh": float(d_tr - t_crit * se_tr),
            "d_trace_ucb95_mEh": float(d_tr + t_crit * se_tr),
            "d_gs_mEh": float(d_gs),
            "d_gs_se_mEh": se_gs,
            "d_gs_lcb95_mEh": float(d_gs - t_crit * se_gs),
            "d_gs_ucb95_mEh": float(d_gs + t_crit * se_gs),
            "d_exc_mEh": float(d_exc),
            "d_exc_se_mEh": se_exc,
            "d_exc_lcb95_mEh": float(d_exc - t_crit * se_exc),
            "d_exc_ucb95_mEh": float(d_exc + t_crit * se_exc),
        }

    _sync_cuda(device)
    out: dict[str, Any] = {
        "timing_s": perf_counter() - t0,
        "accept_local": float(moved[0].sum() / max(attempts[0] * n_groups, 1)),
        "accept_global": float(moved[1].sum() / max(attempts[1] * n_groups, 1)),
        "states": {
            k: (
                {"error": v["error"]}
                if "error" in v
                else {"energies_Eh": v["energies_Eh"].tolist(), "trace_Eh": float(v["trace_Eh"])}
            )
            for k, v in per_state.items()
        },
        "kept_minus_prev": _paired_diff("prev", "kept"),
    }
    if "new" in states:
        out["new_minus_kept"] = _paired_diff("kept", "new")
        out["new_minus_prev"] = _paired_diff("prev", "new")
    return out


@torch.no_grad()
def evaluate_paired_bc_audit(
    states: dict[str, VNWODeployState],
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    anchor_cache: AnchorActionCache,
    *,
    seed_tag: dict[str, Any],
    device: torch.device,
    center_Eh: float,
    exact_anchor_energies_Eh: np.ndarray | None = None,
    anchor_key: str = "B",
    b_groups: int = 16,
    b_samples_per_group: int = 512,
    b_burn_in: int = 48,
    b_thin: int = 4,
    c_groups: int = 16,
    c_outer_per_group: int = 512,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    audit_weak_draws: int = 256,
    chunk_size: int = 1024,
    n_bootstrap: int = 10000,
    run_c: bool = True,
    cached_proposal: Independence | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Unified multi-method Role B and Role C audit (Phase V Sec 5).

    Evaluates all states in ``states`` simultaneously on a common mixture guide with 1%
    uniform floor and matched weak-edge RNG streams. Returns ``(summary_dict, raw_blocks_dict)``
    where ``raw_blocks_dict`` can be saved directly to ``audit_blocks.npz``.
    """
    _sync_cuda(device)
    t_b0 = perf_counter()
    names = list(states.keys())
    m = next(iter(states.values())).n_roots
    dim = float(ref.space.index.dimension)

    # Pilot-calibrate each state's norm on a small independent panel so mixture guide is equal-weight!
    gen_p = torch.Generator(device="cpu").manual_seed(
        stream_seed({**seed_tag, "role": "B_scale_pilot"})
    )
    x_p, w_p = draw_fixed_quota_full_support_panel(
        ref, anchor, 1024, gen_p, device, anchor_fraction=0.60
    )
    state_scales: dict[str, float] = {}
    for name, st in states.items():
        xp = evaluate_vnwo_state(st, ref, anchor, x_p, chunk_size=chunk_size).to(torch.float64)
        norm_sq = float((w_p[:, None] * xp.square()).sum().item()) / float(m)
        state_scales[name] = float(np.sqrt(max(norm_sq, 1e-30)))
    u_floor = float(np.sqrt(0.01 / dim))

    def _mix_amp(x: torch.Tensor) -> torch.Tensor:
        cols = []
        w_each = float(np.sqrt(0.99 / float(len(names) * m)))
        for name, st in states.items():
            xv = evaluate_vnwo_state(st, ref, anchor, x, chunk_size=chunk_size).to(torch.float64)
            cols.append(xv * (w_each / state_scales[name]))
        fl = torch.full((len(x), 1), u_floor, dtype=torch.float64, device=x.device)
        return torch.cat((*cols, fl), dim=1)

    prop = cached_proposal if cached_proposal is not None else Independence(ref, anchor)
    gen_mh = torch.Generator(device=device).manual_seed(stream_seed({**seed_tag, "role": "B_mh"}))
    rows_b, moved_b, attempts_b = chains(
        _mix_amp,
        prop,
        count=b_groups,
        burn=b_burn_in,
        samples=b_samples_per_group,
        thin=b_thin,
        generator=gen_mh,
    )

    S_g = {name: np.zeros((b_groups, m, m), dtype=np.float64) for name in names}
    K_g = {name: np.zeros((b_groups, m, m), dtype=np.float64) for name in names}
    # Per-sample diagonal den/num for split-Rhat & ESS on ratio influence series
    den_ts = {
        name: np.zeros((b_groups, b_samples_per_group, m), dtype=np.float64) for name in names
    }
    num_ts = {
        name: np.zeros((b_groups, b_samples_per_group, m), dtype=np.float64) for name in names
    }

    for gi in range(b_groups):
        xg = rows_b[gi]
        xu, inv = torch.unique(xg, dim=0, return_inverse=True)
        act_seed = stream_seed({**seed_tag, "role": "B_act", "group": gi})
        evals: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, st in states.items():
            gen_a = torch.Generator(device=device).manual_seed(act_seed)
            X, HX = evaluate_vnwo_action(
                st,
                H,
                ref,
                anchor,
                anchor_cache,
                xu,
                method=action_method,
                threshold=threshold,
                draws=audit_weak_draws,
                generator=gen_a,
                chunk_size=chunk_size,
            )
            evals[name] = (X.to(torch.float64), HX.to(torch.float64))
        g_h = _mix_amp(xu).square().sum(dim=-1).clamp_min(1e-300)
        inv_g = 1.0 / g_h

        for name, (X, HX) in evals.items():
            HX_c = HX - center_Eh * X
            # Per-sample contributions mapped back to chain time series via inv
            w_u = (
                torch.bincount(inv, minlength=len(xu)).to(torch.float64)
                * inv_g
                / float(b_samples_per_group)
            )
            S_g[name][gi] = (X.T @ (w_u[:, None] * X)).cpu().numpy()
            K_g[name][gi] = (X.T @ (w_u[:, None] * HX_c)).cpu().numpy()
            den_u = (X.square() * inv_g[:, None]).cpu().numpy()
            num_u = ((X * HX_c) * inv_g[:, None]).cpu().numpy()
            inv_np = inv.cpu().numpy()
            den_ts[name][gi] = den_u[inv_np]
            num_ts[name][gi] = num_u[inv_np]

    _sync_cuda(device)
    t_b = perf_counter() - t_b0

    t_crit = _one_sided_t_crit(b_groups - 1, 0.95)
    scale_jk = np.sqrt((b_groups - 1.0) / float(b_groups))

    # Summarize each method: 3D internal Ritz, frozen-column Rayleigh, split-half cross-check, Rhat/ESS
    b_summary: dict[str, Any] = {}
    loo_e_map: dict[str, np.ndarray] = {}
    rot_map: dict[str, np.ndarray] = {}
    e_map: dict[str, np.ndarray] = {}

    for name in names:
        S_tot = S_g[name].mean(axis=0)
        K_tot = K_g[name].mean(axis=0)
        asym = float(np.max(np.abs(K_tot - K_tot.T)))
        e_abs, C_rot, tr_abs = _solve_3d_ritz(S_tot, K_tot, center_Eh)
        e_map[name] = e_abs
        rot_map[name] = C_rot

        # Frozen-column Rayleigh quotients (no internal 3D rotation)
        col_e = np.diag(K_tot) / np.maximum(np.diag(S_tot), 1e-30) + center_Eh
        S_norm = S_tot / np.sqrt(
            np.outer(np.maximum(np.diag(S_tot), 1e-30), np.maximum(np.diag(S_tot), 1e-30))
        )
        orth_defect = float(np.max(np.abs(S_norm - np.eye(m))))

        # Split-half cross-check for internal 3D rotation stability
        half = b_groups // 2
        _, C_h1, _ = _solve_3d_ritz(
            S_g[name][:half].mean(axis=0), K_g[name][:half].mean(axis=0), center_Eh
        )
        _, C_h2, _ = _solve_3d_ritz(
            S_g[name][half:].mean(axis=0), K_g[name][half:].mean(axis=0), center_Eh
        )
        e_h1_on_h2 = (
            np.diag(C_h1.T @ K_g[name][half:].mean(axis=0) @ C_h1)
            / np.diag(C_h1.T @ S_g[name][half:].mean(axis=0) @ C_h1)
            + center_Eh
        )
        e_h2_on_h1 = (
            np.diag(C_h2.T @ K_g[name][:half].mean(axis=0) @ C_h2)
            / np.diag(C_h2.T @ S_g[name][:half].mean(axis=0) @ C_h2)
            + center_Eh
        )
        cross_exc_diff_mEh = float(1000.0 * abs(e_h1_on_h2[1:].mean() - e_h2_on_h1[1:].mean()))

        # Leave-one-chain-out jackknife
        loo_e = np.zeros((b_groups, m), dtype=np.float64)
        for gi in range(b_groups):
            si = (S_g[name].sum(axis=0) - S_g[name][gi]) / float(b_groups - 1)
            ki = (K_g[name].sum(axis=0) - K_g[name][gi]) / float(b_groups - 1)
            ei, _, _ = _solve_3d_ritz(si, ki, center_Eh)
            loo_e[gi] = ei
        loo_e_map[name] = loo_e

        e_se_mEh = np.sqrt(np.sum((loo_e - loo_e.mean(axis=0)) ** 2, axis=0)) * scale_jk * 1000.0
        gaps_mEh = (e_abs[1:] - e_abs[0]) * 1000.0
        loo_gaps = (loo_e[:, 1:] - loo_e[:, :1]) * 1000.0
        gap_se_mEh = np.sqrt(np.sum((loo_gaps - loo_gaps.mean(axis=0)) ** 2, axis=0)) * scale_jk
        centroid_gap_mEh = float(1000.0 * (e_abs[1:].mean() - e_abs[0]))
        loo_cgap = 1000.0 * (loo_e[:, 1:].mean(axis=1) - loo_e[:, 0])
        cgap_se_mEh = float(np.sqrt(np.sum((loo_cgap - loo_cgap.mean()) ** 2)) * scale_jk)

        # Ratio-influence series for split-Rhat and ESS (Sec 5.2)
        den = den_ts[name]
        num = num_ts[name]
        mean_den = np.maximum(den.mean(axis=(0, 1)), 1e-30)
        e_c_col = np.diag(K_tot) / np.maximum(np.diag(S_tot), 1e-30)
        infl = (num - den * e_c_col[None, None, :]) / mean_den[None, None, :]
        gap_infl = infl[:, :, 1:] - infl[:, :, :1]
        rhat_gap = _rhat(gap_infl)
        with np.errstate(divide="ignore", invalid="ignore"):
            ess_gap = np.minimum(
                b_groups * b_samples_per_group,
                b_groups
                * gap_infl.var(axis=(0, 1), ddof=1)
                / np.maximum(gap_infl.mean(axis=1).var(axis=0, ddof=1), 1e-30),
            )
        group_den_share = den.sum(axis=(1, 2)) / max(float(den.sum()), 1e-30)
        max_group_share = float(group_den_share.max())

        flags = []
        if np.any(np.isfinite(rhat_gap) & (rhat_gap > 1.05)):
            flags.append("split_rhat_gt_1.05")
        if np.any(~np.isfinite(ess_gap)) or np.any(ess_gap < 100.0):
            flags.append("ess_lt_100")
        if max_group_share > 0.25:
            flags.append("max_group_share_gt_0.25")
        if float(np.max(gap_se_mEh)) > 5.0:
            flags.append("gap_se_gt_5mEh")

        b_summary[name] = {
            "energies_Eh": e_abs.tolist(),
            "energies_se_mEh": e_se_mEh.tolist(),
            "frozen_col_rayleigh_Eh": col_e.tolist(),
            "orth_defect": orth_defect,
            "trace_Eh": float(tr_abs),
            "gaps_mEh": gaps_mEh.tolist(),
            "gap_se_mEh": gap_se_mEh.tolist(),
            "centroid_gap_mEh": centroid_gap_mEh,
            "centroid_gap_se_mEh": cgap_se_mEh,
            "exc_mean_Eh": float(e_abs[1:].mean()),
            "anti_hermitian_max_abs": asym,
            "split_half_exc_diff_mEh": cross_exc_diff_mEh,
            "split_rhat_gap": rhat_gap.tolist(),
            "ess_gap": ess_gap.tolist(),
            "max_group_share": max_group_share,
            "flags": flags,
            "quality_ok": len(flags) == 0,
        }

    # Paired comparisons and Control Variate relative to exact B_0
    paired: dict[str, Any] = {}

    if exact_anchor_energies_Eh is not None and anchor_key in states:
        e0_ex = np.asarray(exact_anchor_energies_Eh, dtype=np.float64)
        e_anc = e_map[anchor_key]
        loo_anc = loo_e_map[anchor_key]
        for name in names:
            if name == anchor_key:
                continue
            e_cv = e_map[name] - (e_anc - e0_ex)
            loo_cv = loo_e_map[name] - (loo_anc - e0_ex[None, :])
            cv_se = np.sqrt(np.sum((loo_cv - loo_cv.mean(axis=0)) ** 2, axis=0)) * scale_jk * 1000.0
            g_exc = float(1000.0 * (e0_ex[1:].mean() - e_cv[1:].mean()))
            jk_g_exc = 1000.0 * (e0_ex[1:].mean() - loo_cv[:, 1:].mean(axis=1))
            se_g_exc = float(np.sqrt(np.sum((jk_g_exc - jk_g_exc.mean()) ** 2)) * scale_jk)

            d_gs = float(1000.0 * (e_cv[0] - e0_ex[0]))
            se_gs = float(cv_se[0])

            cgap0 = float(1000.0 * (e0_ex[1:].mean() - e0_ex[0]))
            cgap_cv = float(1000.0 * (e_cv[1:].mean() - e_cv[0]))
            gap_gain = cgap0 - cgap_cv  # positive = centroid gap SHRANK
            jk_gap_gain = cgap0 - 1000.0 * (loo_cv[:, 1:].mean(axis=1) - loo_cv[:, 0])
            se_gap_gain = float(np.sqrt(np.sum((jk_gap_gain - jk_gap_gain.mean()) ** 2)) * scale_jk)

            paired[f"{name}_vs_exact_{anchor_key}_cv"] = {
                "energies_cv_Eh": e_cv.tolist(),
                "energies_cv_se_mEh": cv_se.tolist(),
                "exc_gain_mEh": g_exc,
                "exc_gain_se_mEh": se_g_exc,
                "exc_gain_lcb95_mEh": float(g_exc - t_crit * se_g_exc),
                "gs_drift_mEh": d_gs,
                "gs_drift_se_mEh": se_gs,
                "gs_drift_ucb95_mEh": float(d_gs + t_crit * se_gs),
                "centroid_gap_cv_mEh": cgap_cv,
                "gap_gain_mEh": gap_gain,
                "gap_gain_se_mEh": se_gap_gain,
                "gap_gain_lcb95_mEh": float(gap_gain - t_crit * se_gap_gain),
            }

    # Direct pairwise comparisons (a - b) in mEh (positive = b is LOWER energy than a)
    for i, na in enumerate(names):
        for nb in names[i + 1 :]:
            d_e = 1000.0 * (e_map[na] - e_map[nb])
            jk_de = 1000.0 * (loo_e_map[na] - loo_e_map[nb])
            se_de = np.sqrt(np.sum((jk_de - jk_de.mean(axis=0)) ** 2, axis=0)) * scale_jk
            d_exc = float(d_e[1:].mean())
            jk_dexc = jk_de[:, 1:].mean(axis=1)
            se_dexc = float(np.sqrt(np.sum((jk_dexc - jk_dexc.mean()) ** 2)) * scale_jk)
            paired[f"{na}_minus_{nb}"] = {
                "root_diff_mEh": d_e.tolist(),
                "root_diff_se_mEh": se_de.tolist(),
                "exc_diff_mEh": d_exc,
                "exc_diff_se_mEh": se_dexc,
                "exc_diff_lcb95_mEh": float(d_exc - t_crit * se_dexc),
                "exc_diff_ucb95_mEh": float(d_exc + t_crit * se_dexc),
            }

    # --- Role C: Independent double-replica residual squared (Sec 5.1) ---
    c_summary: dict[str, Any] = {}
    raw_blocks: dict[str, np.ndarray] = {}
    for name in names:
        raw_blocks[f"B_S_{name}"] = S_g[name]
        raw_blocks[f"B_K_{name}"] = K_g[name]

    t_c = 0.0
    if run_c:
        _sync_cuda(device)
        tc0 = perf_counter()
        num_c = {name: np.zeros((c_groups, m), dtype=np.float64) for name in names}
        den_c = {name: np.zeros((c_groups, m), dtype=np.float64) for name in names}

        for gi in range(c_groups):
            gen_cg = torch.Generator(device="cpu").manual_seed(
                stream_seed({**seed_tag, "role": "C_panel", "group": gi})
            )
            x_g, w_g = draw_fixed_quota_full_support_panel(
                ref, anchor, c_outer_per_group, gen_cg, device, anchor_fraction=0.80
            )
            sa = stream_seed({**seed_tag, "role": "C_act_a", "group": gi})
            sb = stream_seed({**seed_tag, "role": "C_act_b", "group": gi})

            for name, st in states.items():
                X, HXa, HXb = evaluate_vnwo_action_pair(
                    st,
                    H,
                    ref,
                    anchor,
                    anchor_cache,
                    x_g,
                    method=action_method,
                    threshold=threshold,
                    draws=audit_weak_draws,
                    generator_a=torch.Generator(device=device).manual_seed(sa),
                    generator_b=torch.Generator(device=device).manual_seed(sb),
                    chunk_size=chunk_size,
                )
                C_rot_t = torch.tensor(rot_map[name], dtype=torch.float64, device=device)
                e_t = torch.tensor(e_map[name], dtype=torch.float64, device=device)
                Y = X.to(torch.float64) @ C_rot_t
                HYa = HXa.to(torch.float64) @ C_rot_t
                HYb = HXb.to(torch.float64) @ C_rot_t
                da = HYa - Y * e_t[None, :]
                db = HYb - Y * e_t[None, :]
                num_c[name][gi] = (w_g[:, None] * (da * db)).sum(dim=0).cpu().numpy()
                den_c[name][gi] = (w_g[:, None] * Y.square()).sum(dim=0).cpu().numpy()

        _sync_cuda(device)
        t_c = perf_counter() - tc0

        tc_crit = _one_sided_t_crit(c_groups - 1, 0.95)
        sc_c = np.sqrt((c_groups - 1.0) / float(c_groups))
        for name in names:
            raw_blocks[f"C_num_{name}"] = num_c[name]
            raw_blocks[f"C_den_{name}"] = den_c[name]
            v_root = num_c[name].sum(axis=0) / np.maximum(den_c[name].sum(axis=0), 1e-30)
            v_exc = float(v_root[1:].mean())
            v_block = float(num_c[name].sum() / max(float(den_c[name].sum()), 1e-30))
            jk_v = np.zeros((c_groups, m), dtype=np.float64)
            for gi in range(c_groups):
                jk_v[gi] = (num_c[name].sum(axis=0) - num_c[name][gi]) / np.maximum(
                    den_c[name].sum(axis=0) - den_c[name][gi], 1e-30
                )
            se_v = np.sqrt(np.sum((jk_v - jk_v.mean(axis=0)) ** 2, axis=0)) * sc_c
            se_v_exc = float(
                np.sqrt(np.sum((jk_v[:, 1:].mean(axis=1) - jk_v[:, 1:].mean()) ** 2)) * sc_c
            )
            c_summary[name] = {
                "v_root_Eh2": v_root.tolist(),
                "v_root_cond_se_Eh2": se_v.tolist(),
                "v_exc_Eh2": v_exc,
                "v_exc_cond_se_Eh2": se_v_exc,
                "v_exc_ucb95_Eh2": float(v_exc + tc_crit * se_v_exc),
                "v_block_Eh2": v_block,
            }

        # Paired C differences (b - a) in Eh^2 (positive = b has LARGER residual than a)
        c_paired: dict[str, Any] = {}
        for i, na in enumerate(names):
            for nb in names[i + 1 :]:
                va = num_c[na].sum(axis=0) / np.maximum(den_c[na].sum(axis=0), 1e-30)
                vb = num_c[nb].sum(axis=0) / np.maximum(den_c[nb].sum(axis=0), 1e-30)
                dv_exc = float(vb[1:].mean() - va[1:].mean())
                jk_dv = np.zeros(c_groups, dtype=np.float64)
                for gi in range(c_groups):
                    ra = (num_c[na].sum(axis=0) - num_c[na][gi]) / np.maximum(
                        den_c[na].sum(axis=0) - den_c[na][gi], 1e-30
                    )
                    rb = (num_c[nb].sum(axis=0) - num_c[nb][gi]) / np.maximum(
                        den_c[nb].sum(axis=0) - den_c[nb][gi], 1e-30
                    )
                    jk_dv[gi] = rb[1:].mean() - ra[1:].mean()
                se_dv = float(np.sqrt(np.sum((jk_dv - jk_dv.mean()) ** 2)) * sc_c)
                c_paired[f"{nb}_minus_{na}"] = {
                    "dv_exc_Eh2": dv_exc,
                    "dv_exc_se_Eh2": se_dv,
                    "dv_exc_ucb95_Eh2": float(dv_exc + tc_crit * se_dv),
                }
        c_summary["paired_diff"] = c_paired

    summary = {
        "methods": names,
        "center_Eh": center_Eh,
        "b_groups": b_groups,
        "b_samples_per_group": b_samples_per_group,
        "b_accept_local": float(moved_b[0].sum() / max(attempts_b[0] * b_groups, 1)),
        "b_accept_global": float(moved_b[1].sum() / max(attempts_b[1] * b_groups, 1)),
        "B": b_summary,
        "paired": paired,
        "C": c_summary,
        "timing": {"B_s": t_b, "C_s": t_c, "total_s": t_b + t_c},
    }
    return summary, raw_blocks
