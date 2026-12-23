"""Unified frozen-column A/B/C physical auditor and isolated offline judge for Phase 4.

Evaluates BOTH deployable iNWO states (single group of m heads + T + Z^0) and native NES
models (3 unmasked heads) under the exact same frozen-column Role B (Rayleigh/gaps/joint SE)
and Role C (full-support two-replica signed cross-residual) protocol.

Reference energies (FCI or DMRG) are strictly isolated to ``score_against_reference``.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable

import numpy as np
import torch

from nqs_torch.estimator import (
    INWODeployState,
    NWOAnalyticAnchor,
    NWOReference,
    compute_cross_replica_residual,
    draw_fixed_quota_full_support_panel,
    evaluate_inwo_action,
    evaluate_inwo_action_pair,
    evaluate_inwo_state,
)
from nqs_torch.estimator._nwo import _evaluate_model_amplitudes
from nqs_torch.local_energy import AnchorActionCache, apply_operator, apply_operator_pair
from tools.validation.nwo_phase0.common import stream_seed
from tools.validation.nwo_phase3_repair.born_audit import Independence, _rhat, chains


def _split_rhat_and_ess(chain_vals: np.ndarray) -> tuple[float, float]:
    """Compute split-Rhat and bulk ESS proxy from [n_chains, n_samples] array."""
    if chain_vals.ndim != 2 or chain_vals.shape[0] < 2 or chain_vals.shape[1] < 4:
        return float("nan"), float("nan")
    rhat_raw = np.asarray(_rhat(chain_vals), dtype=np.float64).reshape(-1)
    rhat = float(rhat_raw[0]) if len(rhat_raw) else float("nan")
    # Simple chain-level variance ESS estimate:
    # var_between / var_within gives autocorrelation time proxy.
    c_means = chain_vals.mean(axis=1)
    overall_var = float(chain_vals.var(ddof=1))
    between_var = float(c_means.var(ddof=1))
    if between_var <= 1e-30 or overall_var <= 1e-30:
        ess = float(chain_vals.size)
    else:
        ess = float(min(chain_vals.size, chain_vals.shape[0] * overall_var / between_var))
    return rhat, ess


@torch.no_grad()
def _draw_full_support_stratified_group(
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    n_outer: int,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a full-support fixed-quota stratified panel (exact core + 0.80 anchor / 0.20 uniform)."""
    return draw_fixed_quota_full_support_panel(
        ref, anchor, int(n_outer), gen, device, anchor_fraction=0.80
    )


@torch.no_grad()
def audit_frozen_columns_bc(
    *,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    eval_amp: Callable[[torch.Tensor], torch.Tensor],
    eval_act: Callable[[torch.Tensor, torch.Generator], tuple[torch.Tensor, torch.Tensor]],
    eval_act_pair: Callable[
        [torch.Tensor, torch.Generator, torch.Generator],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ],
    n_roots: int,
    seed_tag: dict[str, Any],
    device: torch.device,
    b_chains: int = 16,
    b_samples: int = 256,
    b_burn_in: int = 48,
    b_thin: int = 4,
    c_groups: int = 4,
    c_outer: int = 512,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Run independent Role B (Born-guided MH g_B = sum|X_i|^2) and Role C (full-support 2-replica).

    Returns energies, gaps, joint jackknife SE, split-Rhat, ESS, max group share, and signed
    two-replica C residuals with 95% one-sided upper bounds.
    """
    t0 = perf_counter()
    # --- Role B: MH guided by g_B(x) = sum_i |X_i(x)|^2 with full-sector ergodic proposal ---
    t_b0 = perf_counter()
    prop = Independence(ref, anchor, amplitudes=eval_amp, chunk=chunk_size)
    gen_b_mc = torch.Generator(device=device).manual_seed(stream_seed({**seed_tag, "role": "B_mh"}))
    gen_b_act = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": "B_act"})
    )
    rows_b, moved_b, attempts_b = chains(
        eval_amp,
        prop,
        count=b_chains,
        burn=b_burn_in,
        samples=b_samples,
        thin=b_thin,
        generator=gen_b_mc,
    )
    accept_stats = {
        "local_rate": float(moved_b[0].mean() / max(1, attempts_b[0])),
        "global_rate": float(moved_b[1].mean() / max(1, attempts_b[1])),
    }
    # rows_b shape: [n_chains, n_samples, L]
    c_num = np.zeros((b_chains, n_roots), dtype=np.float64)
    c_den = np.zeros((b_chains, n_roots), dtype=np.float64)
    c_S = np.zeros((b_chains, n_roots, n_roots), dtype=np.float64)
    c_K = np.zeros((b_chains, n_roots, n_roots), dtype=np.float64)
    chain_num_series = np.zeros((b_chains, b_samples, n_roots), dtype=np.float64)
    chain_den_series = np.zeros((b_chains, b_samples, n_roots), dtype=np.float64)

    for ci in range(b_chains):
        x_c = rows_b[ci]
        X_c, HX_c = eval_act(x_c, gen_b_act)
        g_b = (X_c.conj() * X_c).real.sum(dim=-1).clamp_min(1e-300)
        inv_g = 1.0 / g_b
        num_s = ((X_c.conj() * HX_c).real * inv_g[:, None]).cpu().numpy()
        den_s = ((X_c.conj() * X_c).real * inv_g[:, None]).cpu().numpy()
        c_num[ci] = num_s.mean(axis=0)
        c_den[ci] = den_s.mean(axis=0)
        chain_num_series[ci] = num_s
        chain_den_series[ci] = den_s
        xw = X_c * inv_g.sqrt()[:, None]
        hxw = HX_c * inv_g.sqrt()[:, None]
        s_ci = (xw.mH @ xw).real.cpu().numpy() / float(len(x_c))
        k_ci = (xw.mH @ hxw).real.cpu().numpy() / float(len(x_c))
        c_S[ci] = 0.5 * (s_ci + s_ci.T)
        c_K[ci] = 0.5 * (k_ci + k_ci.T)

    tot_num = c_num.sum(axis=0)
    tot_den = np.maximum(c_den.sum(axis=0), 1e-30)
    e_b = tot_num / tot_den
    gaps_b = (e_b[1:] - e_b[0]) * 1000.0
    trace_b = float(e_b.sum())
    exc_mean_b = float(e_b[1:].mean()) if n_roots > 1 else float(e_b[0])
    exc_centroid_gap_b = float((exc_mean_b - e_b[0]) * 1000.0) if n_roots > 1 else 0.0

    # Leave-one-chain-out jackknife for joint energies, gaps, trace, excited mean, and centroid gap.
    jack_e = np.stack(
        [(tot_num - c_num[ci]) / np.maximum(tot_den - c_den[ci], 1e-30) for ci in range(b_chains)],
        axis=0,
    )
    jack_gaps = (jack_e[:, 1:] - jack_e[:, :1]) * 1000.0
    jack_trace = jack_e.sum(axis=1)
    jack_exc_mean = jack_e[:, 1:].mean(axis=1) if n_roots > 1 else jack_e[:, 0]
    jack_centroid_gap = (
        (jack_exc_mean - jack_e[:, 0]) * 1000.0 if n_roots > 1 else np.zeros(b_chains)
    )
    scale_jk = np.sqrt(b_chains - 1.0)
    e_se_mEh = (jack_e.std(axis=0, ddof=0) * scale_jk * 1000.0).tolist()
    gap_se_mEh = (jack_gaps.std(axis=0, ddof=0) * scale_jk).tolist()
    trace_se_mEh = float(jack_trace.std(ddof=0) * scale_jk * 1000.0)
    exc_mean_se_mEh = float(jack_exc_mean.std(ddof=0) * scale_jk * 1000.0)
    exc_centroid_gap_se_mEh = float(jack_centroid_gap.std(ddof=0) * scale_jk)
    max_group_share = float((c_den / tot_den[None, :]).max())

    # Generalized subspace trace & excited-block generalized trace (accounts for non-orthogonality).
    tot_S = c_S.sum(axis=0)
    tot_K = c_K.sum(axis=0)
    try:
        gen_trace_b = float(np.trace(np.linalg.solve(tot_S, tot_K)))
        if n_roots > 1:
            # Ground-projected 2D excited generalized trace:
            s_exc_proj = tot_S[1:, 1:] - np.outer(tot_S[1:, 0], tot_S[0, 1:]) / max(
                tot_S[0, 0], 1e-30
            )
            k_exc_proj = (
                tot_K[1:, 1:]
                - (np.outer(tot_S[1:, 0], tot_K[0, 1:]) + np.outer(tot_K[1:, 0], tot_S[0, 1:]))
                / max(tot_S[0, 0], 1e-30)
                + (tot_K[0, 0] / max(tot_S[0, 0], 1e-30) ** 2)
                * np.outer(tot_S[1:, 0], tot_S[0, 1:])
            )
            gen_exc_mean_b = float(
                np.trace(np.linalg.solve(s_exc_proj, k_exc_proj)) / (n_roots - 1)
            )
        else:
            gen_exc_mean_b = float(e_b[0])
    except np.linalg.LinAlgError:
        gen_trace_b = float("nan")
        gen_exc_mean_b = float("nan")

    # Split-Rhat & ESS on ratio influence series (u_i - E_i v_i) / mean(v_i) and gap differences!
    mean_v = np.maximum(chain_den_series.mean(axis=(0, 1)), 1e-30)
    infl_e = (chain_num_series - e_b[None, None, :] * chain_den_series) / mean_v[None, None, :]
    rhats = []
    esses = []
    for r in range(n_roots):
        rh, es = _split_rhat_and_ess(infl_e[:, :, r])
        rhats.append(rh)
        esses.append(es)
    gap_rhats = []
    gap_esses = []
    for r in range(1, n_roots):
        rh, es = _split_rhat_and_ess(infl_e[:, :, r] - infl_e[:, :, 0])
        gap_rhats.append(rh)
        gap_esses.append(es)
    t_b = perf_counter() - t_b0

    # --- Role C: Full-support two-replica signed cross-residual with frozen E_B ---
    t_c0 = perf_counter()
    e_b_t = torch.tensor(e_b, dtype=torch.float64, device=device)
    X_grps, Ha_grps, Hb_grps, W_grps = [], [], [], []
    for g in range(c_groups):
        gen_cg = torch.Generator(device="cpu").manual_seed(
            stream_seed({**seed_tag, "role": "C_panel", "group": g})
        )
        gen_ca = torch.Generator(device=device).manual_seed(
            stream_seed({**seed_tag, "role": "C_act_a", "group": g})
        )
        gen_cb = torch.Generator(device=device).manual_seed(
            stream_seed({**seed_tag, "role": "C_act_b", "group": g})
        )
        x_g, w_g = _draw_full_support_stratified_group(ref, anchor, c_outer, gen_cg, device)
        X_g, Ha_g, Hb_g = eval_act_pair(x_g, gen_ca, gen_cb)
        X_grps.append(X_g)
        Ha_grps.append(Ha_g)
        Hb_grps.append(Hb_g)
        W_grps.append(w_g)

    c_res = compute_cross_replica_residual(X_grps, Ha_grps, Hb_grps, W_grps, e_b_t)
    t_c = perf_counter() - t_c0

    return {
        "B": {
            "energies_Eh": e_b.tolist(),
            "energies_se_mEh": e_se_mEh,
            "gaps_mEh": gaps_b.tolist(),
            "gap_se_mEh": gap_se_mEh,
            "max_gap_se_mEh": float(max(gap_se_mEh)) if gap_se_mEh else 0.0,
            "trace_Eh": trace_b,
            "trace_se_mEh": trace_se_mEh,
            "gen_trace_Eh": gen_trace_b,
            "exc_mean_Eh": exc_mean_b,
            "exc_mean_se_mEh": exc_mean_se_mEh,
            "gen_exc_mean_Eh": gen_exc_mean_b,
            "exc_centroid_gap_mEh": exc_centroid_gap_b,
            "exc_centroid_gap_se_mEh": exc_centroid_gap_se_mEh,
            "max_group_share": max_group_share,
            "split_rhat": rhats,
            "gap_split_rhat": gap_rhats,
            "max_split_rhat": float(np.nanmax(rhats + gap_rhats)),
            "ess": esses,
            "gap_ess": gap_esses,
            "min_ess": float(np.nanmin(esses)),
            "min_gap_ess": float(np.nanmin(gap_esses)) if gap_esses else float(np.nanmin(esses)),
            "chain_num": c_num.tolist(),
            "chain_den": c_den.tolist(),
            "jack_e_Eh": jack_e.tolist(),
            "accept_stats": accept_stats,
            "seconds": t_b,
        },
        "C": {
            "signed_res2_Eh2": c_res.signed_res2_Eh2.tolist(),
            "signed_res2_se_Eh2": c_res.signed_res2_se_Eh2.tolist(),
            "upper_bound_res_mEh": c_res.upper_bound_res_mEh.tolist(),
            "max_upper_bound_res_mEh": float(c_res.upper_bound_res_mEh.max().item()),
            "block_res2_Eh2": c_res.block_res2_Eh2,
            "block_res2_se_Eh2": c_res.block_res2_se_Eh2,
            "seconds": t_c,
        },
        "total_audit_s": perf_counter() - t0,
    }


def audit_inwo_deploy_state(
    state: INWODeployState,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    *,
    seed_tag: dict[str, Any],
    device: torch.device,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    audit_weak_draws: int = 256,
    b_chains: int = 16,
    b_samples: int = 256,
    b_burn_in: int = 48,
    b_thin: int = 4,
    c_groups: int = 4,
    c_outer: int = 512,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Audit a single deployable iNWO state under the unified B/C evaluator."""
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=device)

    def _amp(x: torch.Tensor) -> torch.Tensor:
        return evaluate_inwo_state(state, ref, anchor, x, chunk_size=chunk_size)

    def _act(x: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return evaluate_inwo_action(
            state,
            H,
            ref,
            anchor,
            anchor_cache,
            x,
            method=action_method,
            threshold=threshold,
            draws=audit_weak_draws,
            generator=gen,
            chunk_size=chunk_size,
        )

    def _act_pair(
        x: torch.Tensor, gen_a: torch.Generator, gen_b: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return evaluate_inwo_action_pair(
            state,
            H,
            ref,
            anchor,
            anchor_cache,
            x,
            method=action_method,
            threshold=threshold,
            draws=audit_weak_draws,
            generator_a=gen_a,
            generator_b=gen_b,
            chunk_size=chunk_size,
        )

    return audit_frozen_columns_bc(
        H=H,
        ref=ref,
        anchor=anchor,
        eval_amp=_amp,
        eval_act=_act,
        eval_act_pair=_act_pair,
        n_roots=state.n_roots,
        seed_tag=seed_tag,
        device=device,
        b_chains=b_chains,
        b_samples=b_samples,
        b_burn_in=b_burn_in,
        b_thin=b_thin,
        c_groups=c_groups,
        c_outer=c_outer,
        chunk_size=chunk_size,
    )


@torch.no_grad()
def audit_nes_family(
    family: torch.nn.Module,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    *,
    n_roots: int,
    seed_tag: dict[str, Any],
    device: torch.device,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    audit_weak_draws: int = 256,
    a_outer: int = 512,
    b_chains: int = 16,
    b_samples: int = 256,
    b_burn_in: int = 48,
    b_thin: int = 4,
    c_groups: int = 4,
    c_outer: int = 512,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Audit a native NES 3-head family (unmasked, no reference columns gifted): A Ritz + B/C."""
    # Calibrate per-head log scales on a quick stratified panel, then fit 3x3 A-Ritz on independent A.
    gen_a = torch.Generator(device="cpu").manual_seed(stream_seed({**seed_tag, "role": "NES_A"}))
    gen_a_act = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": "NES_A_act"})
    )
    x_a, w_a = _draw_full_support_stratified_group(ref, anchor, a_outer, gen_a, device)
    lp_a = torch.cat([family(ch).real.to(torch.float64) for ch in x_a.split(chunk_size)], dim=0)
    log_scales = torch.tensor(
        [
            float(torch.quantile(lp_a[torch.isfinite(lp_a[:, j]), j], 0.90).item())
            for j in range(n_roots)
        ],
        dtype=torch.float64,
        device=device,
    )

    def _raw_amp(x: torch.Tensor) -> torch.Tensor:
        return _evaluate_model_amplitudes(family, x, log_scales, chunk_size=chunk_size)

    F_a = _raw_amp(x_a)
    HF_a = apply_operator(
        H,
        family,
        x_a,
        log_scale=log_scales[None, :],
        method=action_method,
        threshold=threshold,
        n_draws=audit_weak_draws,
        generator=gen_a_act,
        chunk_size=chunk_size,
    )
    sw = w_a.sqrt()
    fw = F_a * sw[:, None]
    hfw = HF_a * sw[:, None]
    S = 0.5 * (fw.mH @ fw + (fw.mH @ fw).mH)
    K = 0.5 * (fw.mH @ hfw + (fw.mH @ hfw).mH)
    # Solve 3x3 Hermitian generalized eigenproblem for frozen NES physical columns.
    s_evals, s_evecs = torch.linalg.eigh(S)
    w_mat = s_evecs / s_evals.clamp_min(1e-12).sqrt()[None, :]
    _, c_rot = torch.linalg.eigh(0.5 * (w_mat.mH @ K @ w_mat + (w_mat.mH @ K @ w_mat).mH))
    C_nes = (w_mat @ c_rot).detach()

    def _amp(x: torch.Tensor) -> torch.Tensor:
        return _raw_amp(x) @ C_nes

    def _act(x: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        f = _raw_amp(x)
        hf = apply_operator(
            H,
            family,
            x,
            log_scale=log_scales[None, :],
            method=action_method,
            threshold=threshold,
            n_draws=audit_weak_draws,
            generator=gen,
            chunk_size=chunk_size,
        )
        return f @ C_nes, hf @ C_nes

    def _act_pair(
        x: torch.Tensor, gen_1: torch.Generator, gen_2: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = _raw_amp(x)
        if action_method == "exact":
            hf_ex = apply_operator(
                H,
                family,
                x,
                log_scale=log_scales[None, :],
                method="exact",
                chunk_size=chunk_size,
            )
            hf1, hf2 = hf_ex, hf_ex
        else:
            hf1, hf2 = apply_operator_pair(
                H,
                family,
                x,
                log_scale=log_scales[None, :],
                method=action_method,
                threshold=threshold,
                n_draws=audit_weak_draws,
                generator=gen_1,
                generator2=gen_2,
                chunk_size=chunk_size,
            )
        return f @ C_nes, hf1 @ C_nes, hf2 @ C_nes

    return audit_frozen_columns_bc(
        H=H,
        ref=ref,
        anchor=anchor,
        eval_amp=_amp,
        eval_act=_act,
        eval_act_pair=_act_pair,
        n_roots=n_roots,
        seed_tag=seed_tag,
        device=device,
        b_chains=b_chains,
        b_samples=b_samples,
        b_burn_in=b_burn_in,
        b_thin=b_thin,
        c_groups=c_groups,
        c_outer=c_outer,
        chunk_size=chunk_size,
    )


def score_against_reference(
    energies_Eh: list[float], ref_energies_Eh: list[float]
) -> dict[str, Any]:
    """Isolated offline judge scoring energies against exact FCI or DMRG reference (in mEh)."""
    e = np.asarray(energies_Eh, dtype=np.float64)
    r = np.asarray(ref_energies_Eh[: len(e)], dtype=np.float64)
    root_err = (e - r) * 1000.0
    abs_root_err = np.abs(root_err)
    gaps_e = (e[1:] - e[0]) * 1000.0
    gaps_r = (r[1:] - r[0]) * 1000.0
    gap_err = gaps_e - gaps_r
    abs_gap_err = np.abs(gap_err)
    return {
        "ref_energies_Eh": r.tolist(),
        "root_errors_mEh": root_err.tolist(),
        "d_root_mEh": float(abs_root_err.max()),
        "d_exc_mEh": float(abs_root_err[1:].max()) if len(e) > 1 else 0.0,
        "gap_errors_mEh": gap_err.tolist(),
        "d_gap_mEh": float(abs_gap_err.max()) if len(e) > 1 else 0.0,
        "exc_centroid_gap_err_mEh": float(gaps_e.mean() - gaps_r.mean()) if len(e) > 1 else 0.0,
    }
