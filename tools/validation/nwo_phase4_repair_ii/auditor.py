"""Section 3.3 paired control-variate B/C auditor and zero-training calibration for Repair II.

Provides:
  - Raw independent B/C audit via ``audit_inwo_deploy_state`` (joint centroid jackknife SE,
    influence-series split-Rhat and ESS, generalized trace & ground-projected 2D excited trace).
  - Paired control-variate estimator:
      E_cv = E_new - (E_anchor_hat - E_anchor_exact)
    evaluated on a shared mixture guide covering BOTH ``state`` and ``anchor_state`` with
    matched weak-edge RNG streams and simultaneous leave-one-chain-out jackknife.
  - Paired Role C residual-squared difference (new minus anchor, signed Eh^2) with
    simultaneous leave-one-group-out jackknife and one-sided 95% upper bound.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    INWODeployState,
    NWOAnalyticAnchor,
    NWOReference,
    draw_fixed_quota_full_support_panel,
    evaluate_inwo_action,
    evaluate_inwo_action_pair,
    evaluate_inwo_state,
)
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import stream_seed
from tools.validation.nwo_phase3_repair.born_audit import Independence, chains
from tools.validation.nwo_phase4.audit import audit_inwo_deploy_state


@torch.no_grad()
def evaluate_paired_anchor_control_variate(
    state: INWODeployState,
    anchor_state: INWODeployState,
    exact_anchor_energies_Eh: np.ndarray,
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
    b_samples: int = 192,
    b_burn_in: int = 48,
    b_thin: int = 4,
    c_groups: int = 4,
    c_outer: int = 512,
    chunk_size: int = 1024,
    z_one_sided: float = 1.6448536269514722,
) -> dict[str, Any]:
    """Evaluate paired B control-variate (new vs exact anchor) and paired C residual difference."""
    t0 = perf_counter()
    m = state.n_roots
    e0_ex = np.asarray(exact_anchor_energies_Eh, dtype=np.float64)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=device)

    # --- Paired B on shared mixture guide covering BOTH state and anchor_state ---
    def _mix_amp(x: torch.Tensor) -> torch.Tensor:
        xn = evaluate_inwo_state(state, ref, anchor, x, chunk_size=chunk_size).to(torch.float64)
        xa = evaluate_inwo_state(anchor_state, ref, anchor, x, chunk_size=chunk_size).to(
            torch.float64
        )
        return torch.cat((xn, xa), dim=1)

    prop = Independence(ref, anchor, amplitudes=_mix_amp, chunk=chunk_size)
    gen_mc = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": "paired_B_mh"})
    )
    rows_b, moved_b, attempts_b = chains(
        _mix_amp,
        prop,
        count=b_chains,
        burn=b_burn_in,
        samples=b_samples,
        thin=b_thin,
        generator=gen_mc,
    )

    c_num_new = np.zeros((b_chains, m), dtype=np.float64)
    c_den_new = np.zeros((b_chains, m), dtype=np.float64)
    c_num_anc = np.zeros((b_chains, m), dtype=np.float64)
    c_den_anc = np.zeros((b_chains, m), dtype=np.float64)

    for ci in range(b_chains):
        xc = rows_b[ci]
        # Matched per-chain action RNG seed for common random numbers on weak edges!
        act_seed = stream_seed({**seed_tag, "role": "paired_B_act", "chain": ci})
        gen_n = torch.Generator(device=device).manual_seed(act_seed)
        gen_a = torch.Generator(device=device).manual_seed(act_seed)

        Xn, HXn = evaluate_inwo_action(
            state,
            H,
            ref,
            anchor,
            anchor_cache,
            xc,
            method=action_method,
            threshold=threshold,
            draws=audit_weak_draws,
            generator=gen_n,
            chunk_size=chunk_size,
        )
        Xa, HXa = evaluate_inwo_action(
            anchor_state,
            H,
            ref,
            anchor,
            anchor_cache,
            xc,
            method=action_method,
            threshold=threshold,
            draws=audit_weak_draws,
            generator=gen_a,
            chunk_size=chunk_size,
        )
        g_mix = ((Xn.conj() * Xn).real.sum(dim=-1) + (Xa.conj() * Xa).real.sum(dim=-1)).clamp_min(
            1e-300
        )
        inv_g = 1.0 / g_mix
        c_num_new[ci] = ((Xn.conj() * HXn).real * inv_g[:, None]).mean(dim=0).cpu().numpy()
        c_den_new[ci] = ((Xn.conj() * Xn).real * inv_g[:, None]).mean(dim=0).cpu().numpy()
        c_num_anc[ci] = ((Xa.conj() * HXa).real * inv_g[:, None]).mean(dim=0).cpu().numpy()
        c_den_anc[ci] = ((Xa.conj() * Xa).real * inv_g[:, None]).mean(dim=0).cpu().numpy()

    e_new = c_num_new.sum(axis=0) / np.maximum(c_den_new.sum(axis=0), 1e-30)
    e_anc = c_num_anc.sum(axis=0) / np.maximum(c_den_anc.sum(axis=0), 1e-30)
    # Control-variate energy: E_cv = E_new - (E_anc_hat - E_anc_exact)
    e_cv = e_new - (e_anc - e0_ex)

    tot_nn, tot_dn = c_num_new.sum(axis=0), c_den_new.sum(axis=0)
    tot_na, tot_da = c_num_anc.sum(axis=0), c_den_anc.sum(axis=0)
    jack_cv = np.zeros((b_chains, m), dtype=np.float64)
    for ci in range(b_chains):
        en_i = (tot_nn - c_num_new[ci]) / np.maximum(tot_dn - c_den_new[ci], 1e-30)
        ea_i = (tot_na - c_num_anc[ci]) / np.maximum(tot_da - c_den_anc[ci], 1e-30)
        jack_cv[ci] = en_i - (ea_i - e0_ex)

    scale_jk = np.sqrt(b_chains - 1.0)
    cv_se_mEh = (jack_cv.std(axis=0, ddof=0) * scale_jk * 1000.0).tolist()
    jack_cv_exc = jack_cv[:, 1:].mean(axis=1) if m > 1 else jack_cv[:, 0]
    g_exc_cv_mEh = float(1000.0 * (e0_ex[1:].mean() - e_cv[1:].mean())) if m > 1 else 0.0
    g_exc_cv_se_mEh = float(jack_cv_exc.std(ddof=0) * scale_jk * 1000.0)
    d0_cv_mEh = float(1000.0 * (e_cv[0] - e0_ex[0]))
    d0_cv_se_mEh = float(cv_se_mEh[0])
    jack_cv_gaps = (jack_cv[:, 1:] - jack_cv[:, :1]) * 1000.0
    cv_gaps_mEh = ((e_cv[1:] - e_cv[0]) * 1000.0).tolist()
    cv_gap_se_mEh = (jack_cv_gaps.std(axis=0, ddof=0) * scale_jk).tolist()

    t_b = perf_counter() - t0

    # --- Paired Role C on shared full-support panels with matched weak-edge streams ---
    tc0 = perf_counter()
    e_new_t = torch.tensor(e_cv, dtype=torch.float64, device=device)
    e_anc_t = torch.tensor(e0_ex, dtype=torch.float64, device=device)
    num_n = np.zeros((c_groups, m), dtype=np.float64)
    den_n = np.zeros((c_groups, m), dtype=np.float64)
    num_a = np.zeros((c_groups, m), dtype=np.float64)
    den_a = np.zeros((c_groups, m), dtype=np.float64)

    for g in range(c_groups):
        gen_cg = torch.Generator(device="cpu").manual_seed(
            stream_seed({**seed_tag, "role": "paired_C_panel", "group": g})
        )
        x_g, w_g = draw_fixed_quota_full_support_panel(
            ref, anchor, c_outer, gen_cg, device, anchor_fraction=0.80
        )
        sa = stream_seed({**seed_tag, "role": "paired_C_act_a", "group": g})
        sb = stream_seed({**seed_tag, "role": "paired_C_act_b", "group": g})
        Xn, Han, Hbn = evaluate_inwo_action_pair(
            state,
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
        Xa, Haa, Hba = evaluate_inwo_action_pair(
            anchor_state,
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
        dn_a, dn_b = Han - Xn * e_new_t[None, :], Hbn - Xn * e_new_t[None, :]
        da_a, da_b = Haa - Xa * e_anc_t[None, :], Hba - Xa * e_anc_t[None, :]
        num_n[g] = (w_g[:, None] * (dn_a.conj() * dn_b).real).sum(dim=0).cpu().numpy()
        den_n[g] = (w_g[:, None] * (Xn.conj() * Xn).real).sum(dim=0).cpu().numpy()
        num_a[g] = (w_g[:, None] * (da_a.conj() * da_b).real).sum(dim=0).cpu().numpy()
        den_a[g] = (w_g[:, None] * (Xa.conj() * Xa).real).sum(dim=0).cpu().numpy()

    res2_n = num_n.sum(axis=0) / np.maximum(den_n.sum(axis=0), 1e-30)
    res2_a = num_a.sum(axis=0) / np.maximum(den_a.sum(axis=0), 1e-30)
    diff_res2 = res2_n - res2_a  # new minus anchor (Eh^2), signed!
    block_n = float(num_n.sum() / max(den_n.sum(), 1e-30))
    block_a = float(num_a.sum() / max(den_a.sum(), 1e-30))
    block_diff = block_n - block_a

    if c_groups >= 2:
        jk_d = np.zeros((c_groups, m), dtype=np.float64)
        jk_bd = np.zeros(c_groups, dtype=np.float64)
        for g in range(c_groups):
            rn = (num_n.sum(0) - num_n[g]) / np.maximum(den_n.sum(0) - den_n[g], 1e-30)
            ra = (num_a.sum(0) - num_a[g]) / np.maximum(den_a.sum(0) - den_a[g], 1e-30)
            jk_d[g] = rn - ra
            bn = (num_n.sum() - num_n[g].sum()) / max(den_n.sum() - den_n[g].sum(), 1e-30)
            ba = (num_a.sum() - num_a[g].sum()) / max(den_a.sum() - den_a[g].sum(), 1e-30)
            jk_bd[g] = bn - ba
        sc_c = np.sqrt(c_groups - 1.0)
        diff_res2_se = (jk_d.std(axis=0, ddof=0) * sc_c).tolist()
        diff_res2_ucb95 = (diff_res2 + z_one_sided * np.asarray(diff_res2_se)).tolist()
        block_diff_se = float(jk_bd.std(ddof=0) * sc_c)
        block_diff_ucb95 = float(block_diff + z_one_sided * block_diff_se)
    else:
        diff_res2_se = [float("nan")] * m
        diff_res2_ucb95 = [float("nan")] * m
        block_diff_se = float("nan")
        block_diff_ucb95 = float("nan")
    t_c = perf_counter() - tc0

    return {
        "B_cv": {
            "energies_cv_Eh": e_cv.tolist(),
            "energies_cv_se_mEh": cv_se_mEh,
            "energies_raw_on_mix_Eh": e_new.tolist(),
            "anchor_hat_on_mix_Eh": e_anc.tolist(),
            "G_exc_cv_mEh": g_exc_cv_mEh,
            "G_exc_cv_se_mEh": g_exc_cv_se_mEh,
            "G_exc_cv_lcb95_mEh": g_exc_cv_mEh - z_one_sided * g_exc_cv_se_mEh,
            "d0_cv_mEh": d0_cv_mEh,
            "d0_cv_se_mEh": d0_cv_se_mEh,
            "d0_cv_ucb95_mEh": d0_cv_mEh + z_one_sided * d0_cv_se_mEh,
            "gaps_cv_mEh": cv_gaps_mEh,
            "gap_cv_se_mEh": cv_gap_se_mEh,
            "accept_stats": {
                "local_rate": float(moved_b[0].mean() / max(1, attempts_b[0])),
                "global_rate": float(moved_b[1].mean() / max(1, attempts_b[1])),
            },
            "seconds": t_b,
        },
        "C_paired": {
            "new_signed_res2_Eh2": res2_n.tolist(),
            "anchor_signed_res2_Eh2": res2_a.tolist(),
            "diff_signed_res2_Eh2": diff_res2.tolist(),
            "diff_signed_res2_se_Eh2": diff_res2_se,
            "diff_signed_res2_ucb95_Eh2": diff_res2_ucb95,
            "block_new_res2_Eh2": block_n,
            "block_anchor_res2_Eh2": block_a,
            "block_diff_res2_Eh2": block_diff,
            "block_diff_res2_se_Eh2": block_diff_se,
            "block_diff_res2_ucb95_Eh2": block_diff_ucb95,
            "seconds": t_c,
        },
        "total_paired_s": perf_counter() - t0,
    }


def audit_full_repair_ii(
    state: INWODeployState,
    anchor_state: INWODeployState,
    exact_anchor_energies_Eh: np.ndarray,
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
    b_samples: int = 192,
    b_burn_in: int = 48,
    b_thin: int = 4,
    c_groups: int = 4,
    c_outer: int = 512,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Run BOTH raw independent B/C audit and paired anchor control-variate B/C audit."""
    raw = audit_inwo_deploy_state(
        state,
        H,
        ref,
        anchor,
        seed_tag={**seed_tag, "audit_kind": "raw_indep"},
        device=device,
        action_method=action_method,
        threshold=threshold,
        audit_weak_draws=audit_weak_draws,
        b_chains=b_chains,
        b_samples=b_samples,
        b_burn_in=b_burn_in,
        b_thin=b_thin,
        c_groups=c_groups,
        c_outer=c_outer,
        chunk_size=chunk_size,
    )
    paired = evaluate_paired_anchor_control_variate(
        state,
        anchor_state,
        exact_anchor_energies_Eh,
        H,
        ref,
        anchor,
        seed_tag={**seed_tag, "audit_kind": "paired_cv"},
        device=device,
        action_method=action_method,
        threshold=threshold,
        audit_weak_draws=audit_weak_draws,
        b_chains=b_chains,
        b_samples=b_samples,
        b_burn_in=b_burn_in,
        b_thin=b_thin,
        c_groups=c_groups,
        c_outer=c_outer,
        chunk_size=chunk_size,
    )
    return {"raw": raw, "paired": paired}
