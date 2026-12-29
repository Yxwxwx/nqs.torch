"""Independent validation and reporting panels for refined states."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from scipy.stats import t as student_t

from nqs_torch.models._refinement import (
    RefinedWavefunction,
)

from ._defensive import (
    _DefensiveFermionPrior,
    _derive_seed,
    _make_gen,
    _sample_defensive_mh,
    _sync,
)
from ._refinement_moments import _evaluate_refined_action, _evaluate_refined_action_pair
from ._spin import SpinSquaredOperator

if TYPE_CHECKING:
    from ._refinement import ModelSpaceRefinement


def _chain_split_rhat_and_ess(
    chains_2d: np.ndarray,
) -> tuple[float | None, float | None, str]:
    """Compute real chain-level split-Rhat and autocorrelation ESS on ``[M, N]`` chain traces.

    Explicitly reports ``insufficient_samples_per_chain`` when ``N < 4`` or ``M < 2`` instead
    of fabricating convergence from group means or deduplicated importance weights.
    """
    arr = np.asarray(chains_2d, dtype=np.float64)
    if arr.ndim != 2:
        return None, None, "invalid_trace_shape"
    m_ch, n_st = arr.shape
    if m_ch < 2 or n_st < 4:
        return None, None, "insufficient_samples_per_chain"
    if not np.isfinite(arr).all():
        return None, None, "nonfinite_trace"

    half = n_st // 2
    split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)  # [2M, half]
    ms, ns = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    w_var = float(chain_vars.mean())
    b_var = float(ns * chain_means.var(ddof=1))
    var_hat = ((ns - 1.0) / float(ns)) * w_var + b_var / float(ns)

    if w_var <= 1e-300:
        if b_var <= 1e-300:
            return 1.0, float(m_ch * n_st), "constant_trace"
        return float("inf"), 1.0, "zero_within_chain_variance"

    rhat = float(np.sqrt(max(var_hat, w_var) / w_var))

    # Geyer initial positive sequence ESS across split chains
    centered = split - chain_means[:, None]
    max_lag = min(ns - 1, 64)
    rho_vals: list[float] = []
    for lag in range(1, max_lag + 1):
        cov_l = float(np.mean(np.sum(centered[:, :-lag] * centered[:, lag:], axis=1) / float(ns)))
        # Multi-chain autocorrelation estimator (Vehtari et al. 2021)
        rho_l = 1.0 - (w_var - cov_l) / max(var_hat, 1e-300)
        rho_vals.append(rho_l)
    tau = 1.0
    for k in range(0, len(rho_vals) - 1, 2):
        pair_sum = rho_vals[k] + rho_vals[k + 1]
        if pair_sum <= 0.0:
            break
        tau += 2.0 * pair_sum
    tau = max(tau, 1.0)
    ess = float((ms * ns) / tau)
    return rhat, ess, "ok"


@torch.no_grad()
def _evaluate_candidates_on_panel(
    refiner: ModelSpaceRefinement,
    candidates: dict[str, RefinedWavefunction],
    prior: _DefensiveFermionPrior,
    *,
    c_shift: float,
    n_centers: int,
    n_groups: int,
    seed: int,
    panel_role: str,
    device: torch.device,
    compute_residual: bool = False,
    compute_spin: bool = False,
) -> dict[str, Any]:
    """Evaluate frozen candidates simultaneously on a common defensive panel with group jackknife."""
    t0 = perf_counter()
    per_group = max(16, n_centers // max(n_groups, 1))
    names = list(candidates.keys())
    m = next(iter(candidates.values())).n_roots
    spin_op = SpinSquaredOperator(refiner.space) if compute_spin else None

    # Calibrate per-candidate scale tau_k = E_pi[|X_k|^2 / pi] ~ Z_k on an independent pilot
    x_pil = prior.sample(
        min(512, max(128, per_group)),
        _make_gen(device, _derive_seed(seed, f"{panel_role}_pilot")),
    )
    pi_pil = prior.prob(x_pil).clamp_min(1e-300)
    taus: dict[str, float] = {}
    for k, wf in candidates.items():
        amp = wf.amplitude_matrix(x_pil)
        sq = amp.abs().square().mean(dim=1).to(torch.float64)
        tk = float((sq / pi_pil).mean().item())
        taus[k] = tk if (tk > 0.0 and np.isfinite(tk)) else 1.0

    def _common_density(xq: torch.Tensor) -> torch.Tensor:
        acc = torch.zeros(len(xq), dtype=torch.float64, device=device)
        for k, wf in candidates.items():
            sq = wf.amplitude_matrix(xq).abs().square().mean(dim=1).to(torch.float64)
            acc = acc + sq / taus[k]
        return acc / float(len(candidates))

    # Per-group frozen-column moments [G, m]
    num_e = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
    den_e = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
    hh_c = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
    xha_c = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
    xhb_c = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
    s2_num = {k: np.zeros((n_groups, m), dtype=np.float64) for k in names}
    # Chain-ordered per-step numerator & denominator traces [G, nc_g, n_waves] for real Rhat/ESS
    nc_g = (
        min(max(2, refiner.n_chains), max(2, per_group // 4))
        if per_group >= 8
        else max(1, per_group)
    )
    n_waves_g = per_group // nc_g
    trace_num: dict[str, list[np.ndarray]] = {k: [] for k in names}
    trace_den: dict[str, list[np.ndarray]] = {k: [] for k in names}
    acc_rates: list[float] = []

    for g_idx in range(n_groups):
        uniq_x, counts, s_val, _, _, tr = _sample_defensive_mh(
            prior,
            _common_density,
            n_samples=per_group,
            n_chains=nc_g,
            n_discard=max(64, refiner.n_discard),
            thin=refiner.thin,
            alpha=refiner.alpha,
            gen=_make_gen(device, _derive_seed(seed, f"{panel_role}_sample", g_idx)),
            return_trace=True,
        )
        acc_rates.append(float(tr["accept_rate"]))
        inv_idx = tr["inv"]
        nw_act = int(tr["n_waves"])
        nc_act = int(tr["n_chains"])
        n_full_tr = nw_act * nc_act
        w_uniq = 1.0 / s_val.clamp_min(1e-300)
        w = counts.to(torch.float64) * w_uniq
        act_seed_a = _derive_seed(seed, f"{panel_role}_act_a", g_idx)
        act_seed_b = _derive_seed(seed, f"{panel_role}_act_b", g_idx)

        for k, wf in candidates.items():
            if compute_residual:
                X, HXa, HXb = _evaluate_refined_action_pair(
                    wf,
                    refiner.H,
                    uniq_x,
                    method=refiner.method,
                    threshold=refiner.threshold,
                    n_draws=refiner.n_draws,
                    gen_a=_make_gen(device, act_seed_a),
                    gen_b=_make_gen(device, act_seed_b),
                    chunk_size=refiner.chunk_size,
                )
                HX = 0.5 * (HXa + HXb)
            else:
                X, HX = _evaluate_refined_action(
                    wf,
                    refiner.H,
                    uniq_x,
                    method=refiner.method,
                    threshold=refiner.threshold,
                    n_draws=refiner.n_draws,
                    generator=_make_gen(device, act_seed_a),
                    chunk_size=refiner.chunk_size,
                )
                HXa = HXb = HX

            d_per_u = w_uniq[:, None] * (X.conj() * X).real.to(torch.float64)  # [U, m]
            hx_sh = HX - c_shift * X
            n_per_u = w_uniq[:, None] * (X.conj() * hx_sh).real.to(torch.float64)  # [U, m]
            d_w = counts.to(torch.float64)[:, None] * d_per_u
            n_w = counts.to(torch.float64)[:, None] * n_per_u
            den_e[k][g_idx] = d_w.sum(dim=0).detach().cpu().numpy()
            num_e[k][g_idx] = n_w.sum(dim=0).detach().cpu().numpy()

            if n_full_tr > 0 and nw_act >= 1:
                # Reconstruct [nc_act, nw_act] chain-ordered per-step series via inverse index
                inv_tr = inv_idx[:n_full_tr]
                tr_d = d_per_u.mean(dim=1)[inv_tr].reshape(nw_act, nc_act).T.detach().cpu().numpy()
                tr_n = n_per_u.mean(dim=1)[inv_tr].reshape(nw_act, nc_act).T.detach().cpu().numpy()
                trace_den[k].append(tr_d)
                trace_num[k].append(tr_n)

            if compute_residual:
                # Raw shifted cross-moments for unbiased leave-one-group-out cross-fitted R^2
                ra_sh = HXa - c_shift * X
                rb_sh = HXb - c_shift * X
                hh_c[k][g_idx] = (
                    (w[:, None] * (ra_sh.conj() * rb_sh).real.to(torch.float64))
                    .sum(dim=0)
                    .detach()
                    .cpu()
                    .numpy()
                )
                xha_c[k][g_idx] = (
                    (w[:, None] * (X.conj() * ra_sh).real.to(torch.float64))
                    .sum(dim=0)
                    .detach()
                    .cpu()
                    .numpy()
                )
                xhb_c[k][g_idx] = (
                    (w[:, None] * (X.conj() * rb_sh).real.to(torch.float64))
                    .sum(dim=0)
                    .detach()
                    .cpu()
                    .numpy()
                )

            if spin_op is not None:
                _, S2X = _evaluate_refined_action(
                    wf,
                    spin_op,
                    uniq_x,
                    method="exact",
                    threshold=0.0,
                    n_draws=0,
                    chunk_size=refiner.chunk_size,
                )
                s2_num[k][g_idx] = (
                    (w[:, None] * (X.conj() * S2X).real.to(torch.float64))
                    .sum(dim=0)
                    .detach()
                    .cpu()
                    .numpy()
                )

    # Summarize per-candidate energies, real chain diagnostics, quality gates, & jackknife tables
    fac = (n_groups - 1.0) / float(n_groups)
    cand_out: dict[str, dict[str, Any]] = {}
    jk_E: dict[str, np.ndarray] = {}
    full_E: dict[str, np.ndarray] = {}

    for k in names:
        tot_d = den_e[k].sum(axis=0)
        tot_n = num_e[k].sum(axis=0)
        loo_d = tot_d[None, :] - den_e[k]  # [G, m]
        if not (
            np.all(tot_d > 0)
            and np.all(loo_d > 0)
            and np.isfinite(tot_d).all()
            and np.isfinite(tot_n).all()
        ):
            cand_out[k] = {
                "status": "unresolved",
                "quality_issues": ["nonpositive_or_nonfinite_denominator"],
                "energies_Eh": [float("nan")] * m,
            }
            full_E[k] = np.full(m, np.nan)
            jk_E[k] = np.full((n_groups, m), np.nan)
            continue
        e_full = c_shift + tot_n / tot_d
        jk = c_shift + (tot_n[None, :] - num_e[k]) / loo_d
        full_E[k] = e_full
        jk_E[k] = jk
        se_e = 1000.0 * np.sqrt(fac * np.sum((jk - jk.mean(axis=0, keepdims=True)) ** 2, axis=0))
        max_mass = float(np.max(den_e[k].sum(axis=1) / max(float(tot_d.sum()), 1e-300)))

        # Real chain-level split-Rhat and chain ESS on the energy-ratio influence series
        # u_{c,t} = n_{c,t} - (E_mean - c_shift) * d_{c,t}
        rhat_val: float | None = None
        ess_val: float | None = None
        diag_status = "insufficient_samples_per_chain"
        if trace_num[k] and len(trace_num[k]) == n_groups:
            tr_n_all = np.concatenate(trace_num[k], axis=0)  # [G*nc, nw]
            tr_d_all = np.concatenate(trace_den[k], axis=0)
            delta_mean = float(tot_n.sum() / max(float(tot_d.sum()), 1e-300))
            infl = tr_n_all - delta_mean * tr_d_all
            rhat_val, ess_val, diag_status = _chain_split_rhat_and_ess(infl)

        quality_issues: list[str] = []
        if not (np.isfinite(e_full).all() and np.isfinite(se_e).all()):
            quality_issues.append("nonfinite_energy_or_se")
        if max_mass > refiner.max_group_mass:
            quality_issues.append(f"weight_concentration({max_mass:.3f}>{refiner.max_group_mass})")
        if rhat_val is not None and (not np.isfinite(rhat_val) or rhat_val > refiner.max_rhat):
            quality_issues.append(f"poor_mixing_rhat({rhat_val:.3f}>{refiner.max_rhat})")
        if ess_val is not None and ess_val < refiner.min_ess:
            quality_issues.append(f"low_chain_ess({ess_val:.1f}<{refiner.min_ess})")

        entry: dict[str, Any] = {
            "status": "unresolved" if quality_issues else "ok",
            "quality_issues": quality_issues,
            "energies_Eh": [float(v) for v in e_full],
            "se_mEh": [float(v) for v in se_e],
            "mean_energy_Eh": float(e_full.mean()),
            "max_group_mass": max_mass,
            "ess": ess_val,
            "rhat": rhat_val,
            "chain_diag_status": diag_status,
            "n_waves_per_chain": int(n_waves_g),
            "mean_accept_rate": float(np.mean(acc_rates)) if acc_rates else float("nan"),
        }
        if m > 1:
            j_val = float(e_full[1:].mean())
            jk_j = jk[:, 1:].mean(axis=1)
            entry["excited_centroid_Eh"] = j_val
            entry["excited_centroid_se_mEh"] = float(
                1000.0 * np.sqrt(fac * np.sum((jk_j - jk_j.mean()) ** 2))
            )
        if compute_residual:
            # Strictly out-of-group cross-fitted energy delta_{-g} = (tot_n - n_g)/(tot_d - d_g)
            delta_loo = (tot_n[None, :] - num_e[k]) / loo_d  # [G, m]
            c_num_cf = hh_c[k] - delta_loo * (xha_c[k] + xhb_c[k]) + (delta_loo**2) * den_e[k]
            tot_c = c_num_cf.sum(axis=0)
            r2 = tot_c / tot_d
            jk_r2 = (tot_c[None, :] - c_num_cf) / loo_d
            se_r2 = np.sqrt(fac * np.sum((jk_r2 - jk_r2.mean(axis=0, keepdims=True)) ** 2, axis=0))
            entry["r2_signed_Eh2"] = [float(v) for v in r2]
            entry["r2_se_Eh2"] = [float(v) for v in se_r2]
            entry["r2_definition"] = "cross_fitted_variance_cross_replica"
        if compute_spin:
            tot_s2 = s2_num[k].sum(axis=0)
            s2 = tot_s2 / tot_d
            jk_s2 = (tot_s2[None, :] - s2_num[k]) / loo_d
            se_s2 = np.sqrt(fac * np.sum((jk_s2 - jk_s2.mean(axis=0, keepdims=True)) ** 2, axis=0))
            t95 = float(student_t.ppf(0.95, max(n_groups - 1, 1)))
            entry["s2_mean"] = [float(v) for v in s2]
            entry["s2_se"] = [float(v) for v in se_s2]
            entry["s2_upper"] = [float(max(0.0, v)) for v in (s2 + t95 * se_s2)]
        cand_out[k] = entry

    # Paired differences between all ordered candidate pairs (a - b: positive => b is lower energy!)
    paired: dict[str, dict[str, Any]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if cand_out[a]["status"] != "ok" or cand_out[b]["status"] != "ok":
                paired[f"{a}_minus_{b}"] = {"status": "unresolved"}
                continue
            diff_roots = 1000.0 * (full_E[a] - full_E[b])
            jk_diff = 1000.0 * (jk_E[a] - jk_E[b])
            se_roots = np.sqrt(
                fac * np.sum((jk_diff - jk_diff.mean(axis=0, keepdims=True)) ** 2, axis=0)
            )
            # Primary objective: E0 for single-state, excited centroid J for multi-state
            if m == 1:
                g_main = float(diff_roots[0])
                se_main = float(se_roots[0])
            else:
                g_main = float(diff_roots[1:].mean())
                jk_j = jk_diff[:, 1:].mean(axis=1)
                se_main = float(np.sqrt(fac * np.sum((jk_j - jk_j.mean()) ** 2)))
            # GS drift (positive means b is HIGHER energy than a -> degradation)
            gs_drift = float(-diff_roots[0])
            gs_drift_se = float(se_roots[0])
            paired[f"{a}_minus_{b}"] = {
                "status": "ok",
                "gain_mEh": g_main,
                "se_gain_mEh": se_main,
                "root_gains_mEh": [float(v) for v in diff_roots],
                "root_se_mEh": [float(v) for v in se_roots],
                "gs_drift_mEh": gs_drift,
                "gs_drift_se_mEh": gs_drift_se,
                "groups": n_groups,
            }

    _sync(device)
    return {
        "panel_id": f"{panel_role}_{seed}",
        "n_groups": n_groups,
        "per_group": per_group,
        "candidates": cand_out,
        "paired": paired,
        "seconds": perf_counter() - t0,
    }
