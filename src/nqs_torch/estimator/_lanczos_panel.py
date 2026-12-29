"""Independent Lanczos panels with rank-normalized and folded chain diagnostics."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t
from torch import nn

from ._defensive import (
    _DefensiveFermionPrior,
    _derive_seed,
    _make_gen,
    _sample_defensive_mh,
)
from ._lanczos_state import _eval_single_amp

if TYPE_CHECKING:
    from ._lanczos import OneStepLanczos


def _split_rhat_and_ess_1d(arr: np.ndarray) -> tuple[float, float]:
    """Compute split-Rhat and Geyer IPS ESS on a 2D ``[M, N]`` array (``M >= 2, N >= 4``)."""
    m_ch, n_st = arr.shape
    half = n_st // 2
    split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)
    ms, ns = split.shape
    means = split.mean(axis=1)
    vars_ = split.var(axis=1, ddof=1)
    w_var = float(vars_.mean())
    b_var = float(ns * means.var(ddof=1))
    var_hat = ((ns - 1.0) / float(ns)) * w_var + b_var / float(ns)
    if w_var <= 1e-300:
        if b_var <= 1e-300:
            return 1.0, float(m_ch * n_st)
        return float("inf"), 1.0
    rhat = float(np.sqrt(max(var_hat, w_var) / w_var))

    centered = split - means[:, None]
    max_lag = min(ns - 1, 64)
    rho_vals: list[float] = []
    for lag in range(1, max_lag + 1):
        cov_l = float(np.mean(np.sum(centered[:, :-lag] * centered[:, lag:], axis=1) / float(ns)))
        rho_vals.append(1.0 - (w_var - cov_l) / max(var_hat, 1e-300))
    tau = 1.0
    for k in range(0, len(rho_vals) - 1, 2):
        pair = rho_vals[k] + rho_vals[k + 1]
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    tau = max(tau, 1.0)
    ess = float((ms * ns) / tau)
    return rhat, ess


def _rank_folded_split_rhat_ess(
    chains_2d: np.ndarray, *, accept_rate: float | None = None
) -> dict[str, Any]:
    """Vehtari et al. (2019) rank-normalized & folded split-Rhat plus bulk/tail ESS.

    Distinguishes true constant traces (e.g. exact eigenstate with active chain moves) from
    frozen chains (``accept_rate <= 0``), which fail certification.
    """
    arr = np.asarray(chains_2d, dtype=np.float64)
    if arr.ndim != 2:
        return {"status": "invalid_shape", "rhat": None, "bulk_ess": None, "tail_ess": None}
    m_ch, n_st = arr.shape
    if m_ch < 2 or n_st < 4:
        return {
            "status": "insufficient_samples_per_chain",
            "rhat": None,
            "bulk_ess": None,
            "tail_ess": None,
        }
    if not np.isfinite(arr).all():
        return {"status": "nonfinite_trace", "rhat": None, "bulk_ess": None, "tail_ess": None}

    if accept_rate is not None and accept_rate <= 0.0:
        return {
            "status": "frozen_chain",
            "rhat": float("inf"),
            "rhat_raw": float("inf"),
            "bulk_ess": 0.0,
            "tail_ess": 0.0,
        }

    # Check exact constant trace
    if float(np.max(arr) - np.min(arr)) <= 1e-300:
        return {
            "status": "constant_trace",
            "rhat": 1.0,
            "rhat_raw": 1.0,
            "bulk_ess": float(m_ch * n_st),
            "tail_ess": float(m_ch * n_st),
        }

    rhat_raw, ess_raw = _split_rhat_and_ess_1d(arr)

    def _rank_norm(x2d: np.ndarray) -> np.ndarray:
        flat = x2d.ravel()
        ranks = rankdata(flat, method="average")
        u = (ranks - 0.375) / (len(flat) + 0.25)
        return norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12)).reshape(x2d.shape)

    z_bulk = _rank_norm(arr)
    rhat_rank, bulk_ess = _split_rhat_and_ess_1d(z_bulk)

    folded = np.abs(arr - np.median(arr))
    z_fold = _rank_norm(folded)
    rhat_fold, _ = _split_rhat_and_ess_1d(z_fold)

    q05, q95 = float(np.quantile(arr, 0.05)), float(np.quantile(arr, 0.95))
    _, ess_q05 = _split_rhat_and_ess_1d((arr <= q05).astype(np.float64))
    _, ess_q95 = _split_rhat_and_ess_1d((arr <= q95).astype(np.float64))
    tail_ess = float(min(ess_q05, ess_q95))

    return {
        "status": "ok",
        "rhat": float(max(rhat_rank, rhat_fold)),
        "rhat_rank": float(rhat_rank),
        "rhat_folded": float(rhat_fold),
        "rhat_raw": float(rhat_raw),
        "ess_raw": float(ess_raw),
        "bulk_ess": float(bulk_ess),
        "tail_ess": float(tail_ess),
    }


@torch.no_grad()
def _evaluate_moments_on_panel(
    solver: OneStepLanczos,
    frozen_f: nn.Module,
    prior: _DefensiveFermionPrior,
    *,
    c_shift: float,
    tau: float,
    n_centers: int,
    n_groups: int,
    seed: int,
    panel_role: str,
    device: torch.device,
    u_cand: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate 4 moments on ``n_groups`` independent defensive-MH chain groups with real chain diagnostics."""
    t0 = perf_counter()
    per_group = max(16, n_centers // max(n_groups, 1))
    nc_g = (
        min(max(2, solver.n_chains), max(2, per_group // 4))
        if per_group >= 8
        else max(1, per_group)
    )

    def _density(xq: torch.Tensor) -> torch.Tensor:
        amp = _eval_single_amp(frozen_f, xq)
        return amp.abs().square().to(torch.float64) / tau

    g_moments = np.zeros((n_groups, 4), dtype=np.float64)
    tr_m_list: list[np.ndarray] = []  # each [nc_act, nw_act, 4]
    acc_rates: list[float] = []
    op_stats_tot: dict[str, int] = {}

    for g_idx in range(n_groups):
        uniq_x, counts, s_val, _, _, tr = _sample_defensive_mh(
            prior,
            _density,
            n_samples=per_group,
            n_chains=nc_g,
            n_discard=solver.n_discard,
            thin=solver.thin,
            alpha=solver.alpha,
            gen=_make_gen(device, _derive_seed(seed, f"{panel_role}_mh", g_idx)),
            return_trace=True,
        )
        acc_rates.append(float(tr["accept_rate"]))
        inv_idx = tr["inv"]
        nw_act = int(tr["n_waves"])
        nc_act = int(tr["n_chains"])
        n_full = nw_act * nc_act
        w_u = 1.0 / s_val.clamp_min(1e-300)

        if solver.method == "exact":
            v_u, st = solver._row_moments_exact(frozen_f, uniq_x, c_shift)
        else:
            # Independent streams per group (never share noise across groups!)
            v_u, st = solver._row_moments_semistochastic(
                frozen_f,
                uniq_x,
                c_shift,
                gen_pair=_make_gen(device, _derive_seed(seed, f"{panel_role}_pair", g_idx)),
                gen_outer=_make_gen(device, _derive_seed(seed, f"{panel_role}_outer", g_idx)),
                gen_endpoint=_make_gen(device, _derive_seed(seed, f"{panel_role}_ep", g_idx)),
            )
        for k_s, v_s in st.items():
            op_stats_tot[k_s] = op_stats_tot.get(k_s, 0) + int(v_s)

        # Weighted per-unique-row moments [U, 4]
        wm_u = w_u[:, None] * v_u
        g_moments[g_idx] = (
            (counts.to(torch.float64)[:, None] * wm_u).sum(dim=0).detach().cpu().numpy()
        )

        if n_full > 0 and nw_act >= 1:
            inv_tr = inv_idx[:n_full]
            # [nc_act, nw_act, 4]
            tr_4 = wm_u[inv_tr].reshape(nw_act, nc_act, 4).permute(1, 0, 2).detach().cpu().numpy()
            tr_m_list.append(tr_4)

    tot_m = g_moments.sum(axis=0)
    loo_m = tot_m[None, :] - g_moments  # [G, 4]
    fac = (n_groups - 1.0) / float(n_groups)
    mean_acc = float(np.mean(acc_rates)) if acc_rates else 0.0

    out: dict[str, Any] = {
        "panel_id": f"{panel_role}_{seed}",
        "n_groups": n_groups,
        "per_group": per_group,
        "group_moments": g_moments.tolist(),
        "total_moments": tot_m.tolist(),
        "mean_accept_rate": mean_acc,
        "op_stats": op_stats_tot,
    }

    if not (np.isfinite(tot_m).all() and tot_m[0] > 0.0 and np.all(loo_m[:, 0] > 0.0)):
        out["status"] = "unresolved"
        out["quality_issues"] = ["nonpositive_or_nonfinite_bare_norm"]
        out["seconds"] = perf_counter() - t0
        return out

    e_bare = float(c_shift + tot_m[1] / tot_m[0])
    jk_bare = c_shift + loo_m[:, 1] / loo_m[:, 0]
    se_bare = float(1000.0 * np.sqrt(fac * np.sum((jk_bare - jk_bare.mean()) ** 2)))
    max_mass_bare = float(np.max(g_moments[:, 0] / max(tot_m[0], 1e-300)))

    # Chain diagnostics on bare energy influence series: (m1 - (E_bare-c)*m0) / mean(m0)
    tr_all = np.concatenate(tr_m_list, axis=0) if len(tr_m_list) == n_groups else None
    bare_diag = {
        "status": "insufficient_samples_per_chain",
        "rhat": None,
        "bulk_ess": None,
        "tail_ess": None,
    }
    if tr_all is not None:
        d_bar = max(float(tr_all[:, :, 0].mean()), 1e-300)
        infl_bare = (tr_all[:, :, 1] - (e_bare - c_shift) * tr_all[:, :, 0]) / d_bar
        bare_diag = _rank_folded_split_rhat_ess(infl_bare, accept_rate=mean_acc)

    issues: list[str] = []
    if max_mass_bare > solver.max_group_mass:
        issues.append(f"bare_weight_concentration({max_mass_bare:.3f}>{solver.max_group_mass})")
    if bare_diag["status"] == "frozen_chain":
        issues.append("frozen_chain")
    if bare_diag["rhat"] is not None and (
        not np.isfinite(bare_diag["rhat"]) or bare_diag["rhat"] > solver.max_rhat
    ):
        issues.append(f"bare_rhat({bare_diag['rhat']:.3f}>{solver.max_rhat})")
    if bare_diag["bulk_ess"] is not None and bare_diag["bulk_ess"] < solver.min_bulk_ess:
        issues.append(f"bare_bulk_ess({bare_diag['bulk_ess']:.1f}<{solver.min_bulk_ess})")
    if bare_diag["tail_ess"] is not None and bare_diag["tail_ess"] < solver.min_tail_ess:
        issues.append(f"bare_tail_ess({bare_diag['tail_ess']:.1f}<{solver.min_tail_ess})")

    out["bare"] = {
        "energy_Eh": e_bare,
        "se_mEh": se_bare,
        "max_group_mass": max_mass_bare,
        "chain_diag": bare_diag,
    }

    if u_cand is not None:
        u = np.asarray(u_cand, dtype=np.float64).reshape(2)

        # D_u = u^T S u = u0^2 m0 + 2 u0 u1 m1 + u1^2 m2
        # N_u = u^T K_c u = u0^2 m1 + 2 u0 u1 m2 + u1^2 m3
        def _nd(m_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            du = (
                (u[0] ** 2) * m_arr[..., 0]
                + 2.0 * u[0] * u[1] * m_arr[..., 1]
                + (u[1] ** 2) * m_arr[..., 2]
            )
            nu = (
                (u[0] ** 2) * m_arr[..., 1]
                + 2.0 * u[0] * u[1] * m_arr[..., 2]
                + (u[1] ** 2) * m_arr[..., 3]
            )
            return nu, du

        nu_tot, du_tot = _nd(tot_m)
        nu_g, du_g = _nd(g_moments)
        nu_loo, du_loo = _nd(loo_m)
        if not (
            np.isfinite(nu_tot) and np.isfinite(du_tot) and du_tot > 0.0 and np.all(du_loo > 0.0)
        ):
            issues.append("nonpositive_or_nonfinite_candidate_norm")
            out["candidate"] = {"status": "unresolved"}
            out["paired"] = {"status": "unresolved"}
        else:
            e_cand = float(c_shift + nu_tot / du_tot)
            jk_cand = c_shift + nu_loo / du_loo
            se_cand = float(1000.0 * np.sqrt(fac * np.sum((jk_cand - jk_cand.mean()) ** 2)))
            max_mass_cand = float(np.max(np.abs(du_g) / max(float(du_tot), 1e-300)))
            # Stable paired gain G = (m1 * D_u - m0 * N_u) / (m0 * D_u)
            gain_mEh = float(1000.0 * (tot_m[1] * du_tot - tot_m[0] * nu_tot) / (tot_m[0] * du_tot))
            jk_gain = (
                1000.0 * (loo_m[:, 1] * du_loo - loo_m[:, 0] * nu_loo) / (loo_m[:, 0] * du_loo)
            )
            se_gain = float(np.sqrt(fac * np.sum((jk_gain - jk_gain.mean()) ** 2)))

            cand_diag = {
                "status": "insufficient_samples_per_chain",
                "rhat": None,
                "bulk_ess": None,
                "tail_ess": None,
            }
            gain_diag = {
                "status": "insufficient_samples_per_chain",
                "rhat": None,
                "bulk_ess": None,
                "tail_ess": None,
            }
            if tr_all is not None:
                tr_nu, tr_du = _nd(tr_all)
                du_bar = max(float(tr_du.mean()), 1e-300)
                infl_cand = (tr_nu - (e_cand - c_shift) * tr_du) / du_bar
                cand_diag = _rank_folded_split_rhat_ess(infl_cand, accept_rate=mean_acc)
                d_bar = max(float(tr_all[:, :, 0].mean()), 1e-300)
                infl_bare = (tr_all[:, :, 1] - (e_bare - c_shift) * tr_all[:, :, 0]) / d_bar
                gain_diag = _rank_folded_split_rhat_ess(infl_bare - infl_cand, accept_rate=mean_acc)

            if max_mass_cand > solver.max_group_mass:
                issues.append(
                    f"cand_weight_concentration({max_mass_cand:.3f}>{solver.max_group_mass})"
                )
            for label_d, d_obj in (("cand", cand_diag), ("gain", gain_diag)):
                if d_obj["rhat"] is not None and (
                    not np.isfinite(d_obj["rhat"]) or d_obj["rhat"] > solver.max_rhat
                ):
                    issues.append(f"{label_d}_rhat({d_obj['rhat']:.3f}>{solver.max_rhat})")
                if d_obj["bulk_ess"] is not None and d_obj["bulk_ess"] < solver.min_bulk_ess:
                    issues.append(
                        f"{label_d}_bulk_ess({d_obj['bulk_ess']:.1f}<{solver.min_bulk_ess})"
                    )
                if d_obj["tail_ess"] is not None and d_obj["tail_ess"] < solver.min_tail_ess:
                    issues.append(
                        f"{label_d}_tail_ess({d_obj['tail_ess']:.1f}<{solver.min_tail_ess})"
                    )

            t95_2s = float(student_t.ppf(0.975, max(n_groups - 1, 1)))
            out["candidate"] = {
                "status": "ok" if not issues else "unresolved",
                "energy_Eh": e_cand,
                "se_mEh": se_cand,
                "max_group_mass": max_mass_cand,
                "chain_diag": cand_diag,
            }
            out["paired"] = {
                "status": "ok" if not issues else "unresolved",
                "gain_mEh": gain_mEh,
                "se_gain_mEh": se_gain,
                "ci95_mEh": [gain_mEh - t95_2s * se_gain, gain_mEh + t95_2s * se_gain],
                "chain_diag": gain_diag,
                "groups": n_groups,
            }

    out["quality_issues"] = issues
    out["status"] = "unresolved" if issues else "ok"
    out["seconds"] = perf_counter() - t0
    return out
