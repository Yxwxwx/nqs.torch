"""Phase 4-Repair unified experiment runner (Sections 1, 2.1, 2.2, 3, and 4).

Strictly isolated from historical logs/nwo_phase4/ and any running Phase 4 jobs.
Writes all deliverables to an explicit new output directory (e.g., logs/nwo_phase4_repair/dev01/):
  - legacy_replay.csv
  - anchor_calibration.json
  - selector_ablation.csv
  - direction.csv
  - first_cycle.csv
  - paired_validation.jsonl
  - timing.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    INWODeployState,
    NWOAnalyticAnchor,
    NWOReference,
    pattern_mean_diagonal,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._inwo import (
    backtrack_inwo_head_step,
    inwo_projected_design_and_force,
    merge_duplicate_rows,
    solve_inwo_linear_step,
)
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import (
    atomic_write_json,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3_repair.born_audit import Independence, chains
from tools.validation.nwo_phase4.audit import audit_inwo_deploy_state, score_against_reference
from tools.validation.nwo_phase4_repair.selector import (
    evaluate_direct_coupling_j,
    exact_b0_ritz,
    load_exact_b0_blocks,
    select_exact_block_balanced,
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_sec1_legacy_replay(m5_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Section 1: Replay & audit historical Phase 4 seed 811 (and 823 if finished)."""
    rows: list[dict[str, Any]] = []
    for seed in (811, 823):
        pj = m5_dir / f"seed_{seed}" / "pair_result.json"
        if not pj.exists():
            rows.append(
                {
                    "seed": seed,
                    "attempt": -1,
                    "status": "unavailable",
                    "cycle_after": -1,
                    "folded_lossless": False,
                    "L_trace_mEh": float("nan"),
                    "N_trace_mEh": float("nan"),
                    "L_exc_mEh": float("nan"),
                    "N_exc_mEh": float("nan"),
                    "cross_panel_bug": False,
                    "root_cause": "seed_not_yet_finished",
                    "reason": "unavailable",
                }
            )
            continue
        data = json.loads(pj.read_text(encoding="utf-8"))
        for c in data["inwo"]["cycles"]:
            folded = bool(c["folded_lossless"])
            L = float(c["L_trace_gain_mEh"])
            N = float(c["N_trace_gain_mEh"])
            rsn = str(c.get("reason", ""))
            # Non-folded cycles in old code subtracted train_ritz(panel A) from phi_old(val)!
            cross_bug = not folded
            if c["status"] == "committed":
                cause = "committed_cycle1_folded" if folded else "committed_cross_panel_noise"
            elif cross_bug and L > 100.0 and N < 0.0:
                cause = "spurious_A_ritz_outlier_cross_panel"
            elif "keep_ratio" in rsn:
                cause = "distill_loss_cross_panel"
            elif L <= 0.0:
                cause = "teacher_no_gain"
            else:
                cause = c["status"]
            rows.append(
                {
                    "seed": seed,
                    "attempt": int(c["attempt"]),
                    "status": c["status"],
                    "cycle_after": int(c["cycle_after"]),
                    "folded_lossless": folded,
                    "L_trace_mEh": round(L, 4),
                    "N_trace_mEh": round(N, 4),
                    "L_exc_mEh": round(float(c["L_exc_gain_mEh"]), 4),
                    "N_exc_mEh": round(float(c["N_exc_gain_mEh"]), 4),
                    "cross_panel_bug": cross_bug,
                    "root_cause": cause,
                    "reason": rsn,
                }
            )
    _write_csv(out_dir / "legacy_replay.csv", rows)
    return rows


def run_sec21_anchor_calibration(
    fe20_dir: Path,
    blocks_npz: Path,
    dmrg_json: Path,
    out_dir: Path,
    *,
    n_replicates: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    """Section 2.1: Zero-training calibration of exact [T, Z^0] across 8 independent B/C reps."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    spec, _, H, ref, anchor, _ = load_case_bundle(fe20_dir, device=dev)
    blocks = load_exact_b0_blocks(blocks_npz, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    dmrg_ref = json.loads(dmrg_json.read_text(encoding="utf-8"))["energies_Eh"]

    st_exact = INWODeployState(
        D_T=torch.tensor(b0["D_T"], dtype=torch.float64, device=dev),
        D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64, device=dev),
        W=None,
        log_scales=torch.zeros(spec.n_roots, dtype=torch.float64, device=dev),
        model=None,
        energies_Eh=torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=dev),
    )

    reps = []
    for rep in range(n_replicates):
        aud = audit_inwo_deploy_state(
            st_exact,
            H,
            ref,
            anchor,
            seed_tag={"case": "Fe20", "stage": "sec21_anchor_cal", "rep": rep},
            device=dev,
            action_method="semistochastic",
            threshold=0.02,
            audit_weak_draws=256,
            b_chains=16,
            b_samples=192,
            b_burn_in=48,
            b_thin=4,
            c_groups=4,
            c_outer=512,
        )
        e_b = np.asarray(aud["B"]["energies_Eh"], dtype=np.float64)
        bias_mEh = (e_b - b0["energies_Eh"]) * 1000.0
        reps.append(
            {
                "rep": rep,
                "energies_Eh": e_b.tolist(),
                "energies_se_mEh": aud["B"]["energies_se_mEh"],
                "bias_vs_exact_mEh": bias_mEh.tolist(),
                "gaps_mEh": aud["B"]["gaps_mEh"],
                "gap_se_mEh": aud["B"]["gap_se_mEh"],
                "max_split_rhat": aud["B"]["max_split_rhat"],
                "min_ess": aud["B"]["min_ess"],
                "c_signed_res2_Eh2": aud["C"]["signed_res2_Eh2"],
                "c_ub_mEh": aud["C"]["upper_bound_res_mEh"],
                "seconds": aud["total_audit_s"],
            }
        )

    all_e = np.asarray([r["energies_Eh"] for r in reps], dtype=np.float64)
    all_gaps = np.asarray([r["gaps_mEh"] for r in reps], dtype=np.float64)
    all_se = np.asarray([r["energies_se_mEh"] for r in reps], dtype=np.float64)
    all_c2 = np.asarray([r["c_signed_res2_Eh2"] for r in reps], dtype=np.float64)
    exact_gaps = (b0["energies_Eh"][1:] - b0["energies_Eh"][0]) * 1000.0

    mean_bias_mEh = (all_e.mean(axis=0) - b0["energies_Eh"]) * 1000.0
    rep_sd_mEh = all_e.std(axis=0, ddof=1) * 1000.0
    mean_gap_bias_mEh = all_gaps.mean(axis=0) - exact_gaps
    gap_rep_sd_mEh = all_gaps.std(axis=0, ddof=1)

    cal = {
        "schema": "inwo.phase4_repair.anchor_calibration.v1",
        "n_replicates": n_replicates,
        "exact_anchor_energies_Eh": b0["energies_Eh"].tolist(),
        "exact_anchor_gaps_mEh": exact_gaps.tolist(),
        "dmrg_energies_Eh": dmrg_ref[: spec.n_roots],
        "mean_B_energies_Eh": all_e.mean(axis=0).tolist(),
        "mean_bias_vs_exact_mEh": mean_bias_mEh.tolist(),
        "se_of_mean_bias_mEh": (rep_sd_mEh / np.sqrt(n_replicates)).tolist(),
        "replicate_sd_mEh": rep_sd_mEh.tolist(),
        "mean_reported_jackknife_se_mEh": all_se.mean(axis=0).tolist(),
        "mean_gap_bias_vs_exact_mEh": mean_gap_bias_mEh.tolist(),
        "gap_replicate_sd_mEh": gap_rep_sd_mEh.tolist(),
        "mean_C_signed_res2_Eh2": all_c2.mean(axis=0).tolist(),
        "sd_C_signed_res2_Eh2": all_c2.std(axis=0, ddof=1).tolist(),
        "replicates": reps,
    }
    atomic_write_json(out_dir / "anchor_calibration.json", cal)
    return cal


def _calibrate_model_scales(
    model: torch.nn.Module, ref: NWOReference, anchor: NWOAnalyticAnchor, device: torch.device
) -> torch.Tensor:
    """Calibrate per-head log scales on anchor support so ||F_j||_2 ~= 0.05."""
    anc_keys = anchor.keys.cpu()
    # Deterministic subsample of 1024 anchor rows for fast scale calibration
    step = max(1, len(anc_keys) // 1024)
    sub_keys = anc_keys[::step][:1024]
    rows = ref.space.index.unrank(sub_keys).to(device)
    with torch.no_grad():
        lp = model(rows).real.to(torch.float64)
        m = lp.shape[1]
        # Scale by anchor support size ratio so L2 norm on anchor support ~= 0.05
        w_row = float(len(anc_keys)) / float(len(sub_keys))
        log_w = math.log(w_row)
        scales = torch.zeros(m, dtype=torch.float64, device=device)
        for j in range(m):
            fj = lp[torch.isfinite(lp[:, j]), j]
            if len(fj) > 0:
                log_norm = 0.5 * torch.logsumexp(2.0 * fj + log_w, dim=0)
                scales[j] = log_norm - math.log(0.05)
    return scales


def run_sec22_and_sec3_diagnostics(
    fe20_dir: Path,
    blocks_npz: Path,
    dmrg_json: Path,
    m5_dir: Path,
    out_dir: Path,
    *,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Section 2.2 (fixed-F selector ablation) & Section 3 (direct coupling J = R_0^H F)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    spec, _, H, ref, anchor, _ = load_case_bundle(fe20_dir, device=dev)
    blocks = load_exact_b0_blocks(blocks_npz, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    dmrg_ref = json.loads(dmrg_json.read_text(encoding="utf-8"))["energies_Eh"]

    # Collect fixed models to inspect: zero, random init (seed 811), historical 811 (and 823 if available).
    cases: list[tuple[str, torch.nn.Module | None, torch.Tensor]] = [
        ("zero_F", None, torch.zeros(spec.n_roots, dtype=torch.float64, device=dev)),
    ]
    rand_m = build_case_spin_heads(H.space, spec, seed=811, width=92, sets=4, device=dev)
    rand_sc = _calibrate_model_scales(rand_m, ref, anchor, dev)
    cases.append(("random_init_811", rand_m, rand_sc))

    for seed in (811, 823):
        dep = m5_dir / f"seed_{seed}" / "inwo_deploy.pt"
        if dep.exists():
            ck = torch.load(dep, map_location="cpu", weights_only=False)
            if ck.get("model_state_dict") is not None:
                m_hist = build_case_spin_heads(
                    H.space, spec, seed=seed, width=92, sets=4, device=dev
                )
                m_hist.load_state_dict(
                    {
                        k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                        for k, v in ck["model_state_dict"].items()
                    }
                )
                m_hist.eval()
                cases.append((f"hist_deploy_{seed}", m_hist, ck["log_scales"].to(dev)))

    dir_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []

    for label, mod, sc in cases:
        # Section 3: Direct coupling J = R_0^H F (ZERO HF!)
        dj = evaluate_direct_coupling_j(
            mod,
            sc,
            H,
            ref,
            anchor,
            blocks,
            seed_tag={"case": "Fe20", "stage": "sec3_dir", "label": label},
            device=dev,
            n_chains=16,
            n_samples=128,
        )
        dir_rows.append(
            {
                "label": label,
                "effective_rank": dj["effective_rank"],
                "stable_rank": round(dj["stable_rank"], 4),
                "sv_max": round(dj["whitened_sv"][0], 6) if dj["whitened_sv"] else 0.0,
                "whitened_sv": json.dumps([round(v, 6) for v in dj["whitened_sv"]]),
                "per_root_coupling": json.dumps([round(v, 6) for v in dj["per_root_coupling"]]),
                "excited_cluster_coupling": round(dj["excited_cluster_coupling"], 6),
                "seconds": round(dj["seconds"], 2),
            }
        )

        # Section 2.2: Exact-block balanced selector (full 48-dim AND 9-dim SDS) + independent B audit
        sel = select_exact_block_balanced(
            mod,
            sc,
            H,
            ref,
            anchor,
            blocks,
            seed_tag={"case": "Fe20", "stage": "sec22_sel", "label": label},
            device=dev,
            n_chains=16,
            n_samples=128,
            weak_draws=128,
        )
        for sub_name, st_key in (("full48", "deploy_state_full48"), ("sds9", "deploy_state_sds9")):
            st = sel[st_key]
            aud = audit_inwo_deploy_state(
                st,
                H,
                ref,
                anchor,
                seed_tag={"case": "Fe20", "stage": "sec22_B", "label": f"{label}_{sub_name}"},
                device=dev,
                action_method="semistochastic",
                threshold=0.02,
                audit_weak_draws=256,
                b_chains=16,
                b_samples=192,
                b_burn_in=48,
                b_thin=4,
                c_groups=4,
                c_outer=512,
            )
            e_b = aud["B"]["energies_Eh"]
            exact_exc = 0.5 * (b0["energies_Eh"][1] + b0["energies_Eh"][2])
            new_exc = 0.5 * (e_b[1] + e_b[2])
            g_exc_mEh = 1000.0 * (exact_exc - new_exc)
            gs_drift_mEh = 1000.0 * (e_b[0] - b0["energies_Eh"][0])
            jg = score_against_reference(e_b, dmrg_ref)
            sel_rows.append(
                {
                    "label": label,
                    "subspace": sub_name,
                    "neural_rank": sel["neural_rank"],
                    "half_min_cos2": round(float(sel.get("half_split_min_cos2", 1.0)), 5),
                    "half_exc_cos2": round(float(sel.get("half_split_exc_cos2", 1.0)), 5),
                    "A_E0_Eh": round(sel[f"{sub_name}_energies_Eh"][0], 5),
                    "B_E0_Eh": round(e_b[0], 5),
                    "B_E1_Eh": round(e_b[1], 5),
                    "B_E2_Eh": round(e_b[2], 5),
                    "B_max_gap_se_mEh": round(aud["B"]["max_gap_se_mEh"], 2),
                    "G_exc_vs_exact_anchor_mEh": round(g_exc_mEh, 2),
                    "gs_drift_vs_exact_anchor_mEh": round(gs_drift_mEh, 2),
                    "C_max_ub_mEh": round(aud["C"]["max_upper_bound_res_mEh"], 1),
                    "dmrg_d_root_mEh": round(jg["d_root_mEh"], 1),
                    "dmrg_d_gap_mEh": round(jg["d_gap_mEh"], 1),
                    "sel_seconds": round(sel["seconds"], 2),
                    "audit_seconds": round(aud["total_audit_s"], 2),
                }
            )

    _write_csv(out_dir / "direction.csv", dir_rows)
    _write_csv(out_dir / "selector_ablation.csv", sel_rows)
    return dir_rows, sel_rows


def run_sec4_fe20_cycle1_nested(
    fe20_dir: Path,
    blocks_npz: Path,
    dmrg_json: Path,
    out_dir: Path,
    *,
    seeds: tuple[int, ...] = (811, 823),
    checkpoints: tuple[int, ...] = (0, 4, 8, 16, 32, 64),
    sampling_modes: tuple[str, ...] = ("guided_mh_same", "guided_mh_nested2"),
    pool_refresh_every: int = 4,
    wall_cap_s: float = 1100.0,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Section 4: Fe20 Cycle-1 fixed-source nested trajectory from EXACT [T, Z^0] (NO distillation).

    Keeps exact [T, Z^0] and R_0 fixed throughout. Refreshes the wavefunction-guided MC training
    pool every ``pool_refresh_every`` micro-steps to prevent memorizing a single static pool.
    Evaluates direct coupling J = R_0^H F on every nested checkpoint and runs exact-block balanced
    A + independent B/C audit on promising checkpoints (and final checkpoint).
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    spec, _, H, ref, anchor, _ = load_case_bundle(fe20_dir, device=dev)
    blocks = load_exact_b0_blocks(blocks_npz, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    dmrg_ref = json.loads(dmrg_json.read_text(encoding="utf-8"))["energies_Eh"]

    D_T = torch.tensor(b0["D_T"], dtype=torch.float64, device=dev)
    D_Z = torch.tensor(b0["D_Z"], dtype=torch.float64, device=dev)
    E_0 = torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=dev)
    exact_exc = 0.5 * (b0["energies_Eh"][1] + b0["energies_Eh"][2])
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=dev)

    # Exact anchor state for guiding the full-support MH training pool!
    def _anchor_amp(x: torch.Tensor) -> torch.Tensor:
        return (
            ref.lookup_T(x).to(torch.float64) @ D_T
            + anchor.lookup(ref.space, x).to(torch.float64) @ D_Z
        )

    prop_train = Independence(ref, anchor, amplitudes=_anchor_amp, chunk=1024)
    core_rows = ref.space.index.unrank(ref.core_keys.cpu()).to(dev)

    fc_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    pv_log_path = out_dir / "paired_validation.jsonl"
    pv_fh = pv_log_path.open("a", encoding="utf-8")

    try:
        for mode in sampling_modes:
            ratio = 2 if mode == "guided_mh_nested2" else 1
            b_h = 512
            b_j = b_h * ratio
            for seed in seeds:
                if mode != sampling_modes[0] and seed != seeds[0]:
                    # Compare sampling modes on seed 811 first to respect budget!
                    continue
                t_run0 = perf_counter()
                model = build_case_spin_heads(
                    H.space, spec, seed=seed, width=92, sets=4, device=dev
                )
                log_scales = _calibrate_model_scales(model, ref, anchor, dev)
                heads = list(model.states)
                layouts = [RealParameterLayout(h) for h in heads]

                max_step = max(checkpoints)
                step_done = 0
                t_sample_tot = 0.0
                t_source_tot = 0.0
                t_jac_tot = 0.0

                # Pool cache refreshed every `pool_refresh_every` micro-steps
                x_pool = w_pool = B0_pool = h_src_pool = M_pool = outside_mask = source_mult = None

                def _refresh_pool(pool_id: int) -> None:
                    nonlocal x_pool, w_pool, B0_pool, h_src_pool, M_pool, outside_mask, source_mult
                    nonlocal t_sample_tot, t_source_tot
                    ts0 = perf_counter()
                    gen_p = torch.Generator(device=dev).manual_seed(
                        stream_seed({"case": "Fe20", "mode": mode, "seed": seed, "pool": pool_id})
                    )
                    # Draw b_j outer centers from full-support anchor-guided MH + exact core rows!
                    n_c = 16
                    n_s = max(16, b_j // n_c)
                    rows_mh, _, _ = chains(
                        _anchor_amp,
                        prop_train,
                        count=n_c,
                        burn=32,
                        samples=n_s,
                        thin=2,
                        generator=gen_p,
                    )
                    outer_x = rows_mh.reshape(-1, rows_mh.shape[-1])
                    is_c = ref.is_core_mask(outer_x)
                    outer_x = outer_x[~is_c]
                    with torch.no_grad():
                        g_out = _anchor_amp(outer_x).square().sum(dim=-1).clamp_min(1e-300)
                        w_out = 1.0 / (float(max(1, len(outer_x))) * g_out)
                        # Normalize outer weights by exact S_ZZ diagonal!
                        z_out = anchor.lookup(ref.space, outer_x).to(torch.float64)
                        szz_diag = torch.tensor(
                            np.diag(blocks["S_ZZ"]), dtype=torch.float64, device=dev
                        )
                        anc_f = float(
                            (
                                (w_out[:, None] * z_out.square()).sum(dim=0)
                                / szz_diag.clamp_min(1e-30)
                            )
                            .mean()
                            .item()
                        )
                        w_out = w_out / max(anc_f, 1e-12)
                    x_all = torch.cat((core_rows, outer_x), dim=0)
                    w_all = torch.cat(
                        (torch.ones(len(core_rows), dtype=torch.float64, device=dev), w_out), dim=0
                    )
                    x_pool, w_pool, _ = merge_duplicate_rows(x_all, w_all)
                    outside_mask = ~ref.is_core_mask(x_pool)
                    t_sample_tot += perf_counter() - ts0

                    ta0 = perf_counter()
                    with torch.no_grad():
                        T_p = ref.lookup_T(x_pool).to(torch.float64)
                        HT_p = ref.lookup_HT(x_pool).to(torch.float64)
                        Z_p = anchor.lookup(ref.space, x_pool).to(torch.float64)
                        B0_pool = torch.cat((T_p, Z_p), dim=1)
                        X0_p = T_p @ D_T + Z_p @ D_Z

                        if ratio > 1:
                            ext_idx = outside_mask.nonzero(as_tuple=False).reshape(-1)
                            sub_g = torch.Generator(device="cpu").manual_seed(
                                stream_seed(
                                    {"case": "Fe20", "mode": mode, "seed": seed, "sub": pool_id}
                                )
                            )
                            picks = torch.randint(0, len(ext_idx), (b_h,), generator=sub_g)
                            cnts = torch.bincount(picks, minlength=len(ext_idx)).to(
                                device=dev, dtype=torch.float64
                            )
                            source_mult = torch.ones(len(x_pool), dtype=torch.float64, device=dev)
                            source_mult[ext_idx] = (float(len(ext_idx)) / float(b_h)) * cnts
                            act_idx = (source_mult > 0).nonzero(as_tuple=False).reshape(-1)
                            HZ_act, _ = anchor_cache.evaluate(
                                H, anchor.keys, anchor.values, x_pool[act_idx], chunk_size=256
                            )
                            HZ_p = torch.zeros(
                                (len(x_pool), spec.n_roots), dtype=torch.float64, device=dev
                            )
                            HZ_p[act_idx] = HZ_act.to(torch.float64)
                        else:
                            source_mult = None
                            HZ_p, _ = anchor_cache.evaluate(
                                H, anchor.keys, anchor.values, x_pool, chunk_size=256
                            )
                            HZ_p = HZ_p.to(torch.float64)

                        HX0_p = HT_p @ D_T + HZ_p @ D_Z
                        h_src_pool = HX0_p - X0_p * E_0[None, :]
                        diag_bar = pattern_mean_diagonal(H, x_pool).to(dev)
                        # Cluster-mean preconditioner for near-degenerate (1, 2) excited cluster!
                        eps_pre = E_0.clone()
                        eps_pre[1:] = E_0[1:].mean()
                        M_pool = (diag_bar[:, None] - eps_pre[None, :]).clamp_min(0.05)
                    t_source_tot += perf_counter() - ta0

                def _record_checkpoint(step_k: int, *, do_full_audit: bool) -> None:
                    wall_so_far = perf_counter() - t_run0
                    dj = evaluate_direct_coupling_j(
                        model,
                        log_scales,
                        H,
                        ref,
                        anchor,
                        blocks,
                        seed_tag={"case": "Fe20", "mode": mode, "seed": seed, "step": step_k},
                        device=dev,
                        n_chains=16,
                        n_samples=128,
                    )
                    rec: dict[str, Any] = {
                        "mode": mode,
                        "seed": seed,
                        "micro_step": step_k,
                        "train_wall_s": round(wall_so_far, 2),
                        "coupling_eff_rank": dj["effective_rank"],
                        "coupling_sv_max": round(dj["whitened_sv"][0], 6)
                        if dj["whitened_sv"]
                        else 0.0,
                        "coupling_exc": round(dj["excited_cluster_coupling"], 6),
                        "per_root_coupling": json.dumps(
                            [round(v, 5) for v in dj["per_root_coupling"]]
                        ),
                    }
                    if do_full_audit:
                        sel = select_exact_block_balanced(
                            model,
                            log_scales,
                            H,
                            ref,
                            anchor,
                            blocks,
                            seed_tag={"case": "Fe20", "mode": mode, "seed": seed, "step": step_k},
                            device=dev,
                            n_chains=16,
                            n_samples=128,
                            weak_draws=128,
                        )
                        st48 = sel["deploy_state_full48"]
                        aud = audit_inwo_deploy_state(
                            st48,
                            H,
                            ref,
                            anchor,
                            seed_tag={"case": "Fe20", "mode": mode, "seed": seed, "step": step_k},
                            device=dev,
                            action_method="semistochastic",
                            threshold=0.02,
                            audit_weak_draws=256,
                            b_chains=16,
                            b_samples=192,
                            b_burn_in=48,
                            b_thin=4,
                            c_groups=4,
                            c_outer=512,
                        )
                        e_b = aud["B"]["energies_Eh"]
                        e_se = aud["B"]["energies_se_mEh"]
                        new_exc = 0.5 * (e_b[1] + e_b[2])
                        g_exc = 1000.0 * (exact_exc - new_exc)
                        exc_se = float(aud["B"]["exc_mean_se_mEh"])
                        gs_drift = 1000.0 * (e_b[0] - b0["energies_Eh"][0])
                        jg = score_against_reference(e_b, dmrg_ref)
                        rec.update(
                            {
                                "A_E0_Eh": round(sel["full48_energies_Eh"][0], 5),
                                "A_E1_Eh": round(sel["full48_energies_Eh"][1], 5),
                                "A_E2_Eh": round(sel["full48_energies_Eh"][2], 5),
                                "A_half_min_cos2": round(float(sel["half_split_min_cos2"]), 5),
                                "A_half_exc_cos2": round(float(sel["half_split_exc_cos2"]), 5),
                                "B_E0_Eh": round(e_b[0], 5),
                                "B_E1_Eh": round(e_b[1], 5),
                                "B_E2_Eh": round(e_b[2], 5),
                                "B_max_gap_se_mEh": round(aud["B"]["max_gap_se_mEh"], 2),
                                "B_rhat": round(aud["B"]["max_split_rhat"], 3),
                                "B_ess": round(aud["B"]["min_ess"], 1),
                                "G_exc_mEh": round(g_exc, 2),
                                "G_exc_lcb95_mEh": round(g_exc - 1.6448536 * exc_se, 2),
                                "G_exc_per_gpu_s": round(g_exc / max(wall_so_far, 1.0), 5),
                                "gs_drift_mEh": round(gs_drift, 2),
                                "gs_drift_ucb95_mEh": round(gs_drift + 1.6448536 * e_se[0], 2),
                                "C_signed_res2": json.dumps(
                                    [round(v, 4) for v in aud["C"]["signed_res2_Eh2"]]
                                ),
                                "C_max_ub_mEh": round(aud["C"]["max_upper_bound_res_mEh"], 1),
                                "dmrg_d_root_mEh": round(jg["d_root_mEh"], 1),
                                "dmrg_d_gap_mEh": round(jg["d_gap_mEh"], 1),
                            }
                        )
                        # Save standalone deployable checkpoint at audited steps
                        ck_dir = out_dir / "checkpoints" / f"{mode}_s{seed}_step{step_k:03d}.pt"
                        ck_dir.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "schema": "nqs.inwo.deploy.v1",
                                "deploy_only": True,
                                "n_roots": spec.n_roots,
                                "D_T": st48.D_T.detach().cpu(),
                                "D_Z": st48.D_Z.detach().cpu(),
                                "W": st48.W.detach().cpu() if st48.W is not None else None,
                                "log_scales": st48.log_scales.detach().cpu(),
                                "energies_Eh": torch.tensor(e_b, dtype=torch.float64),
                                "model_state_dict": {
                                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                                    for k, v in model.state_dict().items()
                                },
                                "model_digest": model_parameter_digest(model),
                            },
                            ck_dir,
                        )
                        pv_fh.write(json.dumps(rec) + "\n")
                        pv_fh.flush()
                    fc_rows.append(rec)

                # Step 0 check
                if 0 in checkpoints:
                    _record_checkpoint(0, do_full_audit=False)

                for step_k in range(1, max_step + 1):
                    if (perf_counter() - t_run0) >= wall_cap_s:
                        break
                    if (step_k - 1) % pool_refresh_every == 0 or x_pool is None:
                        _refresh_pool((step_k - 1) // pool_refresh_every)

                    tj0 = perf_counter()
                    for i, (head, lay) in enumerate(zip(heads, layouts, strict=True)):
                        sys = inwo_projected_design_and_force(
                            head,
                            x_pool,
                            B0_pool,
                            h_src_pool[:, i],
                            M_pool[:, i],
                            w_pool,
                            outside_mask,
                            log_scales[i],
                            lay,
                            source_multiplier=source_mult,
                            chunk_size=128,
                        )
                        ridge = max(1e-12, 1e-3 * sys.trace_gram / max(1, sys.n_params))
                        sol = solve_inwo_linear_step(
                            sys.A_real, sys.g_real, ridge=ridge, y_same_panel=sys.y_same_panel
                        )
                        d = sol.step
                        backtrack_inwo_head_step(
                            head,
                            lay,
                            sys,
                            d,
                            x_pool,
                            h_src_pool[:, i],
                            M_pool[:, i],
                            w_pool,
                            outside_mask,
                            log_scales[i],
                            source_multiplier=source_mult,
                            base_lr=1.0,
                            max_param_step=0.4,
                            max_amp_change=0.4,
                            backtrack_factors=(1.0, 0.5, 0.25, 0.125),
                            armijo_c1=1e-4,
                            use_backtracking=True,
                            chunk_size=128,
                        )
                    t_jac_tot += perf_counter() - tj0
                    step_done = step_k

                    if step_k in checkpoints:
                        # Audit at 16, 32, and final step (64) to keep budget tight!
                        _record_checkpoint(step_k, do_full_audit=(step_k in (16, 32, 64)))

                timing_rows.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "steps_completed": step_done,
                        "sample_s": round(t_sample_tot, 2),
                        "source_action_s": round(t_source_tot, 2),
                        "jacobian_minsr_s": round(t_jac_tot, 2),
                        "total_train_s": round(perf_counter() - t_run0, 2),
                    }
                )
    finally:
        pv_fh.close()

    _write_csv(out_dir / "first_cycle.csv", fc_rows)
    _write_csv(out_dir / "timing.csv", timing_rows)
    return fc_rows, timing_rows


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 4-Repair unified experiment runner")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fe20-dir", type=Path, default=Path("runs/nwo_phase3/Fe20"))
    p.add_argument(
        "--blocks-npz",
        type=Path,
        default=Path("logs/nwo_phase3_repair/fe20_dev01/b_sds731_0500/blocks.npz"),
    )
    p.add_argument(
        "--dmrg-json", type=Path, default=Path("logs/nwo_phase3/dmrg_ref/fe2s2_su2_dmrg.json")
    )
    p.add_argument("--m5-dir", type=Path, default=Path("logs/nwo_phase4/m5_fe20_dev"))
    p.add_argument("--stage", type=str, default="all", choices=("all", "cal", "cycle1", "new3"))
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "cal"):
        run_sec1_legacy_replay(args.m5_dir, args.out_dir)
        run_sec21_anchor_calibration(
            args.fe20_dir, args.blocks_npz, args.dmrg_json, args.out_dir, device=args.device
        )
        run_sec22_and_sec3_diagnostics(
            args.fe20_dir,
            args.blocks_npz,
            args.dmrg_json,
            args.m5_dir,
            args.out_dir,
            device=args.device,
        )
    if args.stage in ("all", "cycle1"):
        run_sec4_fe20_cycle1_nested(
            args.fe20_dir,
            args.blocks_npz,
            args.dmrg_json,
            args.out_dir,
            seeds=(811, 823),
            checkpoints=(0, 4, 8, 16, 32, 64),
            sampling_modes=("guided_mh_same", "guided_mh_nested2"),
            device=args.device,
        )
    if args.stage == "new3":
        run_sec4_fe20_cycle1_nested(
            args.fe20_dir,
            args.blocks_npz,
            args.dmrg_json,
            args.out_dir / "new3_seeds",
            seeds=(853, 863, 877),
            checkpoints=(0, 16, 32, 64),
            sampling_modes=("guided_mh_same",),
            device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
