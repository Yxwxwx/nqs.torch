"""Unified Phase 4-Repair II experiment & verification CLI.

Subcommands:
  - ``verify``: CPU small-system verification (W9 exact/MC/CV calibration + W23 non-enumerative smoke).
  - ``frozen``: Fe20 Section 3.4 frozen decision experiment (orig deploy + raw2048 vs balanced2048
    with 2 independent A reps, balanced8192 reference, common-V selection loss, direct coupling J
    raw vs balanced, and B/C zero-training anchor + paired CV calibration).
  - ``force``: Fe20 Section 4 support & force diagnostics (old anchor-only MH vs full-support
    fixed-quota vs ExcitationRankMeasure on step 0 and 811/step16; independent large eval pool
    force cosine, 1-step loss, ESS, outside-anchor mass, and old dual-clip violation count).
  - ``cycle1``: Fe20 Section 6 Cycle-1 single-factor short training (811 ablation: old_anchor_mh vs
    full_support_fixed_clip vs full_support_backtrack, then 823 confirmation; checkpoints 0..64,
    full CUDA-synchronized timing, peak alloc/reserved memory).
  - ``audit``: Independent locked B/C + paired CV audit on specified deployable checkpoints.
  - ``judge``: Offline isolated DMRG judge (reads locked audit JSONs + DMRG reference ONLY).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    INWODeployState,
    NWOAnalyticAnchor,
    NWOReference,
    draw_fixed_quota_full_support_panel,
    evaluate_inwo_state,
    pattern_mean_diagonal,
    physical_subspace_angles,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._inwo import (
    backtrack_inwo_head_step,
    compute_dual_clip_step,
    evaluate_inwo_projected_loss,
    inwo_projected_design_and_force,
    merge_duplicate_rows,
    solve_inwo_linear_step,
)
from nqs_torch.local_energy import AnchorActionCache
from nqs_torch.sampler._stratified import ExcitationRankMeasure
from tools.validation.nwo_phase0.common import (
    atomic_write_json,
    file_sha256,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3_repair.born_audit import Independence, chains
from tools.validation.nwo_phase4.audit import score_against_reference
from tools.validation.nwo_phase4_repair.run_repair import _calibrate_model_scales
from tools.validation.nwo_phase4_repair.selector import exact_b0_ritz, load_exact_b0_blocks
from tools.validation.nwo_phase4_repair_ii.auditor import (
    audit_full_repair_ii,
    evaluate_paired_anchor_control_variate,
)
from tools.validation.nwo_phase4_repair_ii.selector import (
    assemble_and_solve_from_moments,
    compute_exact_sparse_couplings_and_scales,
    evaluate_common_v_selection_loss,
    evaluate_direct_coupling_j_balanced,
    sample_exterior_moments_mh,
    select_repair_ii,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _gpu_mem_mb(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**2)),
        float(torch.cuda.max_memory_reserved(device) / (1024.0**2)),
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


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _write_manifest(
    out_dir: Path,
    *,
    stage: str,
    fe20_dir: Path,
    blocks_npz: Path,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = {
        "schema": "nwo.phase4_repair_ii.manifest.v1",
        "stage": stage,
        "git_head": _git_head(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fe20_dir": str(fe20_dir),
        "blocks_npz": str(blocks_npz),
        "blocks_npz_sha256": file_sha256(blocks_npz) if blocks_npz.exists() else "missing",
        "fe20_manifest_sha256": file_sha256(fe20_dir / "manifest.json")
        if (fe20_dir / "manifest.json").exists()
        else "missing",
        **(extra or {}),
    }
    atomic_write_json(out_dir / "manifest.json", m)
    return m


def _make_anchor_state(b0: dict[str, Any], n_roots: int, device: torch.device) -> INWODeployState:
    return INWODeployState(
        D_T=torch.tensor(b0["D_T"], dtype=torch.float64, device=device),
        D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64, device=device),
        W=None,
        log_scales=torch.zeros(n_roots, dtype=torch.float64, device=device),
        model=None,
        energies_Eh=torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=device),
        cycle=0,
        commit_version=0,
    )


def _load_deploy_ckpt(
    ck_path: Path,
    H: Any,
    spec: Any,
    device: torch.device,
) -> tuple[INWODeployState, torch.nn.Module | None, torch.Tensor, dict[str, Any]]:
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    mod = None
    ls = ck["log_scales"].to(device=device, dtype=torch.float64)
    if ck.get("model_state_dict") is not None:
        mod = build_case_spin_heads(H.space, spec, seed=0, width=92, sets=4, device=device)
        mod.load_state_dict(
            {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in ck["model_state_dict"].items()
            }
        )
        mod.eval()
    st = INWODeployState(
        D_T=ck["D_T"].to(device=device, dtype=torch.float64),
        D_Z=ck["D_Z"].to(device=device, dtype=torch.float64),
        W=ck["W"].to(device=device, dtype=torch.float64) if ck.get("W") is not None else None,
        log_scales=ls,
        model=mod,
        energies_Eh=ck["energies_Eh"].to(device=device, dtype=torch.float64)
        if ck.get("energies_Eh") is not None
        else None,
    )
    return st, mod, ls, ck


def cmd_verify(args: argparse.Namespace) -> int:
    """CPU small-system verification: W9 CV calibration + W23 non-enumerative smoke."""
    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.allow_existing:
        raise FileExistsError(f"Refusing to overwrite existing out_dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")

    # 1. W9 exact-anchor paired control-variate self-calibration
    spec, _, H, ref, anchor, _ = load_case_bundle(args.w9_dir, device=dev)
    idx = ref.space.index
    rows = idx.unrank(torch.arange(idx.dimension))
    T = ref.lookup_T(rows).double()
    Z = anchor.lookup(ref.space, rows).double()
    from nqs_torch.local_energy._one_hop import OneHop

    basis = torch.cat((T, Z), dim=1)
    hb_parts = []
    for r in rows.split(512):
        hop = OneHop.build(H, r, torch.ones(len(r), dtype=torch.float64))
        _, mhx = hop.apply(basis[idx.rank(hop.states)], 0.0)
        hb_parts.append(-mhx)
    HB = torch.cat(hb_parts, dim=0)
    K_all = (basis.T @ HB).numpy()
    p = T.shape[1]
    blocks_w9 = {
        "A": K_all[:p, :p],
        "K_TZ": K_all[:p, p:],
        "S_ZZ": (Z.T @ Z).numpy(),
        "K_ZZ": K_all[p:, p:],
    }
    b0_w9 = exact_b0_ritz(blocks_w9, spec.n_roots)
    st_anc = _make_anchor_state(b0_w9, spec.n_roots, dev)

    # Self-paired CV check on exact anchor: E_cv must equal E_0 exactly (0 bias, 0 SE)!
    cv_self = evaluate_paired_anchor_control_variate(
        st_anc,
        st_anc,
        b0_w9["energies_Eh"],
        H,
        ref,
        anchor,
        seed_tag={"case": "W9", "stage": "verify_cv_self"},
        device=dev,
        action_method="exact",
        b_chains=8,
        b_samples=64,
        b_burn_in=16,
        b_thin=2,
        c_groups=4,
        c_outer=128,
    )
    max_self_err = float(
        np.max(np.abs(np.asarray(cv_self["B_cv"]["energies_cv_Eh"]) - b0_w9["energies_Eh"]))
    )

    # 2. W23 non-enumerative smoke (no full-sector array, semistochastic action, reload check)
    w23_res: dict[str, Any] = {"status": "unavailable"}
    if args.w23_dir.exists():
        spec23, _, H23, ref23, anc23, blk23 = load_case_bundle(args.w23_dir, device=dev)
        gen23 = torch.Generator(device="cpu").manual_seed(2026)
        x23, w23, d23 = draw_fixed_quota_full_support_panel(
            ref23, anc23, 128, gen23, dev, anchor_fraction=0.80, return_diagnostics=True
        )
        m23 = build_case_spin_heads(H23.space, spec23, seed=7, width=16, sets=2, device=dev)
        ls23 = _calibrate_model_scales(m23, ref23, anc23, dev)
        st23 = INWODeployState(
            D_T=blk23.U.to(torch.float64),
            D_Z=torch.zeros((spec23.n_roots, spec23.n_roots), dtype=torch.float64),
            W=torch.eye(spec23.n_roots, dtype=torch.float64) * 0.1,
            log_scales=ls23,
            model=m23,
        )
        amp_before = evaluate_inwo_state(st23, ref23, anc23, x23[:32])
        ck_p = out_dir / "w23_smoke_deploy.pt"
        torch.save(
            {
                "D_T": st23.D_T,
                "D_Z": st23.D_Z,
                "W": st23.W,
                "log_scales": st23.log_scales,
                "model_state_dict": m23.state_dict(),
            },
            ck_p,
        )
        ck_l = torch.load(ck_p, map_location="cpu", weights_only=False)
        m23_l = build_case_spin_heads(H23.space, spec23, seed=99, width=16, sets=2, device=dev)
        m23_l.load_state_dict(ck_l["model_state_dict"])
        m23_l.eval()
        st23_l = INWODeployState(
            D_T=ck_l["D_T"],
            D_Z=ck_l["D_Z"],
            W=ck_l["W"],
            log_scales=ck_l["log_scales"],
            model=m23_l,
        )
        amp_after = evaluate_inwo_state(st23_l, ref23, anc23, x23[:32])
        reload_err = float((amp_before - amp_after).abs().max().item())
        w23_res = {
            "status": "ok" if reload_err < 1e-13 else "fail",
            "dimension": int(ref23.space.index.dimension),
            "panel_diag": d23,
            "reload_max_abs_err": reload_err,
            "model_digest": model_parameter_digest(m23_l),
        }

    summary = {
        "schema": "nwo.phase4_repair_ii.verify.v1",
        "w9_cv_self_max_err_Eh": max_self_err,
        "w9_cv_self_ok": bool(max_self_err < 1e-12),
        "w23_smoke": w23_res,
    }
    atomic_write_json(out_dir / "verify_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_frozen(args: argparse.Namespace) -> int:
    """Section 3.4 Fe20 frozen decision experiment: raw2048 vs balanced2048 vs balanced8192 + J + B/C."""
    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.allow_existing:
        raise FileExistsError(f"Refusing to overwrite existing out_dir: {out_dir}")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _write_manifest(out_dir, stage="frozen", fe20_dir=args.fe20_dir, blocks_npz=args.blocks_npz)

    spec, _, H, ref, anchor, _ = load_case_bundle(args.fe20_dir, device=dev)
    blocks = load_exact_b0_blocks(args.blocks_npz, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    st_anchor = _make_anchor_state(b0, spec.n_roots, dev)
    exact_e0 = b0["energies_Eh"]

    # Build inventory of frozen models per Section 1.5
    items: list[tuple[str, torch.nn.Module | None, torch.Tensor, INWODeployState | None]] = [
        ("zero_F", None, torch.zeros(spec.n_roots, dtype=torch.float64, device=dev), st_anchor),
    ]
    rand_m = build_case_spin_heads(H.space, spec, seed=811, width=92, sets=4, device=dev)
    n_params_total = sum(p.numel() for p in rand_m.parameters())
    rand_sc = _calibrate_model_scales(rand_m, ref, anchor, dev)
    items.append(("random_init_811", rand_m, rand_sc, None))

    ckpt_specs = [
        ("r1_same_s811_step016", args.r1_ckpt_dir / "guided_mh_same_s811_step016.pt"),
        ("r1_same_s823_step032", args.r1_ckpt_dir / "guided_mh_same_s823_step032.pt"),
        ("r1_nested2_s811_step064", args.r1_ckpt_dir / "guided_mh_nested2_s811_step064.pt"),
        ("m5_deploy_811", args.m5_dir / "seed_811" / "inwo_deploy.pt"),
        ("m5_deploy_823", args.m5_dir / "seed_823" / "inwo_deploy.pt"),
    ]
    for label, path in ckpt_specs:
        if path.exists():
            st_orig, mod, ls, _ = _load_deploy_ckpt(path, H, spec, dev)
            items.append((label, mod, ls, st_orig))
        else:
            print(f"[WARN] missing checkpoint {label}: {path}")

    sel_rows: list[dict[str, Any]] = []
    dir_rows: list[dict[str, Any]] = []
    orig_rows: list[dict[str, Any]] = []

    for label, mod, ls, st_orig in items:
        if args.only_labels and label not in args.only_labels:
            continue
        print(f"=== Frozen evaluation: {label} (params={n_params_total}) ===", flush=True)
        # 1. Exact sparse couplings + column scales (once per frozen model)
        sp = compute_exact_sparse_couplings_and_scales(
            mod,
            ls,
            ref,
            anchor,
            blocks,
            pilot_seed_tag={"case": "Fe20", "stage": "frozen", "label": label},
            chunk_size=2048,
        )

        # 2. Direct coupling J: BOTH raw and balanced guides (ZERO HF!)
        for gmode in ("raw", "balanced"):
            dj = evaluate_direct_coupling_j_balanced(
                mod,
                ls,
                H,
                ref,
                anchor,
                blocks,
                guide_mode=gmode,
                sparse_info=sp,
                seed_tag={"case": "Fe20", "stage": "frozen_J", "label": label},
                device=dev,
                n_chains=16,
                n_samples=128,
            )
            dir_rows.append(
                {
                    "label": label,
                    "guide_mode": gmode,
                    "effective_rank": dj["effective_rank"],
                    "stable_rank": round(dj["stable_rank"], 4),
                    "sv_max": round(dj["whitened_sv"][0], 6) if dj["whitened_sv"] else 0.0,
                    "excited_cluster_coupling": round(dj["excited_cluster_coupling"], 6),
                    "r0_spectral_norm_Eh": round(dj.get("r0_spectral_norm_Eh", 0.0), 6),
                    "r0_exc_frob_norm_Eh": round(dj.get("r0_exc_frob_norm_Eh", 0.0), 6),
                    "bound_satisfied": dj.get("bound_satisfied", True),
                    "r_support_norms": json.dumps(
                        [round(float(v), 6) for v in sp["r_support_norms"]]
                    ),
                    "seconds": round(dj["seconds"], 2),
                }
            )

        # 3. Original deployed coefficients check (unchanged coeffs) with raw + paired CV audit
        if st_orig is not None:
            aud_o = audit_full_repair_ii(
                st_orig,
                st_anchor,
                exact_e0,
                H,
                ref,
                anchor,
                seed_tag={"case": "Fe20", "stage": "frozen_orig", "label": label},
                device=dev,
                b_chains=16,
                b_samples=192,
                c_groups=4,
                c_outer=512,
            )
            rb = aud_o["raw"]["B"]
            pb = aud_o["paired"]["B_cv"]
            pc = aud_o["paired"]["C_paired"]
            g_exc_raw = 1000.0 * (float(exact_e0[1:].mean()) - float(rb["exc_mean_Eh"]))
            orig_rows.append(
                {
                    "label": label,
                    "B_raw_E0_Eh": round(rb["energies_Eh"][0], 6),
                    "B_raw_E1_Eh": round(rb["energies_Eh"][1], 6),
                    "B_raw_E2_Eh": round(rb["energies_Eh"][2], 6),
                    "G_exc_raw_mEh": round(g_exc_raw, 3),
                    "G_exc_raw_se_mEh": round(rb["exc_mean_se_mEh"], 3),
                    "d0_raw_mEh": round(1000.0 * (rb["energies_Eh"][0] - exact_e0[0]), 3),
                    "d0_raw_se_mEh": round(rb["energies_se_mEh"][0], 3),
                    "G_exc_cv_mEh": round(pb["G_exc_cv_mEh"], 3),
                    "G_exc_cv_se_mEh": round(pb["G_exc_cv_se_mEh"], 3),
                    "G_exc_cv_lcb95_mEh": round(pb["G_exc_cv_lcb95_mEh"], 3),
                    "d0_cv_mEh": round(pb["d0_cv_mEh"], 3),
                    "d0_cv_se_mEh": round(pb["d0_cv_se_mEh"], 3),
                    "d0_cv_ucb95_mEh": round(pb["d0_cv_ucb95_mEh"], 3),
                    "B_max_gap_se_mEh": round(rb["max_gap_se_mEh"], 3),
                    "B_max_rhat": round(rb["max_split_rhat"], 4),
                    "B_min_gap_ess": round(rb["min_gap_ess"], 1),
                    "C_block_diff_Eh2": round(pc["block_diff_res2_Eh2"], 6),
                    "C_block_diff_ucb95_Eh2": round(pc["block_diff_res2_ucb95_Eh2"], 6),
                }
            )

        if mod is None:
            continue

        # 4. Section 3.4 Selector ablation: raw2048 vs balanced2048 (2 independent A reps each)
        #    evaluated against an independent balanced8192 reference on a common independent V panel!
        v_mh = sample_exterior_moments_mh(
            mod,
            ls,
            H,
            ref,
            anchor,
            blocks,
            sp,
            guide_mode="balanced",
            seed_tag={"case": "Fe20", "stage": "frozen_common_V", "label": label},
            device=dev,
            n_chains=16,
            n_samples=256,  # 4096 balanced centers for common V
            burn_in=48,
            thin=4,
            weak_draws=128,
        )
        try:
            v_sol = assemble_and_solve_from_moments(
                blocks,
                sp["S_ZF"],
                sp["K_TF"],
                sp["L_Z"],
                v_mh["raw_S"].mean(axis=0),
                v_mh["raw_K_centered"].mean(axis=0),
                v_mh["center_Eh"],
            )
            S_V = v_sol["S_full"]
        except ValueError:
            S_V = None

        # Independent balanced reference (8192 centers = 16 chains x 512 samples)
        ref_sel = select_repair_ii(
            mod,
            ls,
            H,
            ref,
            anchor,
            blocks,
            guide_mode="balanced",
            sparse_info=sp,
            seed_tag={"case": "Fe20", "stage": "frozen_ref8192", "label": label},
            device=dev,
            n_chains=16,
            n_samples=512,
            burn_in=48,
            thin=4,
            weak_draws=128,
        )

        for gmode, n_s_per_chain in (("raw", 128), ("balanced", 128)):
            reps = []
            for rep in range(2):
                s_rep = select_repair_ii(
                    mod,
                    ls,
                    H,
                    ref,
                    anchor,
                    blocks,
                    guide_mode=gmode,
                    sparse_info=sp,
                    seed_tag={
                        "case": "Fe20",
                        "stage": f"frozen_A_{gmode}",
                        "label": label,
                        "rep": rep,
                    },
                    device=dev,
                    n_chains=16,
                    n_samples=n_s_per_chain,
                    burn_in=48,
                    thin=4,
                    weak_draws=128,
                )
                reps.append(s_rep)

            # Independent A vs A' angles on third common metric S_V (slice-then-whiten!)
            if S_V is not None and reps[0]["status"] == "ok" and reps[1]["status"] == "ok":
                try:
                    ang48_ind = physical_subspace_angles(
                        reps[0]["full48_C_orth"], reps[1]["full48_C_orth"], S_V, spec.n_roots
                    )
                except Exception:
                    ang48_ind = {"gs": float("nan"), "exc": float("nan"), "all": float("nan")}
                try:
                    ang9_ind = physical_subspace_angles(
                        reps[0]["sds9_C_orth"], reps[1]["sds9_C_orth"], S_V, spec.n_roots
                    )
                except Exception:
                    ang9_ind = {"gs": float("nan"), "exc": float("nan"), "all": float("nan")}
            else:
                ang48_ind = {"gs": float("nan"), "exc": float("nan"), "all": float("nan")}
                ang9_ind = {"gs": float("nan"), "exc": float("nan"), "all": float("nan")}

            for rep_idx, s_rep in enumerate(reps):
                for sub_name, c_key, ref_c_key, ang_d in (
                    ("full48", "full48_C_orth", "full48_C_orth", ang48_ind),
                    ("sds9", "sds9_C_orth", "sds9_C_orth", ang9_ind),
                ):
                    if S_V is not None and s_rep["status"] == "ok" and ref_sel["status"] == "ok":
                        v_loss = evaluate_common_v_selection_loss(
                            s_rep[c_key], ref_sel[ref_c_key], blocks, sp, v_mh
                        )
                    else:
                        v_loss = {"status": "unresolved"}
                    sel_rows.append(
                        {
                            "label": label,
                            "guide_mode": gmode,
                            "draws": 16 * n_s_per_chain,
                            "rep": rep_idx,
                            "subspace": sub_name,
                            "status": s_rep["status"]
                            if sub_name == "full48"
                            else s_rep["status_sds9"],
                            "neural_rank": s_rep["neural_rank"],
                            "indep_gs_cos2": round(ang_d["gs"], 6),
                            "indep_exc_cos2": round(ang_d["exc"], 6),
                            "indep_all_cos2": round(ang_d["all"], 6),
                            "half_exc_cos2": round(
                                s_rep["half_split_exc_cos2"]
                                if sub_name == "full48"
                                else s_rep["half_split_sds9_exc_cos2"],
                                6,
                            ),
                            "guard_gap_mEh": round(s_rep[f"{sub_name}_guard_gap_mEh"], 3),
                            "trace_loss_mEh": round(v_loss.get("trace_loss_mEh", float("nan")), 3),
                            "trace_loss_se_mEh": round(
                                v_loss.get("trace_loss_se_mEh", float("nan")), 3
                            ),
                            "trace_loss_ucb95_mEh": round(
                                v_loss.get("trace_loss_ucb95_mEh", float("nan")), 3
                            ),
                            "net_exc_gain_V_mEh": round(
                                v_loss.get("net_exc_gain_vs_anchor_mEh", float("nan")), 3
                            ),
                            "ref_net_exc_gain_V_mEh": round(
                                v_loss.get("ref_net_exc_gain_vs_anchor_mEh", float("nan")), 3
                            ),
                            "gs_drift_V_mEh": round(
                                v_loss.get("gs_drift_vs_anchor_mEh", float("nan")), 3
                            ),
                            "cond": round(
                                s_rep["cond_full48"]
                                if sub_name == "full48"
                                else s_rep["cond_sds9"],
                                2,
                            ),
                            "local_acc": round(s_rep["local_accept_rate"], 4),
                            "global_acc": round(s_rep["global_accept_rate"], 4),
                            "sel_s": round(s_rep["seconds"], 2),
                        }
                    )

        _write_csv(out_dir / "direction.csv", dir_rows)
        _write_csv(out_dir / "selector_ablation.csv", sel_rows)
        _write_csv(out_dir / "original_deploy_check.csv", orig_rows)

    alloc_mb, res_mb = _gpu_mem_mb(dev)
    atomic_write_json(
        out_dir / "frozen_summary.json",
        {
            "n_params_total": n_params_total,
            "exact_anchor_Eh": exact_e0.tolist(),
            "peak_alloc_mb": round(alloc_mb, 1),
            "peak_reserved_mb": round(res_mb, 1),
            "n_selector_rows": len(sel_rows),
            "n_direction_rows": len(dir_rows),
        },
    )
    return 0


def _draw_training_pool(
    mode: str,
    *,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    D_T: torch.Tensor,
    D_Z: torch.Tensor,
    core_rows: torch.Tensor,
    b_j: int,
    gen_cpu: torch.Generator,
    gen_dev: torch.Generator,
    device: torch.device,
    prop_anchor: Independence,
    ex_measure: ExcitationRankMeasure | None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Draw a training pool under ``old_anchor_mh``, ``full_support_quota``, or ``excitation_rank``."""
    if mode == "old_anchor_mh":

        def _anchor_amp(x: torch.Tensor) -> torch.Tensor:
            return (
                ref.lookup_T(x).to(torch.float64) @ D_T
                + anchor.lookup(ref.space, x).to(torch.float64) @ D_Z
            )

        n_c = 16
        n_s = max(16, b_j // n_c)
        rows_mh, _, _ = chains(
            _anchor_amp,
            prop_anchor,
            count=n_c,
            burn=32,
            samples=n_s,
            thin=2,
            generator=gen_dev,
        )
        outer_x = rows_mh.reshape(-1, rows_mh.shape[-1])
        is_c = ref.is_core_mask(outer_x)
        outer_x = outer_x[~is_c]
        with torch.no_grad():
            g_out = _anchor_amp(outer_x).square().sum(dim=-1).clamp_min(1e-300)
            w_out = 1.0 / (float(max(1, len(outer_x))) * g_out)
            z_out = anchor.lookup(ref.space, outer_x).to(torch.float64)
            szz_diag = torch.tensor(np.diag(blocks["S_ZZ"]), dtype=torch.float64, device=device)
            anc_f = float(
                ((w_out[:, None] * z_out.square()).sum(dim=0) / szz_diag.clamp_min(1e-30))
                .mean()
                .item()
            )
            w_out = w_out / max(anc_f, 1e-12)
        x_all = torch.cat((core_rows, outer_x), dim=0)
        w_all = torch.cat(
            (torch.ones(len(core_rows), dtype=torch.float64, device=device), w_out), dim=0
        )
        x_p, w_p, _ = merge_duplicate_rows(x_all, w_all)
        diag = {
            "mode": mode,
            "n_unique_total": int(len(x_p)),
            "n_unique_outer": int(len(x_p) - len(core_rows)),
            "max_weight": float(w_p.max().item()),
        }
        return x_p, w_p, diag

    if mode == "full_support_quota":
        x_p, w_p, diag = draw_fixed_quota_full_support_panel(
            ref, anchor, b_j, gen_cpu, device, anchor_fraction=0.80, return_diagnostics=True
        )
        diag["mode"] = mode
        return x_p, w_p, diag

    if mode == "excitation_rank":
        assert ex_measure is not None
        seed_int = int(torch.randint(0, (1 << 31) - 1, (1,), generator=gen_cpu).item())
        batch = ex_measure.draw(ref.space, seed_int, device=device)
        fin = torch.isfinite(batch.log_measure)
        x_raw = batch.configurations[fin]
        w_raw = (-batch.log_measure[fin]).exp().to(dtype=torch.float64)
        x_p, w_p, _ = merge_duplicate_rows(x_raw, w_raw)
        diag = {
            "mode": mode,
            "n_unique_total": int(len(x_p)),
            "n_unique_outer": int((~ref.is_core_mask(x_p)).sum().item()),
            "max_weight": float(w_p.max().item()),
        }
        return x_p, w_p, diag

    raise ValueError(f"Unsupported pool mode: {mode!r}")


def _build_ex_measure(
    ref: NWOReference, anchor: NWOAnalyticAnchor, b_j: int
) -> ExcitationRankMeasure:
    core_rows = ref.space.index.unrank(ref.core_keys.cpu())
    # Use the lowest-index core determinant (RHF det0) as reference row for excitation rank
    rhf_row = tuple(int(v) for v in core_rows[0].tolist())
    return ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=b_j,
        core_rows=core_rows,
        include_core=True,
        rank_start=0,
        uniform_floor=0.20,
        zero_core_in_random_ranks=True,
    )


def cmd_force(args: argparse.Namespace) -> int:
    """Section 4 Fe20 support & force diagnostics (old anchor MH vs full-support quota vs ex-rank)."""
    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.allow_existing:
        raise FileExistsError(f"Refusing to overwrite existing out_dir: {out_dir}")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _write_manifest(out_dir, stage="force", fe20_dir=args.fe20_dir, blocks_npz=args.blocks_npz)

    spec, _, H, ref, anchor, _ = load_case_bundle(args.fe20_dir, device=dev)
    blocks = load_exact_b0_blocks(args.blocks_npz, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    D_T = torch.tensor(b0["D_T"], dtype=torch.float64, device=dev)
    D_Z = torch.tensor(b0["D_Z"], dtype=torch.float64, device=dev)
    E_0 = torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=dev)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=dev)
    core_rows = ref.space.index.unrank(ref.core_keys.cpu()).to(dev)

    def _anchor_amp(x: torch.Tensor) -> torch.Tensor:
        return (
            ref.lookup_T(x).to(torch.float64) @ D_T
            + anchor.lookup(ref.space, x).to(torch.float64) @ D_Z
        )

    prop_anchor = Independence(ref, anchor, amplitudes=_anchor_amp, chunk=1024)
    ex_measure = _build_ex_measure(ref, anchor, 512)

    # Large independent full-support evaluation pool (b_eval = 2048) for measuring A_eval d cosine & 1-step loss!
    gen_ev = torch.Generator(device="cpu").manual_seed(
        stream_seed({"case": "Fe20", "role": "force_eval_pool"})
    )
    x_ev, w_ev, ev_diag = draw_fixed_quota_full_support_panel(
        ref, anchor, 2048, gen_ev, dev, anchor_fraction=0.80, return_diagnostics=True
    )
    out_ev = ~ref.is_core_mask(x_ev)
    with torch.no_grad():
        T_ev = ref.lookup_T(x_ev).to(torch.float64)
        HT_ev = ref.lookup_HT(x_ev).to(torch.float64)
        Z_ev = anchor.lookup(ref.space, x_ev).to(torch.float64)
        HZ_ev, _ = anchor_cache.evaluate(H, anchor.keys, anchor.values, x_ev, chunk_size=256)
        B0_ev = torch.cat((T_ev, Z_ev), dim=1)
        h_ev = (HT_ev @ D_T + HZ_ev.to(torch.float64) @ D_Z) - (T_ev @ D_T + Z_ev @ D_Z) * E_0[
            None, :
        ]
        eps_pre = E_0.clone()
        eps_pre[1:] = E_0[1:].mean()
        M_ev = (pattern_mean_diagonal(H, x_ev).to(dev)[:, None] - eps_pre[None, :]).clamp_min(0.05)

    # Check step 0 (random_init_811) and 811/step16
    models_to_check: list[tuple[str, torch.nn.Module, torch.Tensor]] = []
    m0 = build_case_spin_heads(H.space, spec, seed=811, width=92, sets=4, device=dev)
    sc0 = _calibrate_model_scales(m0, ref, anchor, dev)
    models_to_check.append(("step0_init_811", m0, sc0))
    ck16 = args.r1_ckpt_dir / "guided_mh_same_s811_step016.pt"
    if ck16.exists():
        _, m16, sc16, _ = _load_deploy_ckpt(ck16, H, spec, dev)
        if m16 is not None:
            models_to_check.append(("r1_same_s811_step016", m16, sc16))

    rows_out: list[dict[str, Any]] = []
    for m_label, mod, ls in models_to_check:
        heads = list(mod.states)
        layouts = [RealParameterLayout(h) for h in heads]
        # Reference system on large eval pool (also yields fixed per-head absolute ridge!)
        ev_sys_list = []
        ev_d_list = []
        fixed_ridges = []
        for i, (head, lay) in enumerate(zip(heads, layouts, strict=True)):
            sys_ev = inwo_projected_design_and_force(
                head, x_ev, B0_ev, h_ev[:, i], M_ev[:, i], w_ev, out_ev, ls[i], lay, chunk_size=128
            )
            lam_i = max(1e-12, 1e-3 * sys_ev.trace_gram / max(1, sys_ev.n_params))
            sol_ev = solve_inwo_linear_step(
                sys_ev.A_real, sys_ev.g_real, ridge=lam_i, y_same_panel=sys_ev.y_same_panel
            )
            ev_sys_list.append(sys_ev)
            ev_d_list.append(sol_ev.step)
            fixed_ridges.append(lam_i)

        for pmode in ("old_anchor_mh", "full_support_quota", "excitation_rank"):
            gen_c = torch.Generator(device="cpu").manual_seed(
                stream_seed({"case": "Fe20", "stage": "force", "m": m_label, "pmode": pmode})
            )
            gen_d = torch.Generator(device=dev).manual_seed(
                stream_seed({"case": "Fe20", "stage": "force_d", "m": m_label, "pmode": pmode})
            )
            x_p, w_p, pdiag = _draw_training_pool(
                pmode,
                H=H,
                ref=ref,
                anchor=anchor,
                blocks=blocks,
                D_T=D_T,
                D_Z=D_Z,
                core_rows=core_rows,
                b_j=512,
                gen_cpu=gen_c,
                gen_dev=gen_d,
                device=dev,
                prop_anchor=prop_anchor,
                ex_measure=ex_measure,
            )
            out_p = ~ref.is_core_mask(x_p)
            with torch.no_grad():
                T_p = ref.lookup_T(x_p).to(torch.float64)
                HT_p = ref.lookup_HT(x_p).to(torch.float64)
                Z_p = anchor.lookup(ref.space, x_p).to(torch.float64)
                HZ_p, _ = anchor_cache.evaluate(H, anchor.keys, anchor.values, x_p, chunk_size=256)
                B0_p = torch.cat((T_p, Z_p), dim=1)
                h_p = (HT_p @ D_T + HZ_p.to(torch.float64) @ D_Z) - (T_p @ D_T + Z_p @ D_Z) * E_0[
                    None, :
                ]
                M_p = (pattern_mean_diagonal(H, x_p).to(dev)[:, None] - eps_pre[None, :]).clamp_min(
                    0.05
                )

                # Support coverage diagnostics
                in_anc = (Z_p.square().sum(dim=1) > 0) & out_p
                out_anc = (Z_p.square().sum(dim=1) == 0) & out_p
                r2_in = float((w_p[in_anc, None] * h_p[in_anc].square()).sum().item())
                r2_out = float((w_p[out_anc, None] * h_p[out_anc].square()).sum().item())
                w_out_vals = w_p[out_p]
                ess_w = float(
                    (w_out_vals.sum() ** 2 / w_out_vals.square().sum().clamp_min(1e-30)).item()
                )

            for i, (head, lay) in enumerate(zip(heads, layouts, strict=True)):
                sys_p = inwo_projected_design_and_force(
                    head, x_p, B0_p, h_p[:, i], M_p[:, i], w_p, out_p, ls[i], lay, chunk_size=128
                )
                sol_fixed = solve_inwo_linear_step(
                    sys_p.A_real,
                    sys_p.g_real,
                    ridge=fixed_ridges[i],
                    y_same_panel=sys_p.y_same_panel,
                )
                d_f = sol_fixed.step
                # Compare projected update cosine on independent large eval pool: cos(A_eval d_p, A_eval d_ev)
                ad_ev_p = ev_sys_list[i].A_real @ d_f
                ad_ev_ref = ev_sys_list[i].A_real @ ev_d_list[i]
                upd_cos = float(
                    (ad_ev_p @ ad_ev_ref)
                    / max(float(ad_ev_p.norm().item() * ad_ev_ref.norm().item()), 1e-30)
                )
                g_cos = float(
                    (sys_p.g_real @ ev_sys_list[i].g_real)
                    / max(
                        float(sys_p.g_real.norm().item() * ev_sys_list[i].g_real.norm().item()),
                        1e-30,
                    )
                )
                # Check old buggy dual clip vs fixed dual clip on this step!
                ad_p = sys_p.A_real @ d_f
                eta_new, dn, adn = compute_dual_clip_step(
                    d_f, ad_p, base_lr=1.0, max_param_step=0.4, max_amp_change=0.4
                )
                old_scale = min(1.0, 0.4 / max(dn, 1e-30))
                old_amp = float((sys_p.A_real @ (d_f * old_scale)).norm().item())
                if old_amp > 0.4:
                    old_scale = min(old_scale, 0.4 / old_amp)
                old_actual_amp = old_scale * adn

                # True 1-step loss change on independent eval pool (without mutating head)
                orig_v = lay.pack_parameters().clone()
                loss0_ev = evaluate_inwo_projected_loss(
                    head,
                    x_ev,
                    ev_sys_list[i].u_tilde,
                    h_ev[:, i],
                    M_ev[:, i],
                    w_ev,
                    out_ev,
                    ls[i],
                    chunk_size=128,
                )
                with torch.no_grad():
                    for p0, val in zip(
                        lay.parameters, lay.unflatten(orig_v + eta_new * d_f), strict=True
                    ):
                        p0.copy_(val)
                loss1_ev = evaluate_inwo_projected_loss(
                    head,
                    x_ev,
                    ev_sys_list[i].u_tilde,
                    h_ev[:, i],
                    M_ev[:, i],
                    w_ev,
                    out_ev,
                    ls[i],
                    chunk_size=128,
                )
                with torch.no_grad():
                    for p0, val in zip(lay.parameters, lay.unflatten(orig_v), strict=True):
                        p0.copy_(val)

                rows_out.append(
                    {
                        "model": m_label,
                        "pool_mode": pmode,
                        "head": i,
                        "n_unique_outer": pdiag["n_unique_outer"],
                        "n_in_anchor": int(in_anc.sum().item()),
                        "n_outside_anchor": int(out_anc.sum().item()),
                        "ess_outer_weights": round(ess_w, 2),
                        "r2_outside_frac": round(r2_out / max(r2_in + r2_out, 1e-30), 4),
                        "trace_gram": round(sys_p.trace_gram, 4),
                        "force_cos_vs_eval": round(g_cos, 4),
                        "proj_update_cos_vs_eval": round(upd_cos, 4),
                        "d_norm": round(dn, 4),
                        "ad_norm": round(adn, 4),
                        "eta_fixed": round(eta_new, 4),
                        "old_buggy_amp_change": round(old_actual_amp, 4),
                        "old_clip_violated": bool(old_actual_amp > 0.4001),
                        "eval_delta_loss_fixed_eta": round(loss1_ev - loss0_ev, 6),
                    }
                )

    _write_csv(out_dir / "support_force.csv", rows_out)
    atomic_write_json(
        out_dir / "force_summary.json", {"eval_pool_diag": ev_diag, "n_rows": len(rows_out)}
    )
    return 0


def _calibrate_model_scales_full_support(
    model: torch.nn.Module,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    device: torch.device,
    *,
    seed: int = 0,
    target_norm: float = 0.05,
) -> torch.Tensor:
    """Calibrate per-head log scales on a full-support panel so ||D_w Q F_j||_2 ~= target_norm."""
    gen = torch.Generator(device="cpu").manual_seed(
        stream_seed({"case": "Fe20", "role": "init_full_scale", "seed": seed})
    )
    x_cal, w_cal = draw_fixed_quota_full_support_panel(
        ref, anchor, 1024, gen, device, anchor_fraction=0.80
    )
    ext = ~ref.is_core_mask(x_cal)
    x_ext = x_cal[ext]
    w_ext = w_cal[ext].clamp_min(1e-300)
    log_w = w_ext.log()
    with torch.no_grad():
        lp = torch.cat([model(ch).real.to(torch.float64) for ch in x_ext.split(256)], dim=0)
        m = lp.shape[1]
        log_target = float(np.log(max(float(target_norm), 1e-12)))
        scales = torch.zeros(m, dtype=torch.float64, device=device)
        for j in range(m):
            mask_j = torch.isfinite(lp[:, j])
            if bool(mask_j.any()):
                log_norm = 0.5 * torch.logsumexp(2.0 * lp[mask_j, j] + log_w[mask_j], dim=0)
                scales[j] = log_norm - log_target
    return scales


def cmd_cycle1(args: argparse.Namespace) -> int:
    """Section 6 Fe20 Cycle-1 single-factor short training & confirmation."""
    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.allow_existing:
        raise FileExistsError(f"Refusing to overwrite existing out_dir: {out_dir}")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _write_manifest(
        out_dir,
        stage="cycle1",
        fe20_dir=args.fe20_dir,
        blocks_npz=args.blocks_npz,
        extra={
            "variants": args.variants,
            "seeds": args.seeds,
            "checkpoints": args.checkpoints,
            "pool_refresh_every": args.pool_refresh_every,
            "wall_cap_s": args.wall_cap_s,
        },
    )

    spec, _, H, ref, anchor, _ = load_case_bundle(args.fe20_dir, device=dev)
    blocks = load_exact_b0_blocks(args.blocks_npz, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    st_anchor = _make_anchor_state(b0, spec.n_roots, dev)
    exact_e0 = b0["energies_Eh"]

    D_T = torch.tensor(b0["D_T"], dtype=torch.float64, device=dev)
    D_Z = torch.tensor(b0["D_Z"], dtype=torch.float64, device=dev)
    E_0 = torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=dev)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=dev)
    core_rows = ref.space.index.unrank(ref.core_keys.cpu()).to(dev)
    eps_pre = E_0.clone()
    eps_pre[1:] = E_0[1:].mean()

    def _anchor_amp(x: torch.Tensor) -> torch.Tensor:
        return (
            ref.lookup_T(x).to(torch.float64) @ D_T
            + anchor.lookup(ref.space, x).to(torch.float64) @ D_Z
        )

    prop_anchor = Independence(ref, anchor, amplitudes=_anchor_amp, chunk=1024)
    ex_measure = _build_ex_measure(ref, anchor, 512)

    # Independent held-out evaluation pool (1024 outer) for cheap generalization loss check
    gen_val = torch.Generator(device="cpu").manual_seed(
        stream_seed({"case": "Fe20", "role": "c1_val_loss_pool"})
    )
    x_vl, w_vl = draw_fixed_quota_full_support_panel(
        ref, anchor, 1024, gen_val, dev, anchor_fraction=0.80
    )
    out_vl = ~ref.is_core_mask(x_vl)
    with torch.no_grad():
        T_vl = ref.lookup_T(x_vl).to(torch.float64)
        HT_vl = ref.lookup_HT(x_vl).to(torch.float64)
        Z_vl = anchor.lookup(ref.space, x_vl).to(torch.float64)
        HZ_vl, _ = anchor_cache.evaluate(H, anchor.keys, anchor.values, x_vl, chunk_size=256)
        B0_vl = torch.cat((T_vl, Z_vl), dim=1)
        h_vl = (HT_vl @ D_T + HZ_vl.to(torch.float64) @ D_Z) - (T_vl @ D_T + Z_vl @ D_Z) * E_0[
            None, :
        ]
        M_vl = (pattern_mean_diagonal(H, x_vl).to(dev)[:, None] - eps_pre[None, :]).clamp_min(0.05)
        from nqs_torch.gradient._inwo import _weighted_projector_basis

        u_vl = _weighted_projector_basis(B0_vl, w_vl.sqrt(), rtol=1e-9)

    fc_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    pv_path = out_dir / "paired_validation.jsonl"
    pv_fh = pv_path.open("a", encoding="utf-8")

    # Variant definitions: (pool_mode, use_backtracking, ratio)
    variant_map = {
        "old_anchor_fixed_clip": ("old_anchor_mh", False, 1),
        "full_support_fixed_clip": ("full_support_quota", False, 1),
        "full_support_backtrack": ("full_support_quota", True, 1),
        "ex_rank_backtrack": ("excitation_rank", True, 1),
        "full_support_nested2_backtrack": ("full_support_quota", True, 2),
    }

    try:
        for variant in args.variants:
            if variant not in variant_map:
                raise ValueError(f"Unknown variant {variant!r}; choose from {list(variant_map)}")
            pmode, use_bt, ratio = variant_map[variant]
            b_h = 512
            b_j = b_h * ratio

            for seed in args.seeds:
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                _sync_cuda(dev)
                t_run0 = perf_counter()

                model = build_case_spin_heads(
                    H.space, spec, seed=seed, width=92, sets=4, device=dev
                )
                if getattr(args, "init_scale_mode", "anchor_support") == "full_support":
                    log_scales = _calibrate_model_scales_full_support(
                        model, ref, anchor, dev, seed=seed
                    )
                else:
                    log_scales = _calibrate_model_scales(model, ref, anchor, dev)
                heads = list(model.states)
                layouts = [RealParameterLayout(h) for h in heads]

                max_step = max(args.checkpoints)
                step_done = 0
                t_sample_tot = 0.0
                t_source_tot = 0.0
                t_jac_tot = 0.0
                t_bt_tot = 0.0
                n_accepted_head_steps = 0
                n_rejected_head_steps = 0
                n_backtracks_tot = 0

                x_pool = w_pool = B0_pool = h_src_pool = M_pool = outside_mask = source_mult = None

                def _refresh_pool(pool_id: int) -> None:
                    nonlocal x_pool, w_pool, B0_pool, h_src_pool, M_pool, outside_mask, source_mult
                    nonlocal t_sample_tot, t_source_tot
                    _sync_cuda(dev)
                    ts0 = perf_counter()
                    gen_c = torch.Generator(device="cpu").manual_seed(
                        stream_seed({"case": "Fe20", "var": variant, "seed": seed, "pool": pool_id})
                    )
                    gen_d = torch.Generator(device=dev).manual_seed(
                        stream_seed(
                            {"case": "Fe20", "var": variant, "seed": seed, "pool_d": pool_id}
                        )
                    )
                    x_pool, w_pool, _ = _draw_training_pool(
                        pmode,
                        H=H,
                        ref=ref,
                        anchor=anchor,
                        blocks=blocks,
                        D_T=D_T,
                        D_Z=D_Z,
                        core_rows=core_rows,
                        b_j=b_j,
                        gen_cpu=gen_c,
                        gen_dev=gen_d,
                        device=dev,
                        prop_anchor=prop_anchor,
                        ex_measure=ex_measure,
                    )
                    outside_mask = ~ref.is_core_mask(x_pool)
                    _sync_cuda(dev)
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
                                    {"case": "Fe20", "var": variant, "seed": seed, "sub": pool_id}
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
                        h_src_pool = (HT_p @ D_T + HZ_p @ D_Z) - X0_p * E_0[None, :]
                        M_pool = (
                            pattern_mean_diagonal(H, x_pool).to(dev)[:, None] - eps_pre[None, :]
                        ).clamp_min(0.05)
                    _sync_cuda(dev)
                    t_source_tot += perf_counter() - ta0

                def _record_ckpt(step_k: int, *, do_select_and_audit: bool) -> None:
                    _sync_cuda(dev)
                    train_wall_s = perf_counter() - t_run0
                    # Cheap independent validation loss on held-out x_vl (ZERO HF!)
                    val_losses = [
                        evaluate_inwo_projected_loss(
                            heads[i],
                            x_vl,
                            u_vl,
                            h_vl[:, i],
                            M_vl[:, i],
                            w_vl,
                            out_vl,
                            log_scales[i],
                            chunk_size=128,
                        )
                        for i in range(spec.n_roots)
                    ]
                    sp = compute_exact_sparse_couplings_and_scales(
                        model,
                        log_scales,
                        ref,
                        anchor,
                        blocks,
                        pilot_seed_tag={
                            "case": "Fe20",
                            "var": variant,
                            "seed": seed,
                            "step": step_k,
                        },
                    )
                    dj = evaluate_direct_coupling_j_balanced(
                        model,
                        log_scales,
                        H,
                        ref,
                        anchor,
                        blocks,
                        guide_mode="balanced",
                        sparse_info=sp,
                        seed_tag={"case": "Fe20", "var": variant, "seed": seed, "step": step_k},
                        device=dev,
                        n_chains=16,
                        n_samples=128,
                    )
                    rec: dict[str, Any] = {
                        "variant": variant,
                        "seed": seed,
                        "micro_step": step_k,
                        "pure_train_s": round(
                            t_sample_tot + t_source_tot + t_jac_tot + t_bt_tot, 2
                        ),
                        "wall_before_audit_s": round(train_wall_s, 2),
                        "val_loss_sum": round(float(sum(val_losses)), 6),
                        "val_loss_exc_sum": round(float(sum(val_losses[1:])), 6),
                        "coupling_sv_max": round(dj["whitened_sv"][0], 6)
                        if dj["whitened_sv"]
                        else 0.0,
                        "coupling_exc": round(dj["excited_cluster_coupling"], 6),
                        "accepted_head_steps": n_accepted_head_steps,
                        "rejected_head_steps": n_rejected_head_steps,
                        "backtracks_total": n_backtracks_tot,
                    }
                    if do_select_and_audit:
                        sel = select_repair_ii(
                            model,
                            log_scales,
                            H,
                            ref,
                            anchor,
                            blocks,
                            guide_mode="balanced",
                            sparse_info=sp,
                            seed_tag={"case": "Fe20", "var": variant, "seed": seed, "step": step_k},
                            device=dev,
                            n_chains=16,
                            n_samples=args.sel_samples_per_chain,
                            weak_draws=128,
                        )
                        st48 = sel["deploy_state_full48"]
                        aud = audit_full_repair_ii(
                            st48,
                            st_anchor,
                            exact_e0,
                            H,
                            ref,
                            anchor,
                            seed_tag={"case": "Fe20", "var": variant, "seed": seed, "step": step_k},
                            device=dev,
                            b_chains=16,
                            b_samples=192,
                            c_groups=4,
                            c_outer=512,
                        )
                        rb = aud["raw"]["B"]
                        rc = aud["raw"]["C"]
                        pb = aud["paired"]["B_cv"]
                        pc = aud["paired"]["C_paired"]
                        g_exc_raw = 1000.0 * (float(exact_e0[1:].mean()) - float(rb["exc_mean_Eh"]))
                        exc_se = float(rb["exc_mean_se_mEh"])
                        d0_raw = 1000.0 * (rb["energies_Eh"][0] - exact_e0[0])
                        d0_se = float(rb["energies_se_mEh"][0])
                        rec.update(
                            {
                                "A_status": sel["status"],
                                "A_half_gs_cos2": round(sel["half_split_gs_cos2"], 5),
                                "A_half_exc_cos2": round(sel["half_split_exc_cos2"], 5),
                                "A_guard_gap_mEh": round(sel["full48_guard_gap_mEh"], 2),
                                "A_seconds": round(sel["seconds"], 2),
                                "B_E0_Eh": round(rb["energies_Eh"][0], 6),
                                "B_E1_Eh": round(rb["energies_Eh"][1], 6),
                                "B_E2_Eh": round(rb["energies_Eh"][2], 6),
                                "G_exc_raw_mEh": round(g_exc_raw, 3),
                                "G_exc_raw_se_mEh": round(exc_se, 3),
                                "G_exc_raw_lcb95_mEh": round(g_exc_raw - 1.6448536 * exc_se, 3),
                                "d0_raw_mEh": round(d0_raw, 3),
                                "d0_raw_ucb95_mEh": round(d0_raw + 1.6448536 * d0_se, 3),
                                "G_exc_cv_mEh": round(pb["G_exc_cv_mEh"], 3),
                                "G_exc_cv_se_mEh": round(pb["G_exc_cv_se_mEh"], 3),
                                "G_exc_cv_lcb95_mEh": round(pb["G_exc_cv_lcb95_mEh"], 3),
                                "d0_cv_mEh": round(pb["d0_cv_mEh"], 3),
                                "d0_cv_se_mEh": round(pb["d0_cv_se_mEh"], 3),
                                "d0_cv_ucb95_mEh": round(pb["d0_cv_ucb95_mEh"], 3),
                                "B_max_gap_se_mEh": round(rb["max_gap_se_mEh"], 3),
                                "B_rhat": round(rb["max_split_rhat"], 4),
                                "B_min_gap_ess": round(rb["min_gap_ess"], 1),
                                "C_max_ub_mEh": round(rc["max_upper_bound_res_mEh"], 1),
                                "C_block_diff_Eh2": round(pc["block_diff_res2_Eh2"], 6),
                                "C_block_diff_ucb95_Eh2": round(pc["block_diff_res2_ucb95_Eh2"], 6),
                                "audit_s": round(
                                    aud["raw"]["total_audit_s"] + aud["paired"]["total_paired_s"], 2
                                ),
                            }
                        )
                        ck_p = out_dir / "checkpoints" / f"{variant}_s{seed}_step{step_k:03d}.pt"
                        ck_p.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "schema": "nqs.inwo.deploy.v1",
                                "deploy_only": True,
                                "variant": variant,
                                "seed": seed,
                                "micro_step": step_k,
                                "n_roots": spec.n_roots,
                                "D_T": st48.D_T.detach().cpu(),
                                "D_Z": st48.D_Z.detach().cpu(),
                                "W": st48.W.detach().cpu() if st48.W is not None else None,
                                "log_scales": st48.log_scales.detach().cpu(),
                                "energies_Eh": torch.tensor(rb["energies_Eh"], dtype=torch.float64),
                                "model_state_dict": {
                                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                                    for k, v in model.state_dict().items()
                                },
                                "model_digest": model_parameter_digest(model),
                            },
                            ck_p,
                        )
                        pv_fh.write(json.dumps(rec) + "\n")
                        pv_fh.flush()
                    fc_rows.append(rec)
                    _write_csv(out_dir / "first_cycle.csv", fc_rows)

                if 0 in args.checkpoints:
                    _record_ckpt(0, do_select_and_audit=False)

                for step_k in range(1, max_step + 1):
                    if (perf_counter() - t_run0) >= args.wall_cap_s:
                        break
                    if (step_k - 1) % args.pool_refresh_every == 0 or x_pool is None:
                        _refresh_pool((step_k - 1) // args.pool_refresh_every)

                    for i, (head, lay) in enumerate(zip(heads, layouts, strict=True)):
                        _sync_cuda(dev)
                        tj0 = perf_counter()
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
                        _sync_cuda(dev)
                        t_jac_tot += perf_counter() - tj0

                        tb0 = perf_counter()
                        bt = backtrack_inwo_head_step(
                            head,
                            lay,
                            sys,
                            sol.step,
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
                            use_backtracking=use_bt,
                            chunk_size=128,
                        )
                        _sync_cuda(dev)
                        t_bt_tot += perf_counter() - tb0
                        if bt.accepted:
                            n_accepted_head_steps += 1
                            n_backtracks_tot += bt.backtracks
                        else:
                            n_rejected_head_steps += 1
                    step_done = step_k

                    if step_k in args.checkpoints:
                        do_aud = step_k in args.audit_steps
                        _record_ckpt(step_k, do_select_and_audit=do_aud)

                alloc_mb, res_mb = _gpu_mem_mb(dev)
                timing_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "steps_completed": step_done,
                        "sample_s": round(t_sample_tot, 2),
                        "source_hz_s": round(t_source_tot, 2),
                        "jacobian_minsr_s": round(t_jac_tot, 2),
                        "backtrack_s": round(t_bt_tot, 2),
                        "pure_train_s": round(
                            t_sample_tot + t_source_tot + t_jac_tot + t_bt_tot, 2
                        ),
                        "total_wall_s": round(perf_counter() - t_run0, 2),
                        "peak_alloc_mb": round(alloc_mb, 1),
                        "peak_reserved_mb": round(res_mb, 1),
                        "accepted_head_steps": n_accepted_head_steps,
                        "rejected_head_steps": n_rejected_head_steps,
                        "backtracks_total": n_backtracks_tot,
                    }
                )
                _write_csv(out_dir / "timing.csv", timing_rows)
    finally:
        pv_fh.close()
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Independent locked B/C + paired CV audit on a list of deployable checkpoints."""
    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.allow_existing:
        raise FileExistsError(f"Refusing to overwrite existing out_dir: {out_dir}")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _write_manifest(out_dir, stage="audit", fe20_dir=args.fe20_dir, blocks_npz=args.blocks_npz)
    spec, _, H, ref, anchor, _ = load_case_bundle(args.fe20_dir, device=dev)
    blocks = load_exact_b0_blocks(args.blocks_npz, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    st_anchor = _make_anchor_state(b0, spec.n_roots, dev)
    exact_e0 = b0["energies_Eh"]

    results = {}
    for ck_str in args.checkpoints:
        ck_p = Path(ck_str)
        st, _, _, ck_meta = _load_deploy_ckpt(ck_p, H, spec, dev)
        aud = audit_full_repair_ii(
            st,
            st_anchor,
            exact_e0,
            H,
            ref,
            anchor,
            seed_tag={"case": "Fe20", "stage": "locked_audit", "ckpt": ck_p.name},
            device=dev,
            b_chains=16,
            b_samples=args.b_samples,
            c_groups=args.c_groups,
            c_outer=512,
        )
        results[ck_p.name] = {
            "checkpoint": str(ck_p),
            "model_digest": ck_meta.get("model_digest", "unknown"),
            "exact_anchor_Eh": exact_e0.tolist(),
            **aud,
        }
    atomic_write_json(out_dir / "audit.json", results)
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    """Offline isolated DMRG judge: reads locked audit JSON and DMRG reference ONLY."""
    dmrg = json.loads(Path(args.dmrg_json).read_text(encoding="utf-8"))["energies_Eh"]
    aud_data = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    judged = {}
    for name, entry in aud_data.items():
        e_raw = entry["raw"]["B"]["energies_Eh"]
        e_cv = entry["paired"]["B_cv"]["energies_cv_Eh"]
        judged[name] = {
            "raw_B_vs_dmrg": score_against_reference(e_raw, dmrg),
            "cv_B_vs_dmrg": score_against_reference(e_cv, dmrg),
        }
    atomic_write_json(Path(args.out_json), judged)
    print(json.dumps(judged, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4-Repair II unified CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("verify")
    pv.add_argument("--out-dir", type=Path, required=True)
    pv.add_argument("--w9-dir", type=Path, default=Path("runs/nwo_phase1/W9"))
    pv.add_argument("--w23-dir", type=Path, default=Path("runs/nwo_phase1/W23"))
    pv.add_argument("--allow-existing", action="store_true")

    pf = sub.add_parser("frozen")
    pf.add_argument("--out-dir", type=Path, required=True)
    pf.add_argument("--fe20-dir", type=Path, default=Path("runs/nwo_phase3/Fe20"))
    pf.add_argument(
        "--blocks-npz",
        type=Path,
        default=Path("logs/nwo_phase3_repair/fe20_dev01/b_sds731_0500/blocks.npz"),
    )
    pf.add_argument(
        "--r1-ckpt-dir",
        type=Path,
        default=Path("logs/nwo_phase4_repair/dev01/checkpoints"),
    )
    pf.add_argument("--m5-dir", type=Path, default=Path("logs/nwo_phase4/m5_fe20_dev"))
    pf.add_argument("--only-labels", nargs="*", default=None)
    pf.add_argument("--device", type=str, default="cuda")
    pf.add_argument("--allow-existing", action="store_true")

    pfo = sub.add_parser("force")
    pfo.add_argument("--out-dir", type=Path, required=True)
    pfo.add_argument("--fe20-dir", type=Path, default=Path("runs/nwo_phase3/Fe20"))
    pfo.add_argument(
        "--blocks-npz",
        type=Path,
        default=Path("logs/nwo_phase3_repair/fe20_dev01/b_sds731_0500/blocks.npz"),
    )
    pfo.add_argument(
        "--r1-ckpt-dir",
        type=Path,
        default=Path("logs/nwo_phase4_repair/dev01/checkpoints"),
    )
    pfo.add_argument("--device", type=str, default="cuda")
    pfo.add_argument("--allow-existing", action="store_true")

    pc1 = sub.add_parser("cycle1")
    pc1.add_argument("--out-dir", type=Path, required=True)
    pc1.add_argument("--fe20-dir", type=Path, default=Path("runs/nwo_phase3/Fe20"))
    pc1.add_argument(
        "--blocks-npz",
        type=Path,
        default=Path("logs/nwo_phase3_repair/fe20_dev01/b_sds731_0500/blocks.npz"),
    )
    pc1.add_argument(
        "--variants",
        nargs="+",
        default=["old_anchor_fixed_clip", "full_support_fixed_clip", "full_support_backtrack"],
    )
    pc1.add_argument("--seeds", nargs="+", type=int, default=[811])
    pc1.add_argument("--checkpoints", nargs="+", type=int, default=[0, 4, 8, 16, 32, 64])
    pc1.add_argument("--audit-steps", nargs="+", type=int, default=[16, 32, 64])
    pc1.add_argument("--pool-refresh-every", type=int, default=4)
    pc1.add_argument("--sel-samples-per-chain", type=int, default=128)
    pc1.add_argument(
        "--init-scale-mode",
        type=str,
        default="anchor_support",
        choices=("anchor_support", "full_support"),
    )
    pc1.add_argument("--wall-cap-s", type=float, default=1100.0)
    pc1.add_argument("--device", type=str, default="cuda")
    pc1.add_argument("--allow-existing", action="store_true")

    pa = sub.add_parser("audit")
    pa.add_argument("--out-dir", type=Path, required=True)
    pa.add_argument("--fe20-dir", type=Path, default=Path("runs/nwo_phase3/Fe20"))
    pa.add_argument(
        "--blocks-npz",
        type=Path,
        default=Path("logs/nwo_phase3_repair/fe20_dev01/b_sds731_0500/blocks.npz"),
    )
    pa.add_argument("--checkpoints", nargs="+", required=True)
    pa.add_argument("--b-samples", type=int, default=192)
    pa.add_argument("--c-groups", type=int, default=4)
    pa.add_argument("--device", type=str, default="cuda")
    pa.add_argument("--allow-existing", action="store_true")

    pj = sub.add_parser("judge")
    pj.add_argument("--audit-json", type=Path, required=True)
    pj.add_argument(
        "--dmrg-json", type=Path, default=Path("logs/nwo_phase3/dmrg_ref/fe2s2_su2_dmrg.json")
    )
    pj.add_argument("--out-json", type=Path, required=True)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "verify":
        return cmd_verify(args)
    if args.cmd == "frozen":
        return cmd_frozen(args)
    if args.cmd == "force":
        return cmd_force(args)
    if args.cmd == "cycle1":
        return cmd_cycle1(args)
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "judge":
        return cmd_judge(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
