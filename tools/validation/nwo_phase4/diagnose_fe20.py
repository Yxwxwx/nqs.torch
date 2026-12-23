"""Read-only diagnostic script for Fe20 Phase 4 Questions 1–4.

Does NOT modify any training algorithm, checkpoints, or running jobs.
  Q1: Compare T, [T, Z^0], and [T, Z^0, F] (seed_811/inwo_deploy.pt) under the EXACT same
      independent Role B + Role C audit (and exact T / [T, Z^0] energies from cached blocks).
  Q2: Break down all uncommitted attempts by failure/rejection category.
  Q3: Tabulate per-cycle old / teacher / student ground-state, excited-cluster sum, and residual.
  Q4: Break down actual wall-clock time per stage (total, per-attempt, and per-commit).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import INWODeployState
from tools.validation.nwo_phase0.common import atomic_write_json
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase4.audit import audit_inwo_deploy_state, score_against_reference


def _build_t_and_tz0_states(
    ref: Any,
    anchor: Any,
    blocks_npz: Path,
    n_roots: int,
    device: torch.device,
) -> tuple[INWODeployState, INWODeployState, dict[str, Any]]:
    """Build exact T-only and exact [T, Z^0] deployable states from exact cached blocks."""
    with np.load(blocks_npz, allow_pickle=False) as f:
        A = np.asarray(f["A"], dtype=np.float64)
        S_ZZ = np.asarray(f["S_ZZ"], dtype=np.float64)
        K_ZZ = np.asarray(f["K_ZZ"], dtype=np.float64)
        # K_TD has shape [p, 2m] where first m columns are K_TZ = T^H H Z^0 = B_ref^H Z^0
        K_TD = np.asarray(f["K_TD"], dtype=np.float64)
        K_TZ = K_TD[:, :n_roots]

    p = A.shape[0]
    m = n_roots

    # 1. Exact T-only Ritz
    e_t, c_t = np.linalg.eigh(0.5 * (A + A.T))
    D_T_only = torch.tensor(c_t[:, :m], dtype=torch.float64, device=device)
    D_Z_zero = torch.zeros((m, m), dtype=torch.float64, device=device)
    st_t = INWODeployState(
        D_T=D_T_only,
        D_Z=D_Z_zero,
        W=None,
        log_scales=torch.zeros(m, dtype=torch.float64, device=device),
        model=None,
        energies_Eh=torch.tensor(e_t[:m], dtype=torch.float64, device=device),
        cycle=0,
        commit_version=0,
        metadata={"label": "T_only"},
    )

    # 2. Exact [T, Z^0] Ritz (S_TZ = 0 identically since Z^0 is in Q)
    S_tz = np.eye(p + m, dtype=np.float64)
    S_tz[p:, p:] = 0.5 * (S_ZZ + S_ZZ.T)
    K_tz = np.zeros((p + m, p + m), dtype=np.float64)
    K_tz[:p, :p] = 0.5 * (A + A.T)
    K_tz[:p, p:] = K_TZ
    K_tz[p:, :p] = K_TZ.T
    K_tz[p:, p:] = 0.5 * (K_ZZ + K_ZZ.T)

    s_ev, s_vec = np.linalg.eigh(S_tz)
    w_mat = s_vec / np.sqrt(np.maximum(s_ev, 1e-14))[None, :]
    e_tz, r_tz = np.linalg.eigh(0.5 * (w_mat.T @ K_tz @ w_mat + (w_mat.T @ K_tz @ w_mat).T))
    c_tz = w_mat @ r_tz[:, :m]

    st_tz = INWODeployState(
        D_T=torch.tensor(c_tz[:p, :], dtype=torch.float64, device=device),
        D_Z=torch.tensor(c_tz[p:, :], dtype=torch.float64, device=device),
        W=None,
        log_scales=torch.zeros(m, dtype=torch.float64, device=device),
        model=None,
        energies_Eh=torch.tensor(e_tz[:m], dtype=torch.float64, device=device),
        cycle=0,
        commit_version=0,
        metadata={"label": "TZ0_anchor"},
    )
    exact_info = {
        "T_exact_energies_Eh": e_t[:m].tolist(),
        "T_exact_gaps_mEh": ((e_t[1:m] - e_t[0]) * 1000.0).tolist(),
        "TZ0_exact_energies_Eh": e_tz[:m].tolist(),
        "TZ0_exact_gaps_mEh": ((e_tz[1:m] - e_tz[0]) * 1000.0).tolist(),
    }
    return st_t, st_tz, exact_info


def run_q1_audit(
    fe20_dir: Path,
    deploy_ckpt: Path,
    blocks_npz: Path,
    dmrg_json: Path,
    out_path: Path,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    spec, _, H, ref, anchor, _ = load_case_bundle(fe20_dir, device=dev)
    dmrg_ref = json.loads(dmrg_json.read_text(encoding="utf-8"))["energies_Eh"]

    st_t, st_tz, exact_info = _build_t_and_tz0_states(ref, anchor, blocks_npz, spec.n_roots, dev)

    # Load deployed [T, Z^0, F] state read-only.
    ckpt = torch.load(deploy_ckpt, map_location="cpu", weights_only=False)
    model = build_case_spin_heads(H.space, spec, seed=811, width=92, sets=4, device=dev)
    model.load_state_dict(
        {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
            for k, v in ckpt["model_state_dict"].items()
        }
    )
    model.eval()
    st_tzf = INWODeployState(
        D_T=ckpt["D_T"].to(dev),
        D_Z=ckpt["D_Z"].to(dev),
        W=ckpt["W"].to(dev),
        log_scales=ckpt["log_scales"].to(dev),
        model=model,
        energies_Eh=ckpt["energies_Eh"].to(dev) if ckpt.get("energies_Eh") is not None else None,
        cycle=int(ckpt.get("cycle", 0)),
        commit_version=int(ckpt.get("commit_version", 0)),
    )

    out: dict[str, Any] = {"exact_reference_subspaces": exact_info, "dmrg_energies_Eh": dmrg_ref}
    for label, st in (("T", st_t), ("TZ0", st_tz), ("TZ0F", st_tzf)):
        aud = audit_inwo_deploy_state(
            st,
            H,
            ref,
            anchor,
            seed_tag={"case": "Fe20", "q1_audit": label, "seed": 811},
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
        out[label] = {
            "audit": aud,
            "judge_dmrg": score_against_reference(aud["B"]["energies_Eh"], dmrg_ref),
        }

    atomic_write_json(out_path, out)
    return out


def analyze_q2_q3_q4(pair_json: Path) -> dict[str, Any]:
    """Analyze Q2 (uncommitted breakdown), Q3 (per-cycle gains), Q4 (timing breakdown)."""
    data = json.loads(pair_json.read_text(encoding="utf-8"))
    cycles = data["inwo"]["cycles"]
    n_total = len(cycles)
    committed = [c for c in cycles if c["status"] == "committed"]
    uncommitted = [c for c in cycles if c["status"] != "committed"]

    # Q2: Categorize uncommitted attempts
    cat_counts: Counter[str] = Counter()
    raw_reasons: Counter[str] = Counter()
    for c in uncommitted:
        st = c["status"]
        rsn = str(c.get("reason", ""))
        raw_reasons[f"{st}:{rsn}"] += 1
        if st == "numerical_failure":
            cat_counts["numerical_failure"] += 1
        elif st == "unresolved":
            if "ritz_A" in rsn:
                cat_counts["selection_failure_ritz_A"] += 1
            else:
                cat_counts["statistically_unresolved"] += 1
        elif st == "rejected":
            L = float(c.get("L_trace_gain_mEh", 0.0))
            parts = []
            if L <= 0.0:
                parts.append("teacher_no_improvement")
            if "keep_ratio" in rsn:
                parts.append("distillation_loss")
            if "gs_drift" in rsn:
                parts.append("ground_state_drift")
            if "N_gain" in rsn and L > 0.0 and "keep_ratio" not in rsn:
                parts.append("student_no_net_gain")
            cat_counts["+".join(parts) if parts else "other_rejected"] += 1
        else:
            cat_counts[st] += 1

    # Q3: Per-committed-cycle (and summary of all attempts)
    commit_table = []
    for c in committed:
        e_stu = c["student_energies_Eh"]
        commit_table.append(
            {
                "attempt": c["attempt"],
                "cycle_after": c["cycle_after"],
                "folded_lossless": c["folded_lossless"],
                "L_trace_gain_mEh": c["L_trace_gain_mEh"],
                "N_trace_gain_mEh": c["N_trace_gain_mEh"],
                "L_exc_gain_mEh": c["L_exc_gain_mEh"],
                "N_exc_gain_mEh": c["N_exc_gain_mEh"],
                "student_E0_Eh": e_stu[0],
                "student_exc_sum_Eh": sum(e_stu[1:]),
                "student_energies_Eh": e_stu,
                "seconds": c["timings_s"].get("total_s", 0.0),
            }
        )

    # Also summarize teacher gain across ALL attempts that reached Ritz
    teacher_L = [c["L_trace_gain_mEh"] for c in cycles if c["status"] in ("committed", "rejected")]
    teacher_L_exc = [
        c["L_exc_gain_mEh"] for c in cycles if c["status"] in ("committed", "rejected")
    ]
    student_N = [c["N_trace_gain_mEh"] for c in cycles if c["status"] in ("committed", "rejected")]

    # Q4: Timing breakdown across all attempts
    stage_keys = [
        "sample_pool_s",
        "source_action_s",
        "fit_correction_s",
        "projection_s",
        "secondary_M_s",
        "ritz_A_s",
        "compress_s",
        "validate_s",
        "total_s",
    ]
    stage_totals = {
        k: float(sum(c.get("timings_s", {}).get(k, 0.0) for c in cycles)) for k in stage_keys
    }
    stage_per_attempt = {k: v / max(1, n_total) for k, v in stage_totals.items()}
    stage_per_commit = {k: v / max(1, len(committed)) for k, v in stage_totals.items()}
    total_s = max(stage_totals["total_s"], 1e-9)
    stage_pct = {k: 100.0 * v / total_s for k, v in stage_totals.items()}

    return {
        "n_attempts": n_total,
        "n_committed": len(committed),
        "n_uncommitted": len(uncommitted),
        "q2_uncommitted_categories": dict(cat_counts),
        "q2_raw_reasons_top": raw_reasons.most_common(12),
        "q3_committed_cycles": commit_table,
        "q3_all_attempts_teacher_L_summary": {
            "count": len(teacher_L),
            "positive_count": sum(1 for v in teacher_L if v > 0),
            "median_L_mEh": float(np.median(teacher_L)) if teacher_L else 0.0,
            "max_L_mEh": float(np.max(teacher_L)) if teacher_L else 0.0,
            "median_L_exc_mEh": float(np.median(teacher_L_exc)) if teacher_L_exc else 0.0,
            "median_N_mEh": float(np.median(student_N)) if student_N else 0.0,
        },
        "q4_timing_totals_s": stage_totals,
        "q4_timing_pct": stage_pct,
        "q4_timing_per_attempt_s": stage_per_attempt,
        "q4_timing_per_commit_s": stage_per_commit,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Fe20 Phase 4 read-only diagnostics (Q1-Q4)")
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("q1")
    p1.add_argument("--fe20-dir", type=Path, required=True)
    p1.add_argument("--deploy-ckpt", type=Path, required=True)
    p1.add_argument("--blocks-npz", type=Path, required=True)
    p1.add_argument("--dmrg-json", type=Path, required=True)
    p1.add_argument("--out", type=Path, required=True)
    p1.add_argument("--device", type=str, default="cuda")

    p24 = sub.add_parser("q234")
    p24.add_argument("--pair-json", type=Path, required=True)
    p24.add_argument("--out", type=Path, default=None)

    args = p.parse_args()
    if args.cmd == "q1":
        res = run_q1_audit(
            args.fe20_dir,
            args.deploy_ckpt,
            args.blocks_npz,
            args.dmrg_json,
            args.out,
            device=args.device,
        )
        print(json.dumps({k: res[k]["judge_dmrg"] for k in ("T", "TZ0", "TZ0F")}, indent=2))
    elif args.cmd == "q234":
        res = analyze_q2_q3_q4(args.pair_json)
        if args.out is not None:
            atomic_write_json(args.out, res)
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
