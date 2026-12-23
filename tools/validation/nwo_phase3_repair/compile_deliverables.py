"""Compile Phase 3-repair structured deliverables from archived and new diagnostic runs.

Reads historical Phase 3 logs read-only, aggregates replay, refresh counterfactuals,
pooled rescoring, and 3-way matched-budget development controls, and writes:
  - inventory.json
  - archive_replay.csv
  - refresh_counterfactual.csv
  - rescore.csv
  - matched_budget.csv
  - cost_breakdown.json
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_inventory(v1_root: Path, repair_out: Path, dmrg_path: Path) -> dict[str, Any]:
    lock_p = v1_root / "lock.json"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    comp = json.loads((v1_root / "comparison.json").read_text(encoding="utf-8"))
    dmrg = json.loads(dmrg_path.read_text(encoding="utf-8"))
    input_dir = Path(lock["input_manifest_path"]).parent

    arms_inv: list[dict[str, Any]] = []
    for seed in (731, 743, 757):
        for arm in ("anchor_only", "sds", "full", "nes"):
            d = v1_root / f"seed_{seed}" / arm
            if not d.exists():
                arms_inv.append({"seed": seed, "arm": arm, "present": False})
                continue
            snaps = sorted(p.name for p in d.glob("snapshot_*.pt"))
            audit_p = d / "audit" / "audit.json"
            raw_p = d / "audit" / "raw_moments.npz"
            rf_p = d / "refresh.jsonl"
            rf_summary = None
            if rf_p.is_file():
                recs = [
                    json.loads(ln) for ln in rf_p.read_text(encoding="utf-8").splitlines() if ln
                ]
                rf_summary = {
                    "total_triggers": len(recs),
                    "accepted": sum(1 for r in recs if r.get("accepted")),
                    "rejected": sum(1 for r in recs if not r.get("accepted")),
                    "accepted_attempts": [r["attempt"] for r in recs if r.get("accepted")],
                }
            audit_meta = None
            if audit_p.is_file():
                ad = json.loads(audit_p.read_text(encoding="utf-8"))
                blk = ad["result"] if arm == "nes" else ad["result"]["primary"]
                audit_meta = {
                    "schema": ad.get("schema"),
                    "attempt": ad.get("attempt"),
                    "stream_tag": ad.get("stream_tag"),
                    "status": blk.get("status"),
                    "reason": blk.get("reason"),
                    "audit_seconds": ad.get("audit_seconds"),
                    "has_raw_moments": raw_p.is_file(),
                }
            arms_inv.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "present": True,
                    "snapshots_pre_refresh": snaps,
                    "has_final_checkpoint": (d / "final_checkpoint.pt").is_file(),
                    "refresh_summary": rf_summary,
                    "audit": audit_meta,
                }
            )

    inventory = {
        "schema": "nwo.phase3_repair.inventory.v1",
        "v1_root": str(v1_root),
        "lock_id": lock["lock_id"],
        "lock_actual_head": lock["actual_head"],
        "lock_sha256": _sha(lock_p),
        "input_manifest_path": str(input_dir / "manifest.json"),
        "input_manifest_sha256": _sha(input_dir / "manifest.json"),
        "anchor_kzz_sha256": _sha(input_dir / "anchor_kzz.json"),
        "dmrg_reference": {
            "path": str(dmrg_path),
            "sha256": _sha(dmrg_path),
            "energies_Eh": dmrg["energies_Eh"][:4],
            "gaps_mEh": [1000.0 * (e - dmrg["energies_Eh"][0]) for e in dmrg["energies_Eh"][:4]],
        },
        "v1_comparison_bootstrap_audit": {
            "source_script": "tools/validation/nwo_phase3/compare.py",
            "standard_comparison_json_paired_NES_minus_SDS_731": comp.get(
                "paired_NES_minus_SDS_d_gap", {}
            ).get("731"),
            "standard_comparison_json_paired_FullP_minus_SDS_731": comp.get(
                "paired_FullP_minus_SDS_d_gap", {}
            ).get("731"),
            "note": (
                "Standard compare.py properly marked 731 paired comparisons involving sds as "
                "unresolved because _extract_arm_b_arrays rejects status!='ok'. Ad-hoc conditional "
                "bootstrap intervals in v1 REPORT.md bypassed the unresolved gate and are retained "
                "only as conditional diagnostics, not formal rankings."
            ),
        },
        "arms": arms_inv,
    }
    (repair_out / "inventory.json").write_text(
        json.dumps(inventory, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return inventory


def build_archive_replay_csv(repair_out: Path) -> list[dict[str, Any]]:
    rep = json.loads((repair_out / "replay.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for item in rep["audits"]:
        arm = item.get("arm")
        seed = item.get("seed")
        if arm == "nes":
            b = item.get("B", {})
            d1 = b.get("delete_one", {})
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "mode": "nes",
                    "archive_status": item.get("archive_status"),
                    "original_match_max_err_Eh": item.get("original_match", {}).get(
                        "max_abs_error_Eh"
                    ),
                    "same_span_cos2_holdout": None,
                    "orig_A2_max_offdiag": None,
                    "orig_B_gram_cond": None,
                    "orig_gap1_mEh": b.get("gaps_mEh", [None, None])[0],
                    "orig_gap2_mEh": b.get("gaps_mEh", [None, None])[1],
                    "joint_gap1_mEh": None,
                    "joint_gap2_mEh": None,
                    "orig_inverted": str(b.get("inverted_pairs_zero_based")),
                    "joint_inverted": None,
                    "orig_trace_Eh": None,
                    "abs_trace_diff_mEh": None,
                    "max_group_norm_share": max(b.get("max_group_norm_share", [0.0])),
                    "max_del1_gap_change_mEh": max(d1.get("max_abs_gap_change_mEh", [0.0])),
                    "most_influential_gap_groups": str(
                        d1.get("most_influential_gap_group_zero_based")
                    ),
                }
            )
            continue
        pm = item.get("primary_mode")
        m = item.get("modes", {}).get(pm, {})
        ob = m.get("original", {}).get("B", {})
        jb = m.get("joint_three", {}).get("B", {})
        d1 = ob.get("delete_one", {})
        rows.append(
            {
                "seed": seed,
                "arm": arm,
                "mode": pm,
                "archive_status": item.get("archive_status"),
                "original_match_max_err_Eh": item.get("primary_original_match", {}).get(
                    "max_abs_error_Eh"
                ),
                "same_span_cos2_holdout": m.get("same_span_min_cos2_holdout"),
                "orig_A2_max_offdiag": m.get("original", {})
                .get("A2_fit", {})
                .get("max_offdiag_abs"),
                "orig_B_gram_cond": ob.get("normalized_gram_cond"),
                "orig_gap1_mEh": ob.get("gaps_mEh", [None, None])[0],
                "orig_gap2_mEh": ob.get("gaps_mEh", [None, None])[1],
                "joint_gap1_mEh": jb.get("gaps_mEh", [None, None])[0],
                "joint_gap2_mEh": jb.get("gaps_mEh", [None, None])[1],
                "orig_inverted": str(ob.get("inverted_pairs_zero_based")),
                "joint_inverted": str(jb.get("inverted_pairs_zero_based")),
                "orig_trace_Eh": ob.get("physical_trace_Eh"),
                "abs_trace_diff_mEh": m.get("abs_trace_difference_mEh"),
                "max_group_norm_share": max(ob.get("max_group_norm_share", [0.0])),
                "max_del1_gap_change_mEh": max(d1.get("max_abs_gap_change_mEh", [0.0])),
                "most_influential_gap_groups": str(d1.get("most_influential_gap_group_zero_based")),
            }
        )
    _write_csv(repair_out / "archive_replay.csv", rows)
    return rows


def build_refresh_counterfactual_csv(repair_out: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted(repair_out.glob("decision_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        orig = d["original"]
        tr = d["trial"]
        rf = tr["refresh"]
        ind = tr.get("independent", {})
        halves = ind.get("half_unshifted_Eh") or [None, None]
        rows.append(
            {
                "decision_file": p.name,
                "mode": tr.get("mode"),
                "attempt": orig.get("attempt"),
                "orig_accepted": orig.get("accepted"),
                "orig_shift_Eh": orig.get("downshift_Eh"),
                "orig_reason": orig.get("reason"),
                "new_accepted": rf.get("accepted"),
                "new_shift_Eh": rf.get("downshift_Eh"),
                "new_reason": rf.get("reason"),
                "decision_changed": bool(orig.get("accepted") != rf.get("accepted")),
                "ind_status": ind.get("status"),
                "ind_unshifted_margin_Eh": ind.get("unshifted_margin_Eh"),
                "ind_jackknife_se_Eh": ind.get("conditional_jackknife_se_Eh"),
                "ind_half1_unshifted_Eh": halves[0] if len(halves) > 0 else None,
                "ind_half2_unshifted_Eh": halves[1] if len(halves) > 1 else None,
            }
        )
    _write_csv(repair_out / "refresh_counterfactual.csv", rows)
    return rows


def build_rescore_csv(repair_out: Path, dmrg_e: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ref_gaps = (dmrg_e[1:3] - dmrg_e[0]) * 1000.0
    rescore_dir = repair_out / "rescore"
    if not rescore_dir.is_dir():
        return rows
    for comp_p in sorted(rescore_dir.glob("*/comparison.json")):
        run_tag = comp_p.parent.name
        comp = json.loads(comp_p.read_text(encoding="utf-8"))
        arm = comp["arm"]
        seed = comp["seed"]
        for law in ("original", "pooled"):
            aud_p = comp_p.parent / law / "audit.json"
            if not aud_p.is_file():
                continue
            aud = json.loads(aud_p.read_text(encoding="utf-8"))
            blk = aud["result"] if arm == "nes" else aud["result"]["modes"][arm]
            e_b = blk.get("B_energies_Eh")
            d_root = d_gap = gap1 = gap2 = None
            if e_b is not None:
                ea = np.asarray(e_b[:3], dtype=np.float64)
                d_root = float(1000.0 * np.max(np.abs(ea - dmrg_e[:3])))
                ga = (ea[1:3] - ea[0]) * 1000.0
                gap1, gap2 = float(ga[0]), float(ga[1])
                d_gap = float(np.max(np.abs(ga - ref_gaps)))
            se_g = blk.get("B_gap_se_mEh") or [None, None, None]
            cres = blk.get("C_residual_mEh") or [None, None, None]
            valid_c = [float(v) for v in cres if v is not None]
            diag = aud.get("diagnostics", {}).get(arm, {})
            shares = diag.get("B", {}).get("max_group_denominator_share") or []
            rows.append(
                {
                    "run_tag": run_tag,
                    "arm": arm,
                    "seed": seed,
                    "repeat": comp.get("repeat"),
                    "freeze_selection": comp.get("freeze_selection"),
                    "joint_a2": comp.get("joint_a2"),
                    "law": law,
                    "status": blk.get("status"),
                    "reason": blk.get("reason"),
                    "same_coeff_as_orig": aud.get("same_coefficients_as_original"),
                    "E0_Eh": None if e_b is None else e_b[0],
                    "E1_Eh": None if e_b is None else e_b[1],
                    "E2_Eh": None if e_b is None else e_b[2],
                    "gap1_mEh": gap1,
                    "gap2_mEh": gap2,
                    "gap1_se_mEh": se_g[1] if len(se_g) > 1 else None,
                    "gap2_se_mEh": se_g[2] if len(se_g) > 2 else None,
                    "d_root_mEh": d_root,
                    "d_gap_mEh": d_gap,
                    "max_C_res_mEh": max(valid_c) if valid_c else None,
                    "max_group_share": max(shares) if shares else None,
                    "seconds": aud.get("seconds"),
                    "peak_memory_mib": aud.get("peak_memory_mib"),
                }
            )
    _write_csv(repair_out / "rescore.csv", rows)
    return rows


def build_matched_budget_csv(repair_out: Path, dmrg_e: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ref_gaps = (dmrg_e[1:3] - dmrg_e[0]) * 1000.0
    entries = [
        ("orig10_pre500", "judge_orig10_pre500", "original_shifted_nwo"),
        ("trace4_pre500", "judge_trace4_pre500", "physical_trace_correct"),
        ("comp10_pre500", "judge_comp10_pre500", "compensated_source"),
        ("trace4_final", "judge_trace4_final", "physical_trace_correct"),
        ("comp10_final", "judge_comp10_final", "compensated_source"),
    ]
    for run_name, judge_name, method in entries:
        sp = repair_out / run_name / "summary.json"
        jp = repair_out / judge_name / "comparison.json"
        if not sp.is_file() or not jp.is_file():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        j = json.loads(jp.read_text(encoding="utf-8"))
        for law in ("original", "pooled"):
            c = j["comparison"][law]
            e_b = c.get("B_energies_Eh")
            d_root = d_gap = None
            if e_b is not None:
                ea = np.asarray(e_b[:3], dtype=np.float64)
                d_root = float(1000.0 * np.max(np.abs(ea - dmrg_e[:3])))
                ga = (ea[1:3] - ea[0]) * 1000.0
                d_gap = float(np.max(np.abs(ga - ref_gaps)))
            cres = [float(v) for v in (c.get("C_residual_mEh") or []) if v is not None]
            se_g = c.get("B_gap_se_mEh") or [None, None, None]
            rows.append(
                {
                    "run_name": run_name,
                    "method": method,
                    "downshift_Eh": s.get("downshift_Eh"),
                    "source_schema": s.get("schema"),
                    "start_attempt": s.get("start_attempt", s.get("source_attempt")),
                    "steps": s.get("steps", s.get("correction_attempts")),
                    "wall_match_verified": False,
                    "accepted_steps": s.get("accepted_steps", s.get("accepted")),
                    "train_seconds": s.get("seconds", s.get("seconds_excluding_load_io")),
                    "judge_law": law,
                    "judge_status": c.get("status"),
                    "judge_reason": c.get("reason"),
                    "E0_Eh": None if e_b is None else e_b[0],
                    "E1_Eh": None if e_b is None else e_b[1],
                    "E2_Eh": None if e_b is None else e_b[2],
                    "d_root_mEh": d_root,
                    "d_gap_mEh": d_gap,
                    "gap1_se_mEh": se_g[1] if len(se_g) > 1 else None,
                    "gap2_se_mEh": se_g[2] if len(se_g) > 2 else None,
                    "max_C_res_mEh": max(cres) if cres else None,
                }
            )
    _write_csv(repair_out / "matched_budget.csv", rows)
    return rows


def build_cost_breakdown(repair_out: Path) -> dict[str, Any]:
    b0 = json.loads((repair_out / "b_sds731_0500" / "blocks.json").read_text(encoding="utf-8"))
    costs = {
        "schema": "nwo.phase3_repair.cost_breakdown.v1",
        "hardware": "1x NVIDIA GeForce RTX 4090 D (24564 MiB), FP64",
        "exact_anchor_kzz_850500_rows": b0["cost"],
        "reuse_zz_blocks": {},
        "development_runs": {},
    }
    for bp in sorted(repair_out.glob("b_*/blocks.json")):
        if bp.parent.name == "b_sds731_0500":
            continue
        bd = json.loads(bp.read_text(encoding="utf-8"))
        costs["reuse_zz_blocks"][bp.parent.name] = bd["cost"]
    for name in (
        "trace4_pre500",
        "trace4_final",
        "comp10_pre500",
        "comp10_final",
        "orig10_pre500",
    ):
        sp = repair_out / name / "summary.json"
        if sp.is_file():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            costs["development_runs"][name] = {
                "steps": sd.get("steps"),
                "accepted": sd.get("accepted_steps", sd.get("accepted")),
                "seconds": sd.get("seconds", sd.get("seconds_excluding_load_io")),
                "work": sd.get("work"),
            }
    (repair_out / "cost_breakdown.json").write_text(
        json.dumps(costs, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return costs


def main() -> None:
    root = Path("logs/nwo_phase3/fe20_prod_v1")
    out = Path("logs/nwo_phase3_repair/fe20_dev01")
    dmrg_p = Path("logs/nwo_phase3/dmrg_ref/fe2s2_su2_dmrg.json")
    dmrg = json.loads(dmrg_p.read_text(encoding="utf-8"))
    dmrg_e = np.asarray(dmrg["energies_Eh"][:3], dtype=np.float64)

    build_inventory(root, out, dmrg_p)
    r_arch = build_archive_replay_csv(out)
    r_ref = build_refresh_counterfactual_csv(out)
    r_res = build_rescore_csv(out, dmrg_e)
    r_mb = build_matched_budget_csv(out, dmrg_e)
    build_cost_breakdown(out)
    print(
        f"Compiled deliverables: archive_replay={len(r_arch)}, "
        f"refresh_counterfactual={len(r_ref)}, rescore={len(r_res)}, matched_budget={len(r_mb)}"
    )


if __name__ == "__main__":
    main()
