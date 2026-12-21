"""Aggregate post-judge M4 confirmation results into sealed.jsonl and paired CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .common import atomic_write_json


def _passes_physical_gate(judge_row: dict[str, Any], spec: dict[str, Any]) -> bool:
    return (
        float(judge_row["gap_mEh"]) <= float(spec["max_gap_error_mEh"])
        and float(judge_row["root_mEh"]) <= float(spec["max_root_error_mEh"])
        and float(judge_row["res_mEh"]) <= float(spec["max_residual_mEh"])
        and float(judge_row["spin"]) <= float(spec["max_spin_defect"])
        and float(judge_row["overlap_sq"]) >= float(spec["min_principal_cosine_sq"])
    )


def build_sealed_records(lock: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    spec = lock["m4"]
    arms = list(lock.get("arm_order", ["nwo", "ritz", "nes"]))
    seeds = [int(s) for s in spec["seeds"]]
    lock_digest = str(lock["lock_digest"])
    records: list[dict[str, Any]] = []

    for arm in arms:
        for seed in seeds:
            run_dir = root / arm / str(seed)
            summary_path = run_dir / "run_summary.json"
            if not summary_path.exists():
                records.append(
                    {
                        "lock": lock_digest,
                        "arm": arm,
                        "seed": seed,
                        "wall_s": 0.0,
                        "status": "unavailable",
                        "reason": "missing_run_summary",
                    }
                )
                continue

            summ = json.loads(summary_path.read_text(encoding="utf-8"))
            if str(summ.get("lock", "")) != lock_digest:
                raise ValueError(
                    f"lock mismatch for {arm}/{seed}: summary has {summ.get('lock')!r}, "
                    f"expected {lock_digest!r}"
                )
            if str(summ.get("arm")) != arm or int(summ.get("seed", -1)) != seed:
                raise ValueError(f"arm/seed identity mismatch in {summary_path}")
            status = str(summ["status"])
            wall_s = float(summ["wall_s"])
            if status not in ("complete", "soft_stop"):
                records.append(
                    {
                        "lock": lock_digest,
                        "arm": arm,
                        "seed": seed,
                        "wall_s": wall_s,
                        "status": status,
                        "reason": str(summ.get("reason") or "failed"),
                    }
                )
                continue

            last_att = int(summ["last_attempt"])
            sealed_by_att = {int(s["attempt"]): s for s in summ.get("sealed_checkpoints", [])}
            last_seal = sealed_by_att.get(last_att)
            last_judge_path = run_dir / f"snapshot_{last_att:04d}.judge.json"
            if last_seal is None or not last_judge_path.exists():
                records.append(
                    {
                        "lock": lock_digest,
                        "arm": arm,
                        "seed": seed,
                        "wall_s": wall_s,
                        "status": "failed",
                        "reason": "missing_judge_for_final_snapshot",
                    }
                )
                continue

            j_last = json.loads(last_judge_path.read_text(encoding="utf-8"))
            row: dict[str, Any] = {
                "lock": lock_digest,
                "arm": arm,
                "seed": seed,
                "wall_s": wall_s,
                "status": status,
                "reason": str(summ.get("reason", "")),
                "last_attempt": last_att,
                "gap_mEh": float(j_last["gap_mEh"]),
                "root_mEh": float(j_last["root_mEh"]),
                "res_mEh": float(j_last["res_mEh"]),
                "spin": float(j_last["spin"]),
                "overlap_sq": float(j_last["overlap_sq"]),
                "ci_valid": bool(last_seal["ci_valid"]),
                "gap_half_mEh": last_seal.get("gap_half_mEh"),
                "res_upper_mEh": last_seal.get("res_upper_mEh"),
            }

            if _passes_physical_gate(j_last, spec):
                first_att = last_att
                first_s = wall_s
                for att in sorted(sealed_by_att):
                    if att > last_att:
                        continue
                    jp = run_dir / f"snapshot_{att:04d}.judge.json"
                    if not jp.exists():
                        continue
                    jd = json.loads(jp.read_text(encoding="utf-8"))
                    if _passes_physical_gate(jd, spec):
                        first_att = att
                        first_s = min(wall_s, float(sealed_by_att[att]["wall_s_at_seal"]))
                        break
                row["first_hit_attempt"] = first_att
                row["first_hit_s"] = first_s

            records.append(row)
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    records = build_sealed_records(lock, args.root)

    jsonl_path = args.root / "sealed.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, allow_nan=False) + "\n")

    csv_path = args.root / "paired_confirmation.csv"
    fieldnames = [
        "arm",
        "seed",
        "status",
        "reason",
        "wall_s",
        "last_attempt",
        "gap_mEh",
        "root_mEh",
        "res_mEh",
        "spin",
        "overlap_sq",
        "ci_valid",
        "gap_half_mEh",
        "res_upper_mEh",
        "first_hit_attempt",
        "first_hit_s",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    atomic_write_json(
        args.root / "compare_manifest.json",
        {
            "lock_digest": lock["lock_digest"],
            "sealed_jsonl": str(jsonl_path),
            "paired_csv": str(csv_path),
            "n_records": len(records),
        },
    )
    print(f"Wrote {len(records)} sealed records to {jsonl_path} and {csv_path}")


if __name__ == "__main__":
    main()
