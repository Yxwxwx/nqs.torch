"""M3 development grid selection and M4 confirmation lock generator for NWO Phase 0.

Reads ONLY development readout summaries (never FCI or blind audit streams).
"""

from __future__ import annotations

import argparse
import itertools
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .common import CASE_SPECS, atomic_write_json, file_sha256, git_head_sha

GRID_AXES: dict[str, list[tuple[str, list[Any]]]] = {
    "nwo": [
        ("downshift_Eh", [0.0, 0.2]),
        ("lr", [0.2, 0.8]),
        ("refresh_period", [0, 40]),
    ],
    "ritz": [
        ("coefficient_period", [5, 10]),
        ("lr", [0.2, 0.8]),
        ("relative_ridge", [0.002, 0.01]),
    ],
    "nes": [
        ("diag_shift", [0.001, 0.01]),
        ("guide_strength", [0.001, 0.01]),
        ("lr", [0.05, 0.2]),
    ],
}


def enumerate_candidates(arm: str) -> list[dict[str, Any]]:
    """Enumerate 8 candidates with sorted axis names, last axis varying fastest (phase0.toml)."""
    axes = sorted(GRID_AXES[arm], key=lambda kv: kv[0])
    names = [k for k, _ in axes]
    vals = [v for _, v in axes]
    out = []
    for idx, combo in enumerate(itertools.product(*vals)):
        cfg = {"arm": arm, "id": f"{arm}-{idx:02d}"}
        for k, v in zip(names, combo, strict=True):
            cfg[k] = v
        if arm == "nwo":
            cfg["relative_ridge"] = 0.002
        out.append(cfg)
    return out


def score_candidate_runs(
    run_summaries: list[dict[str, Any]], expected_attempts: int, n_roots: int
) -> dict[str, Any]:
    """Rank candidate strictly on dev A/B readout summaries (never FCI)."""
    valid_res = []
    valid_trace = []
    total_seconds = 0.0
    valid_count = 0

    for summ in run_summaries:
        total_seconds += float(summ.get("wall_s", 0.0))
        if summ.get("status") != "complete":
            continue
        if int(summ.get("last_attempt") or -1) != int(expected_attempts):
            continue
        seals = summ.get("sealed_checkpoints", [])
        final_seal = next((s for s in seals if int(s["attempt"]) == int(expected_attempts)), None)
        if final_seal is None:
            continue
        if int(final_seal.get("effective_rank", 0)) < n_roots:
            continue
        res = final_seal.get("residuals_Eh", [])
        eng = final_seal.get("energies_Eh", [])
        if len(res) < n_roots or len(eng) < n_roots:
            continue
        if not (all(np.isfinite(res)) and all(np.isfinite(eng))):
            continue
        valid_count += 1
        valid_res.append(float(np.max(res)))
        valid_trace.append(float(np.sum(eng)))

    return {
        "valid_count": valid_count,
        "median_max_residual": float(np.median(valid_res)) if valid_res else float("inf"),
        "median_trace": float(np.median(valid_trace)) if valid_trace else float("inf"),
        "total_seconds": total_seconds,
    }


def rank_candidates(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort by (valid_count desc, median_max_residual asc, median_trace asc, total_seconds asc, id asc)."""
    return sorted(
        scored,
        key=lambda r: (
            -int(r["metrics"]["valid_count"]),
            float(r["metrics"]["median_max_residual"]),
            float(r["metrics"]["median_trace"]),
            float(r["metrics"]["total_seconds"]),
            str(r["candidate"]["id"]),
        ),
    )


def build_confirmation_lock(
    *,
    case_id: str,
    input_dir: Path,
    selected_arms: dict[str, dict[str, Any]],
    out_path: Path,
    m3_attempts: int = 80,
    m3_seconds: int = 300,
    m4_attempts: int = 120,
    m4_seconds: int = 600,
    m4_soft_seconds: int = 540,
) -> dict[str, Any]:
    spec = CASE_SPECS[case_id]
    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    payload = {
        "version": 1,
        "case_id": case_id,
        "git_head": git_head_sha(),
        "input_dir": str(input_dir),
        "input_npz": str(input_dir / "input.npz"),
        "input_npz_sha256": file_sha256(input_dir / "input.npz"),
        "reference_pt": str(input_dir / "reference.pt"),
        "reference_pt_sha256": file_sha256(input_dir / "reference.pt"),
        "reference_digest": manifest["reference"]["digest"],
        "hamiltonian_digest": manifest["reference"]["hamiltonian_digest"],
        "n_roots": len(spec["roots"]),
        "width": 32,
        "sets": 3,
        "head_seed_stride": 1000,
        "arm_order": ["nwo", "ritz", "nes"],
        "arms": selected_arms,
        "m3": {
            "attempts": int(m3_attempts),
            "checkpoints": [40, int(m3_attempts)],
            "soft_seconds": int(m3_seconds - 30),
            "seconds": int(m3_seconds),
        },
        "m4": {
            "seeds": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
            "attempts": int(m4_attempts),
            "checkpoints": [20, 40, 80, int(m4_attempts)],
            "soft_seconds": int(m4_soft_seconds),
            "seconds": int(m4_seconds),
            "max_gap_error_mEh": 1.0,
            "max_root_error_mEh": 1.6,
            "max_residual_mEh": 10.0,
            "max_spin_defect": 1e-7,
            "min_principal_cosine_sq": 0.99,
            "online_gap_halfwidth_mEh": 0.5,
            "online_upper_residual_mEh": 10.0,
            "min_success": 8,
            "max_success_deficit": 1,
            "max_capped_mean_ratio": 1.2,
            "paired_bootstrap": 10000,
            "bootstrap_seed": 20261221,
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["lock_digest"] = sha256(raw).hexdigest()
    atomic_write_json(out_path, payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, choices=sorted(CASE_SPECS))
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--m3-root", type=Path, required=True)
    ap.add_argument("--out-lock", type=Path, required=True)
    ap.add_argument("--attempts", type=int, default=80)
    args = ap.parse_args()

    n_roots = len(CASE_SPECS[args.case]["roots"])
    selected: dict[str, dict[str, Any]] = {}
    selection_report: dict[str, Any] = {}

    for arm in ("nwo", "ritz", "nes"):
        cands = enumerate_candidates(arm)
        scored = []
        for cand in cands:
            cid = cand["id"]
            summaries = []
            for seed in (11, 12, 13):
                sp = args.m3_root / arm / cid / str(seed) / "run_summary.json"
                if sp.exists():
                    summaries.append(json.loads(sp.read_text(encoding="utf-8")))
            if summaries:
                m = score_candidate_runs(summaries, args.attempts, n_roots)
                scored.append({"candidate": cand, "n_seeds": len(summaries), "metrics": m})
        ranked = rank_candidates(scored)
        selection_report[arm] = ranked
        if not ranked or ranked[0]["metrics"]["valid_count"] == 0:
            selected[arm] = {"status": "no_valid_config"}
        else:
            selected[arm] = ranked[0]["candidate"]

    atomic_write_json(args.m3_root / "selection_report.json", selection_report)
    lock = build_confirmation_lock(
        case_id=args.case,
        input_dir=args.input_dir,
        selected_arms=selected,
        out_path=args.out_lock,
    )
    print(json.dumps({"lock_digest": lock["lock_digest"], "selected": selected}, indent=2))


if __name__ == "__main__":
    main()
