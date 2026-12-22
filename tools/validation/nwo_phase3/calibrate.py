"""Phase 3 equal-budget hyperparameter calibration on tuning seeds (411, 423).

Never reads DMRG reference energies. Scores candidates strictly on independent B
Rayleigh energy sum (with C upper bound tie-breaker) after discarding rank-lost or
unresolved candidates.
"""

from __future__ import annotations

import argparse
import copy
import json
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from tools.validation.nwo_phase0.common import atomic_write_json

from .audit import audit_checkpoint
from .cli import _build_nes_runner_from_cfg, _build_nwo_trainer_from_cfg
from .nes_runner import run_nes_segment
from .runner import run_nwo_segment


def run_calibration(
    *,
    design_path: Path,
    input_dir: Path,
    out_dir: Path,
    family: str,
    candidate_idx: int | None = None,
) -> dict[str, Any]:
    """Run equal-budget calibration trials for ``family in ('nwo', 'nes')``."""
    cfg_base = json.loads(design_path.read_text(encoding="utf-8"))
    cal = cfg_base["calibration"]
    seeds = [int(s) for s in cfg_base["design"]["tuning_seeds"]]
    attempts = int(cal["attempts"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compact independent calibration audit (smaller group count than 4000-step final blind audit
    # so calibration stays fast while remaining 100% independent of training and DMRG).
    cal_audit_cfg = copy.deepcopy(cfg_base["audit"])
    cal_audit_cfg["outer_per_group"] = 1024
    cal_audit_cfg["groups"] = {
        "M": 4,
        "M_repeat": 4,
        "A1": 4,
        "A1_repeat": 4,
        "A2": 4,
        "B": 8,
        "C": 8,
    }
    cal_audit_cfg["holdout_a2_groups"] = 2

    if family == "nwo":
        grid = [
            {"id": f"nwo_c{i}", "target": tgt, "lr": float(lr)}
            for i, (tgt, lr) in enumerate(product(cal["nwo_target"], cal["nwo_lr"]))
        ]
    elif family == "nes":
        grid = [
            {"id": f"nes_c{i}", "diag_shift": float(ds), "lr": float(lr)}
            for i, (ds, lr) in enumerate(product(cal["nes_diag_shift"], cal["nes_lr"]))
        ]
    else:
        raise ValueError(f"Unknown family: {family!r}")

    selected_grid = [grid[candidate_idx]] if candidate_idx is not None else grid
    records: list[dict[str, Any]] = []
    t_fam0 = perf_counter()

    for cand in selected_grid:
        cid = cand["id"]
        cfg = copy.deepcopy(cfg_base)
        if family == "nwo":
            cfg["nwo"]["target"] = cand["target"]
            cfg["nwo"]["lr"] = cand["lr"]
        else:
            cfg["nes"]["diag_shift"] = cand["diag_shift"]
            cfg["nes"]["lr"] = cand["lr"]

        seed_recs: list[dict[str, Any]] = []
        for seed in seeds:
            sub = out_dir / cid / f"seed_{seed}"
            sub.mkdir(parents=True, exist_ok=True)
            t0 = perf_counter()
            if family == "nwo":
                tr, _ = _build_nwo_trainer_from_cfg(
                    input_dir, cfg, arm="sds", seed=seed, device=dev
                )
                train_sum = run_nwo_segment(
                    tr,
                    out_dir=sub,
                    total_attempts=attempts,
                    save_attempts=(0, attempts),
                    width=int(cfg["model"]["width"]),
                    sets=int(cfg["model"]["sets"]),
                    checkpoint_every=attempts,
                )
                aud = audit_checkpoint(
                    input_dir=input_dir,
                    checkpoint_path=sub / "final_checkpoint.pt",
                    arm="sds",
                    seed=seed,
                    audit_cfg=cal_audit_cfg,
                    action_cfg=cfg["action"],
                    out_dir=sub / "audit",
                    width=int(cfg["model"]["width"]),
                    sets=int(cfg["model"]["sets"]),
                    stream_tag=f"p3_cal_{cid}",
                    device=dev,
                )
                blk = aud["result"]["primary"]
            else:
                nes = _build_nes_runner_from_cfg(input_dir, cfg, seed=seed, device=dev)
                train_sum = run_nes_segment(
                    nes,
                    out_dir=sub,
                    total_attempts=attempts,
                    save_attempts=(0, attempts),
                    checkpoint_every=attempts,
                )
                aud = audit_checkpoint(
                    input_dir=input_dir,
                    checkpoint_path=sub / "final_checkpoint.pt",
                    arm="nes",
                    seed=seed,
                    audit_cfg=cal_audit_cfg,
                    action_cfg=cfg["action"],
                    out_dir=sub / "audit",
                    width=int(cfg["model"]["width"]),
                    sets=int(cfg["model"]["sets"]),
                    stream_tag=f"p3_cal_{cid}",
                    device=dev,
                )
                blk = aud["result"]

            e_b = blk.get("B_energies_Eh")
            e_sum = None if e_b is None else float(sum(e_b))
            e_se = blk.get("B_energy_se_Eh")
            e_sum_se = None if e_se is None else float(np.sqrt(np.sum(np.asarray(e_se) ** 2)))
            seed_recs.append(
                {
                    "seed": seed,
                    "status": blk.get("status"),
                    "reason": blk.get("reason"),
                    "accepted_steps": train_sum["accepted_steps"],
                    "B_energies_Eh": e_b,
                    "B_energy_sum_Eh": e_sum,
                    "B_energy_sum_se_Eh": e_sum_se,
                    "U_C_mEh": blk.get("U_C_mEh"),
                    "seconds": perf_counter() - t0,
                }
            )

        valid = [r for r in seed_recs if r["status"] == "ok" and r["B_energy_sum_Eh"] is not None]
        mean_sum = (
            float(np.mean([r["B_energy_sum_Eh"] for r in valid]))
            if len(valid) == len(seeds)
            else None
        )
        ucs = [r["U_C_mEh"] for r in valid if r["U_C_mEh"] is not None]
        mean_uc = float(np.mean(ucs)) if len(ucs) == len(seeds) else None
        rec = {
            "candidate": cand,
            "all_valid": bool(len(valid) == len(seeds)),
            "mean_B_energy_sum_Eh": mean_sum,
            "mean_U_C_mEh": mean_uc,
            "seeds": seed_recs,
        }
        records.append(rec)
        atomic_write_json(out_dir / f"{cid}_result.json", rec)

    # Pick winner among all_valid candidates by lowest mean_B_energy_sum_Eh (tie-break U_C, then id).
    valid_cands = [r for r in records if r["all_valid"] and r["mean_B_energy_sum_Eh"] is not None]
    winner = None
    if valid_cands:
        valid_cands.sort(
            key=lambda r: (
                r["mean_B_energy_sum_Eh"],
                float("inf") if r["mean_U_C_mEh"] is None else r["mean_U_C_mEh"],
                r["candidate"]["id"],
            )
        )
        winner = valid_cands[0]["candidate"]

    out_payload = {
        "schema": "nwo.phase3.calibration.v1",
        "family": family,
        "attempts": attempts,
        "tuning_seeds": seeds,
        "winner": winner,
        "records": records,
        "total_seconds": perf_counter() - t_fam0,
    }
    tag_out = (
        f"calibration_{family}.json"
        if candidate_idx is None
        else f"calibration_{family}_c{candidate_idx}.json"
    )
    atomic_write_json(out_dir / tag_out, out_payload)
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--family", choices=["nwo", "nes"], required=True)
    parser.add_argument("--candidate-idx", type=int, default=None)
    args = parser.parse_args()
    res = run_calibration(
        design_path=args.design,
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        family=args.family,
        candidate_idx=args.candidate_idx,
    )
    print(
        json.dumps(
            {"family": args.family, "winner": res["winner"], "total_s": res["total_seconds"]},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
