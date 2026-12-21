"""Unified M3/M4 trajectory runner for NWO, same-reference Direct Ritz, and native guided NES.

Never imports judge.py, PySCF FCI, or any *_expected.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from nqs_torch.estimator import readout_nwo_ab_panels
from nqs_torch.models import StateCollection

from .block import DirectRitzTrainer, NativeNESRunner, NWOBlockTrainer, readout_nes_ab_panels
from .common import (
    CASE_SPECS,
    atomic_torch_save,
    atomic_write_json,
    build_distinct_spin_heads,
    compute_pilot_log_scales,
    explicit_solver_budget_bytes,
    git_head_sha,
    load_hamiltonian_from_npz,
    model_parameter_digest,
)
from .panels import draw_ab_audit_panels
from .prepare import load_reference


def _seal_checkpoint(
    H,
    ref,
    family: StateCollection,
    *,
    arm: str,
    case_id: str,
    seed: int,
    attempt: int,
    panel_size_joint: int,
    stream_prefix: str,
    log_scales: torch.Tensor | None,
    out_dir: Path,
    wall_s_before: float,
    device: torch.device,
) -> tuple[dict[str, Any], float]:
    t0 = perf_counter()
    n_roots = family.n_states
    panels_a, panels_b, p_keys = draw_ab_audit_panels(
        H,
        ref,
        case_id=case_id,
        seed=seed,
        attempt=attempt,
        panel_size=panel_size_joint,
        panels_a=4,
        panels_b=8,
        stream_prefix=stream_prefix,
        device=device,
    )
    if arm in ("nwo", "ritz"):
        assert log_scales is not None
        rd = readout_nwo_ab_panels(
            H,
            reference=ref,
            states=family,
            log_scales=log_scales,
            n_roots=n_roots,
            panels_a=panels_a,
            panels_b=panels_b,
            rank_tol=1e-10,
            confidence=0.95,
        )
        nes_shifts = None
    else:
        rd = readout_nes_ab_panels(
            H,
            ref,
            family,
            n_roots=n_roots,
            panels_a=panels_a,
            panels_b=panels_b,
            rank_tol=1e-10,
            confidence=0.95,
        )
        nes_shifts = rd["global_shifts"]

    readout_s = perf_counter() - t0
    snap_path = out_dir / f"snapshot_{attempt:04d}.pt"
    atomic_torch_save(
        snap_path,
        {
            "arm": arm,
            "case_id": case_id,
            "seed": seed,
            "attempt": attempt,
            "model_state_dict": {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in family.state_dict().items()
            },
            "model_digest": model_parameter_digest(family),
            "log_scales": None if log_scales is None else log_scales.detach().cpu(),
            "nes_global_shifts": nes_shifts,
            "a_coefficients": rd["result"].coefficients.detach().cpu(),
            "b_energies_Eh": rd["energies_Eh"],
            "b_gaps_Eh": rd["gaps_Eh"],
            "b_residuals_Eh": rd["residuals_Eh"],
            "moments_a": tuple(t.detach().cpu() for t in rd["moments_a"]),
            "moments_b": tuple(t.detach().cpu() for t in rd["moments_b"]),
            "panel_keys": p_keys,
        },
    )
    summary = {
        "attempt": attempt,
        "snapshot": str(snap_path),
        "wall_s_at_seal": wall_s_before + readout_s,
        "readout_seconds": readout_s,
        "energies_Eh": rd["energies_Eh"],
        "gaps_Eh": rd["gaps_Eh"],
        "residuals_Eh": rd["residuals_Eh"],
        "effective_rank": rd["effective_rank"],
        "anti_hermitian_error": rd["anti_hermitian_error"],
        "orthogonality_drift": rd["orthogonality_drift"],
        "ci_valid": rd["ci_valid"],
        "ci_reasons": rd["ci_reasons"],
        "gap_half_mEh": None
        if rd["max_gap_halfwidth_Eh"] is None
        else 1e3 * float(rd["max_gap_halfwidth_Eh"]),
        "res_upper_mEh": None
        if rd["max_residual_upper_Eh"] is None
        else 1e3 * float(rd["max_residual_upper_Eh"]),
        "raw_diagnostic": rd["raw_diagnostic"],
    }
    return summary, readout_s


def run_trajectory(
    *,
    stage: str,
    case_id: str,
    arm: str,
    seed: int,
    cfg: dict[str, Any],
    input_dir: Path,
    out_dir: Path,
    lock_digest: str,
    attempts: int,
    checkpoints: list[int],
    soft_seconds: float,
    hard_seconds: float,
    device_str: str = "auto",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    t_wall0 = perf_counter()
    spec = CASE_SPECS[case_id]
    n_roots = len(spec["roots"])
    b_per_head = int(spec["b"])
    b_joint = n_roots * b_per_head
    width = int(cfg.get("width", 32))
    sets = int(cfg.get("sets", 3))
    stride = int(cfg.get("head_seed_stride", 1000))
    stream_prefix = "dev" if stage.upper() == "M3" else "audit"

    H = load_hamiltonian_from_npz(input_dir / "input.npz")
    ref = load_reference(input_dir / "reference.pt", H.space, device=dev)
    family = build_distinct_spin_heads(
        H.space, n_roots, seed, width=width, sets=sets, head_seed_stride=stride, device=dev
    )
    init_digest = model_parameter_digest(family)
    solver_cap = explicit_solver_budget_bytes(dev)

    status = "complete"
    reason = ""
    last_sealed_attempt: int | None = None
    sealed_list: list[dict[str, Any]] = []
    step_log_path = out_dir / "steps.jsonl"
    prep_seconds = 0.0
    log_scales = None

    try:
        if arm in ("nwo", "ritz"):
            downshift = float(cfg.get("downshift_Eh", 0.0)) if arm == "nwo" else 0.0
            block0 = ref.initial(n_roots=n_roots, downshift=downshift)
            if arm == "nwo":
                probe = ref.check_negative_curvature_probe(H, block0)
                if probe["negative_curvature"]:
                    raise RuntimeError("negative_curvature_initial_probe")
            log_scales, pilot_norms, pilot_info = compute_pilot_log_scales(
                H,
                ref,
                block0,
                family,
                case_id=case_id,
                seed=seed,
                exact=False,
                panel_size=b_per_head,
                pilot_panels=int(cfg.get("scale_pilot_panels", 2)),
                scale_denom_Eh=float(cfg.get("scale_denominator_Eh", 1.0)),
                device=dev,
            )
            if arm == "nwo":
                trainer: Any = NWOBlockTrainer(
                    H,
                    ref,
                    block0,
                    family,
                    log_scales,
                    pilot_norms,
                    case_id=case_id,
                    seed=seed,
                    exact=False,
                    b_per_head=b_per_head,
                    lr=float(cfg["lr"]),
                    relative_ridge=float(cfg.get("relative_ridge", 0.002)),
                    refresh_period=int(cfg.get("refresh_period", 0)),
                    solver_budget_bytes=solver_cap,
                    device=dev,
                )
            else:
                trainer = DirectRitzTrainer(
                    H,
                    ref,
                    block0,
                    family,
                    log_scales,
                    pilot_norms,
                    case_id=case_id,
                    seed=seed,
                    exact=False,
                    b_joint=b_joint,
                    lr=float(cfg["lr"]),
                    relative_ridge=float(cfg.get("relative_ridge", 0.002)),
                    coefficient_period=int(cfg.get("coefficient_period", 5)),
                    solver_budget_bytes=solver_cap,
                    device=dev,
                )
        elif arm == "nes":
            trainer = NativeNESRunner(
                H,
                family,
                case_id=case_id,
                seed=seed,
                exact=False,
                b_tuples=b_per_head,
                lr=float(cfg["lr"]),
                diag_shift=float(cfg["diag_shift"]),
                guide_strength=float(cfg["guide_strength"]),
                solver_budget_bytes=solver_cap,
                device=dev,
            )
        else:
            raise ValueError(f"unknown arm: {arm}")

        prep_seconds = perf_counter() - t_wall0
        ckpt_set = set(int(c) for c in checkpoints)

        with step_log_path.open("w", encoding="utf-8") as log_f:
            for att in range(1, int(attempts) + 1):
                elapsed = perf_counter() - t_wall0
                if elapsed >= float(soft_seconds):
                    status = "soft_stop" if last_sealed_attempt is not None else "failed"
                    reason = (
                        "soft_time_limit" if status == "soft_stop" else "soft_timeout_before_seal"
                    )
                    break

                rec = trainer.step()
                row: dict[str, Any] = {
                    "attempt": rec.attempt,
                    "loss": rec.loss,
                    "physical_energy": rec.physical_energy,
                    "d_norm": rec.d_norm,
                    "realized_displacement": rec.realized_displacement,
                    "eta_eff": rec.eta_eff,
                    "seconds": rec.seconds,
                    "wall_s": perf_counter() - t_wall0,
                    "diagnostics": rec.diagnostics,
                }

                if att in ckpt_set:
                    seal_info, _ = _seal_checkpoint(
                        H,
                        ref,
                        family,
                        arm=arm,
                        case_id=case_id,
                        seed=seed,
                        attempt=att,
                        panel_size_joint=b_joint,
                        stream_prefix=stream_prefix,
                        log_scales=log_scales,
                        out_dir=out_dir,
                        wall_s_before=perf_counter() - t_wall0,
                        device=dev,
                    )
                    sealed_list.append(seal_info)
                    last_sealed_attempt = att
                    row["sealed"] = {
                        "attempt": att,
                        "energies_Eh": seal_info["energies_Eh"],
                        "residuals_Eh": seal_info["residuals_Eh"],
                        "ci_valid": seal_info["ci_valid"],
                        "readout_seconds": seal_info["readout_seconds"],
                    }

                if arm == "nwo":
                    ref_info = trainer.maybe_refresh(
                        total_attempts=int(attempts), panel_size_joint=b_joint
                    )
                    if ref_info.get("triggered"):
                        row["refresh"] = ref_info
                        if ref_info.get("status") == "negative_curvature":
                            status = "failed"
                            reason = "negative_curvature_after_refresh"
                            log_f.write(json.dumps(row, allow_nan=False) + "\n")
                            log_f.flush()
                            break

                log_f.write(json.dumps(row, allow_nan=False) + "\n")
                log_f.flush()

                if (perf_counter() - t_wall0) > float(hard_seconds):
                    status = "failed"
                    reason = "hard_time_limit_exceeded"
                    break

    except Exception as exc:
        status = "failed"
        reason = f"{type(exc).__name__}: {exc}"

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_alloc = int(torch.cuda.max_memory_allocated(dev))
        peak_res = int(torch.cuda.max_memory_reserved(dev))
        gpu_name = torch.cuda.get_device_name(dev)
    else:
        peak_alloc = peak_res = 0
        gpu_name = "cpu"

    wall_total = perf_counter() - t_wall0
    if status in ("complete", "soft_stop") and wall_total > float(hard_seconds):
        status = "failed"
        reason = "hard_time_limit_exceeded"
    if status == "complete" and last_sealed_attempt != int(attempts):
        status = "failed"
        reason = "missing_final_checkpoint"

    summary = {
        "stage": stage,
        "lock": lock_digest,
        "case_id": case_id,
        "arm": arm,
        "seed": seed,
        "config": cfg,
        "git_head": git_head_sha(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "device": str(dev),
        "gpu_name": gpu_name,
        "dtype": "float64",
        "init_model_digest": init_digest,
        "prep_seconds": prep_seconds,
        "wall_s": wall_total,
        "peak_memory_allocated_bytes": peak_alloc,
        "peak_memory_reserved_bytes": peak_res,
        "status": status,
        "reason": reason,
        "last_attempt": last_sealed_attempt,
        "sealed_checkpoints": sealed_list,
    }
    atomic_write_json(out_dir / "run_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("M3", "M4"))
    ap.add_argument("--case", required=True, choices=sorted(CASE_SPECS))
    ap.add_argument("--arm", required=True, choices=("nwo", "ritz", "nes"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config-json", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if args.stage == "M4":
        if args.config_json is not None:
            raise ValueError("M4 forbids --config-json overrides; use the frozen lock config")
        if str(lock.get("case_id")) != args.case:
            raise ValueError(f"M4 lock case_id={lock.get('case_id')!r} != --case {args.case!r}")
        if args.seed not in [int(s) for s in lock["m4"]["seeds"]]:
            raise ValueError(f"M4 seed {args.seed} is not in lock['m4']['seeds']")
        from hashlib import sha256

        bare = {k: v for k, v in lock.items() if k != "lock_digest"}
        raw = json.dumps(bare, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if sha256(raw).hexdigest() != lock.get("lock_digest"):
            raise ValueError("M4 lock_digest verification failed")
        cfg = lock["arms"][args.arm]
    elif args.config_json is not None:
        cfg = json.loads(args.config_json)
    else:
        cfg = lock["arms"][args.arm]
    stage_cfg = lock["m3"] if args.stage == "M3" else lock["m4"]

    summary = run_trajectory(
        stage=args.stage,
        case_id=args.case,
        arm=args.arm,
        seed=args.seed,
        cfg=cfg,
        input_dir=Path(lock["input_dir"]),
        out_dir=args.out,
        lock_digest=lock["lock_digest"],
        attempts=int(stage_cfg["attempts"]),
        checkpoints=list(stage_cfg["checkpoints"]),
        soft_seconds=float(stage_cfg["soft_seconds"]),
        hard_seconds=float(stage_cfg["seconds"]),
        device_str=args.device,
    )
    print(
        json.dumps(
            {
                "arm": summary["arm"],
                "seed": summary["seed"],
                "status": summary["status"],
                "reason": summary["reason"],
                "last_attempt": summary["last_attempt"],
                "wall_s": summary["wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
