"""Unified Phase 3 CLI: prepare, pilot, train, resume, audit, compare, lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import torch

from tools.validation.nwo_phase0.common import atomic_write_json
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase2.fe_preflight import DEFAULT_FCIDUMP

from .audit import audit_checkpoint
from .compare import build_scorecard
from .lock import build_production_lock, load_and_verify_lock
from .nes_runner import Phase3NESRunner, run_nes_segment
from .prepare import estimate_anchor_kzz, prepare_fe20_input
from .runner import Phase3NWOTrainer, compute_phase3_pilot_scales, run_nwo_segment


def _build_nwo_trainer_from_cfg(
    input_dir: Path,
    cfg: dict[str, Any],
    *,
    arm: str,
    seed: int,
    device: torch.device,
) -> tuple[Phase3NWOTrainer, dict[str, Any]]:
    spec, _, H, ref, anchor, block0 = load_case_bundle(input_dir, device=device)
    kzz_path = input_dir / "anchor_kzz.json"
    if kzz_path.exists():
        kzz = json.loads(kzz_path.read_text(encoding="utf-8"))
    else:
        kzz = estimate_anchor_kzz(H, spec, ref, anchor, n_groups=4, n_outer=1024, device=device)
        atomic_write_json(kzz_path, kzz)

    m_cfg = cfg["model"]
    n_cfg = cfg["nwo"]
    a_cfg = cfg["action"]
    au_cfg = cfg["audit"]
    fam = build_case_spin_heads(
        H.space,
        spec,
        seed,
        width=int(m_cfg["width"]),
        sets=int(m_cfg["sets"]),
        device=device,
    )
    ell, _, pilot_scale_info = compute_phase3_pilot_scales(
        spec,
        ref,
        anchor,
        fam,
        seed=seed,
        pilot_rel_norm=float(n_cfg.get("pilot_rel_norm", 0.1)),
        device=device,
    )
    trainer = Phase3NWOTrainer(
        spec,
        H,
        ref,
        anchor,
        block0,
        fam,
        ell,
        arm=arm,
        seed=seed,
        anchor_kzz=kzz,
        target=str(n_cfg.get("target", "galerkin")),
        response_shift=str(n_cfg.get("response_shift", "guarded_ladder")),
        ladder_Eh=n_cfg.get("ladder_Eh", [0.0, 0.05, 0.15, 0.3, 0.6, 1.0]),
        train_outer=int(n_cfg["outer"]),
        action_method=str(a_cfg["method"]),
        threshold=float(a_cfg["threshold_Eh"]),
        train_weak_draws=int(a_cfg["train_weak_draws"]),
        forward_chunk=int(a_cfg.get("forward_chunk", 1024)),
        lr=float(n_cfg["lr"]),
        relative_ridge=float(n_cfg.get("relative_ridge", 0.002)),
        damping_denom=int(n_cfg.get("damping_denom", 256)),
        min_ridge=float(n_cfg.get("min_ridge", 1e-12)),
        max_param_step=float(n_cfg.get("max_param_step", 1.2)),
        max_rel_tangent_step=float(n_cfg.get("max_rel_tangent_step", 0.33)),
        check_period=int(n_cfg.get("check_period", 5)),
        check_scales=n_cfg.get("check_scales", [1.0, 0.5, 0.25]),
        check_groups=int(n_cfg.get("check_groups", 4)),
        check_outer=int(n_cfg.get("check_outer", 256)),
        refresh_period=int(n_cfg.get("refresh_period", 100)),
        refresh_groups=int(n_cfg.get("refresh_groups", 4)),
        refresh_outer=int(n_cfg.get("refresh_outer", 1024)),
        rank_tol=float(au_cfg.get("rank_rtol", 1e-10)),
        guard_tol=float(au_cfg.get("guard_Eh", 1e-7)),
        cluster_tol=float(au_cfg.get("cluster_Eh", 1e-3)),
        secondary_min_gap=float(au_cfg.get("secondary_min_gap_Eh", 1e-6)),
        anchor_cache_max_entries=int(n_cfg.get("anchor_cache_max_entries", 131072)),
        device=device,
    )
    return trainer, pilot_scale_info


def _build_nes_runner_from_cfg(
    input_dir: Path,
    cfg: dict[str, Any],
    *,
    seed: int,
    device: torch.device,
) -> Phase3NESRunner:
    spec, _, H, _, _, _ = load_case_bundle(input_dir, device=device)
    m_cfg = cfg["model"]
    b_cfg = cfg["nes"]
    a_cfg = cfg["action"]
    return Phase3NESRunner(
        spec,
        H,
        seed=seed,
        width=int(m_cfg["width"]),
        sets=int(m_cfg["sets"]),
        n_tuples=int(b_cfg["tuples"]),
        n_chains=int(b_cfg["chains"]),
        sweep_size=int(b_cfg["sweep_size"]),
        n_discard=int(b_cfg["discard"]),
        lr=float(b_cfg["lr"]),
        diag_shift=float(b_cfg["diag_shift"]),
        max_displacement=float(b_cfg["max_displacement"]),
        action_method=str(a_cfg["method"]),
        threshold=float(a_cfg["threshold_Eh"]),
        train_weak_draws=int(a_cfg["train_weak_draws"]),
        chunk_size=int(a_cfg.get("forward_chunk", 1024)),
        device=device,
    )


def _cmd_prepare(args: argparse.Namespace) -> None:
    res = prepare_fe20_input(
        fcidump_path=args.fcidump,
        out_dir=args.out_dir,
        reuse_dir=args.reuse_dir,
    )
    print(json.dumps(res, indent=2), flush=True)


def _cmd_train(args: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.lock is not None:
        lock_data = load_and_verify_lock(args.lock, arm=args.arm, seed=args.seed)
        cfg = lock_data["resolved_config"]
        input_dir = Path(lock_data["input_manifest_path"]).parent
        total_attempts = int(cfg["design"]["attempts"])
        save_attempts = [int(v) for v in cfg["design"]["save"]]
    else:
        if args.design is None or args.input_dir is None:
            raise ValueError("Provide either --lock or (--design and --input-dir)")
        cfg = json.loads(args.design.read_text(encoding="utf-8"))
        input_dir = args.input_dir
        total_attempts = int(args.attempts or cfg["design"]["attempts"])
        save_attempts = [v for v in cfg["design"]["save"] if v <= total_attempts]
        if total_attempts not in save_attempts:
            save_attempts.append(total_attempts)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    t0 = perf_counter()
    if args.arm == "nes":
        runner = _build_nes_runner_from_cfg(input_dir, cfg, seed=args.seed, device=dev)
        summary = run_nes_segment(
            runner,
            out_dir=args.out_dir,
            total_attempts=total_attempts,
            save_attempts=save_attempts,
            max_segment_attempts=args.segment_attempts,
            checkpoint_every=args.checkpoint_every,
        )
    else:
        trainer, scale_info = _build_nwo_trainer_from_cfg(
            input_dir, cfg, arm=args.arm, seed=args.seed, device=dev
        )
        atomic_write_json(args.out_dir / "pilot_scales.json", scale_info)
        summary = run_nwo_segment(
            trainer,
            out_dir=args.out_dir,
            total_attempts=total_attempts,
            save_attempts=save_attempts,
            width=int(cfg["model"]["width"]),
            sets=int(cfg["model"]["sets"]),
            max_segment_attempts=args.segment_attempts,
            checkpoint_every=args.checkpoint_every,
        )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        summary["peak_memory_mib"] = {
            "allocated": float(torch.cuda.max_memory_allocated(dev) / (1024**2)),
            "reserved": float(torch.cuda.max_memory_reserved(dev) / (1024**2)),
        }
    summary["command_wall_s"] = perf_counter() - t0
    atomic_write_json(args.out_dir / "last_command_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def _cmd_audit(args: argparse.Namespace) -> None:
    if args.lock is not None:
        lock_data = load_and_verify_lock(args.lock, seed=args.seed)
        cfg = lock_data["resolved_config"]
        input_dir = Path(lock_data["input_manifest_path"]).parent
    else:
        cfg = json.loads(args.design.read_text(encoding="utf-8"))
        input_dir = args.input_dir
    res = audit_checkpoint(
        input_dir=input_dir,
        checkpoint_path=args.checkpoint,
        arm=args.arm,
        seed=args.seed,
        audit_cfg=cfg["audit"],
        action_cfg=cfg["action"],
        out_dir=args.out_dir,
        width=int(cfg["model"]["width"]),
        sets=int(cfg["model"]["sets"]),
        stream_tag=args.stream_tag,
    )
    print(
        json.dumps(
            {
                "arm": res["arm"],
                "seed": res["seed"],
                "status": res["result"].get("status"),
                "audit_seconds": res["audit_seconds"],
                "peak_memory_mib": res["peak_memory_mib"],
            },
            indent=2,
        ),
        flush=True,
    )


def _cmd_compare(args: argparse.Namespace) -> None:
    res = build_scorecard(
        args.run_root,
        seeds=args.seeds,
        arms=args.arms,
        dmrg_ref_path=args.dmrg_ref,
        out_dir=args.out_dir or args.run_root,
    )
    print(json.dumps(res, indent=2), flush=True)


def _cmd_lock(args: argparse.Namespace) -> None:
    cfg = json.loads(args.resolved_config.read_text(encoding="utf-8"))
    pilot = json.loads(args.pilot_report.read_text(encoding="utf-8"))
    calib = (
        json.loads(args.calibration_report.read_text(encoding="utf-8"))
        if args.calibration_report is not None and args.calibration_report.exists()
        else None
    )
    dmrg = (
        json.loads(args.dmrg_protocol.read_text(encoding="utf-8"))
        if args.dmrg_protocol is not None and args.dmrg_protocol.exists()
        else {"status": "pending_external_dmrg"}
    )
    lock_data = build_production_lock(
        lock_id=args.lock_id,
        resolved_config=cfg,
        input_manifest_path=args.input_manifest,
        pilot_report=pilot,
        calibration_report=calib,
        dmrg_protocol=dmrg,
        repo_root=Path.cwd(),
        out_path=args.out,
    )
    print(
        json.dumps(
            {
                "lock_id": lock_data["lock_id"],
                "actual_head": lock_data["actual_head"],
                "resolved_config_sha256": lock_data["resolved_config_sha256"],
                "out": str(args.out),
            },
            indent=2,
        ),
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="nwo_phase3", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare Fe20 input, reference, anchor, and anchor_kzz")
    p_prep.add_argument("--fcidump", type=Path, default=DEFAULT_FCIDUMP)
    p_prep.add_argument("--out-dir", type=Path, default=Path("runs/nwo_phase3/Fe20"))
    p_prep.add_argument("--reuse-dir", type=Path, default=Path("runs/nwo_phase2/Fe20"))
    p_prep.set_defaults(func=_cmd_prepare)

    for cmd_name in ("train", "resume", "pilot"):
        p_tr = sub.add_parser(cmd_name, help=f"Run/resume Phase 3 training ({cmd_name})")
        p_tr.add_argument("--lock", type=Path, default=None)
        p_tr.add_argument("--design", type=Path, default=None)
        p_tr.add_argument("--input-dir", type=Path, default=None)
        p_tr.add_argument("--arm", choices=["sds", "full", "nes"], required=True)
        p_tr.add_argument("--seed", type=int, required=True)
        p_tr.add_argument("--out-dir", type=Path, required=True)
        p_tr.add_argument("--attempts", type=int, default=None)
        p_tr.add_argument("--segment-attempts", type=int, default=None)
        p_tr.add_argument("--checkpoint-every", type=int, default=200)
        p_tr.set_defaults(func=_cmd_train)

    p_au = sub.add_parser("audit", help="Run independent blind audit on a frozen checkpoint")
    p_au.add_argument("--lock", type=Path, default=None)
    p_au.add_argument("--design", type=Path, default=None)
    p_au.add_argument("--input-dir", type=Path, default=None)
    p_au.add_argument("--checkpoint", type=Path, default=None)
    p_au.add_argument("--arm", choices=["sds", "full", "nes", "anchor_only"], required=True)
    p_au.add_argument("--seed", type=int, required=True)
    p_au.add_argument("--out-dir", type=Path, required=True)
    p_au.add_argument("--stream-tag", type=str, default="p3_final_audit")
    p_au.set_defaults(func=_cmd_audit)

    p_cmp = sub.add_parser("compare", help="Compare blind audits with 10k paired bootstrap")
    p_cmp.add_argument("--run-root", type=Path, required=True)
    p_cmp.add_argument("--seeds", type=int, nargs="+", default=[731, 743, 757])
    p_cmp.add_argument("--arms", type=str, nargs="+", default=["sds", "full", "nes"])
    p_cmp.add_argument("--dmrg-ref", type=Path, default=None)
    p_cmp.add_argument("--out-dir", type=Path, default=None)
    p_cmp.set_defaults(func=_cmd_compare)

    p_lk = sub.add_parser("lock", help="Build strict Phase 3 production lock")
    p_lk.add_argument("--lock-id", type=str, required=True)
    p_lk.add_argument("--resolved-config", type=Path, required=True)
    p_lk.add_argument("--input-manifest", type=Path, required=True)
    p_lk.add_argument("--pilot-report", type=Path, required=True)
    p_lk.add_argument("--calibration-report", type=Path, default=None)
    p_lk.add_argument("--dmrg-protocol", type=Path, default=None)
    p_lk.add_argument("--out", type=Path, required=True)
    p_lk.set_defaults(func=_cmd_lock)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
