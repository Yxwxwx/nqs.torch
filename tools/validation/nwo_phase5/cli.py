"""Unified CLI for Phase V · Variational Neural Wave Operator (vNWO)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import VNWODeployState
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import atomic_write_json, model_parameter_digest
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3.nes_runner import Phase3NESRunner
from tools.validation.nwo_phase3_repair.born_audit import Independence
from tools.validation.nwo_phase4_repair.selector import exact_b0_ritz, load_exact_b0_blocks
from tools.validation.nwo_phase5.audit import evaluate_paired_bc_audit
from tools.validation.nwo_phase5.directions import run_m2_fe20_screening, run_m2_w9_mcmc_screening
from tools.validation.nwo_phase5.sampler import select_vnwo_full
from tools.validation.nwo_phase5.trainer import VNWOConfig, VNWOTrainer
from tools.validation.nwo_phase5.transplant import load_historical_head, run_m0_frozen_transplant


def _load_blocks(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arc:
        return {k: np.asarray(arc[k]) for k in arc.files}


def _cmd_m0(args: argparse.Namespace) -> None:
    ckpts: dict[str, Path] = {}
    for item in args.checkpoint:
        tag, path_s = item.split("=", 1)
        ckpts[tag] = Path(path_s)
    res = run_m0_frozen_transplant(
        args.case_dir,
        args.blocks,
        ckpts,
        args.out_dir,
        device=args.device,
        b_groups=args.b_groups,
        b_samples_per_group=args.b_samples,
        c_groups=args.c_groups,
        c_outer_per_group=args.c_outer,
        a_chains=args.a_chains,
        a_keep=args.a_keep,
        weak_draws=args.weak_draws,
        audit_weak_draws=args.audit_weak_draws,
        lock_id=args.lock_id,
    )
    print(json.dumps({"status": "ok", "heads": list(res["heads"].keys())}, indent=2))


def _cmd_m2_w9(args: argparse.Namespace) -> None:
    res = run_m2_w9_mcmc_screening(
        args.w9_dir,
        args.snapshot,
        args.out,
        reps=args.reps,
        g_chains=args.g_chains,
        g_keep=args.g_keep,
        g_burn=args.g_burn,
        g_thin=args.g_thin,
        weak_draws=args.weak_draws,
    )
    for g, info in res["guides"].items():
        print(
            f"W9 {g}: passed={info['passed']} neg_slopes={info['neg_true_slopes']}/{info['reps']} "
            f"med_trace={info['median_trace_gain_mEh']:.6f} mEh med_exc={info['median_exc_gain_mEh']:.6f} mEh"
        )


def _cmd_m2_fe20(args: argparse.Namespace) -> None:
    res = run_m2_fe20_screening(
        args.case_dir,
        args.blocks,
        args.out_dir,
        seed=args.seed,
        guide=args.guide,
        repeats=args.repeats,
        v_groups=args.v_groups,
        v_keep=args.v_keep,
        param_cap=args.param_cap,
        device=args.device,
        lock_id=args.lock_id,
    )
    print(
        json.dumps(
            {
                "seed": args.seed,
                "guide": args.guide,
                "direct_passed": res["direct"]["passed"],
                "direct_n_improved": res["direct"]["n_improved"],
                "direct_median_trace_gain_mEh": res["direct"]["median_trace_gain_mEh"],
                "direct_ext_mass": res["direct"]["external_mass_exc_mean"],
                "use_warmup": res["use_warmup"],
                "final_passed": res["final_passed"],
            },
            indent=2,
        )
    )


def _cmd_m3_train_vnwo(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    spec, _, H, ref, anchor, _ = load_case_bundle(args.case_dir, device=dev)
    blocks = load_exact_b0_blocks(args.blocks, spec.n_roots)
    init_model = None
    init_scales = None
    if args.from_checkpoint is not None:
        init_model, init_scales, _ = load_historical_head(args.from_checkpoint, H, spec, dev)
    cfg = VNWOConfig(
        guide=args.guide,
        micro_steps=args.micro_steps,
        param_cap=args.param_cap,
        tangent_cap=args.tangent_cap,
        warm_enabled=args.warmup,
        tail_reserve_s=args.tail_reserve_s,
    )
    trainer = VNWOTrainer(
        spec,
        H,
        ref,
        anchor,
        blocks,
        seed=args.seed,
        cfg=cfg,
        device=dev,
        lock_id=args.lock_id,
        initial_model=init_model,
        initial_log_scales=init_scales,
    )
    summary = trainer.train_until_budget(
        args.out_dir,
        max_wall_s=args.max_wall_s,
        max_blocks=args.max_blocks,
    )
    atomic_write_json(args.out_dir / "train_summary.json", summary)
    print(json.dumps(summary, indent=2))


def _cmd_m3_train_nes(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    spec, _, H, _, _, _ = load_case_bundle(args.case_dir, device=dev)
    runner = Phase3NESRunner(
        spec,
        H,
        seed=args.seed,
        width=args.width,
        sets=args.sets,
        n_tuples=args.n_tuples,
        n_chains=args.n_chains,
        sweep_size=args.sweep_size,
        n_discard=args.n_discard,
        lr=args.lr,
        diag_shift=args.diag_shift,
        max_displacement=args.max_displacement,
        action_method="semistochastic",
        threshold=0.02,
        train_weak_draws=128,
        device=dev,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    latest = args.out_dir / "latest_checkpoint.pt"
    if latest.exists():
        runner.load_checkpoint(latest)
    elif args.from_checkpoint is not None:
        runner.load_checkpoint(args.from_checkpoint)

    t0 = perf_counter()
    marks = (300.0, 600.0, 1080.0, 1200.0)
    saved: set[float] = set()
    steps_path = args.out_dir / "steps.jsonl"
    if runner.attempt == 0 or args.from_checkpoint is not None:
        runner.save_checkpoint(args.out_dir / "nes_0000s.pt")

    with steps_path.open("a", encoding="utf-8") as fh:
        while (perf_counter() - t0) < (args.max_wall_s - 20.0):
            rec = runner.step()
            el = perf_counter() - t0
            rec["elapsed_wall_s"] = el
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            for mk in marks:
                if mk not in saved and el >= mk:
                    runner.save_checkpoint(args.out_dir / f"nes_{int(mk):04d}s.pt")
                    saved.add(mk)
            if runner.attempt % 25 == 0:
                runner.save_checkpoint(latest)
    runner.save_checkpoint(args.out_dir / "nes_final.pt")
    runner.save_checkpoint(latest)
    summary = {
        "seed": args.seed,
        "attempt": runner.attempt,
        "accepted_steps": runner.accepted_steps,
        "rejected_steps": runner.rejected_steps,
        "elapsed_wall_s": perf_counter() - t0,
        "model_digest": model_parameter_digest(runner.family),
    }
    atomic_write_json(args.out_dir / "train_summary.json", summary)
    print(json.dumps(summary, indent=2))


def _load_vnwo_deploy(
    path: Path, H: Any, spec: Any, device: torch.device, label: str
) -> VNWODeployState:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_case_spin_heads(
        H.space, spec, int(ck["seed"]), width=int(ck["width"]), sets=int(ck["sets"]), device=device
    )
    model.load_state_dict(
        {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in ck["model_state_dict"].items()
        }
    )
    model.eval()
    return VNWODeployState(
        n_roots=spec.n_roots,
        D_T=ck["D_T"].to(device=device, dtype=torch.float64),
        D_Z=ck["D_Z"].to(device=device, dtype=torch.float64),
        W=ck["W"].to(device=device, dtype=torch.float64),
        log_scales=ck["log_scales"].to(device=device, dtype=torch.float64),
        model=model,
        mask_core=bool(ck.get("mask_core", True)),
        label=label,
        metadata={"model_digest": model_parameter_digest(model), "path": str(path)},
    )


def _cmd_m3_audit(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    spec, _, H, ref, anchor, _ = load_case_bundle(args.case_dir, device=dev)
    blocks = load_exact_b0_blocks(args.blocks, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    center_Eh = float(np.mean(b0["energies_Eh"]))
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=dev)
    proposal = Independence(ref, anchor)

    states: dict[str, VNWODeployState] = {
        "B": VNWODeployState(
            n_roots=spec.n_roots,
            D_T=torch.tensor(b0["D_T"], dtype=torch.float64, device=dev),
            D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64, device=dev),
            W=None,
            model=None,
            label="B",
        )
    }
    if args.v0_deploy and args.v0_deploy.exists():
        states["V0"] = _load_vnwo_deploy(args.v0_deploy, H, spec, dev, "V0")
    if args.v_deploy and args.v_deploy.exists():
        states["V"] = _load_vnwo_deploy(args.v_deploy, H, spec, dev, "V")

    extra_a_info: dict[str, Any] = {}
    if args.nes_ckpt and args.nes_ckpt.exists():
        nes_model, nes_ls, nes_meta = load_historical_head(args.nes_ckpt, H, spec, dev)
        states["N"] = VNWODeployState(
            n_roots=spec.n_roots,
            D_T=None,
            D_Z=None,
            W=torch.eye(spec.n_roots, dtype=torch.float64, device=dev),
            log_scales=nes_ls,
            model=nes_model,
            mask_core=False,
            label="N",
        )
        a_np = select_vnwo_full(
            nes_model,
            nes_ls,
            H,
            ref,
            anchor,
            anchor_cache,
            blocks,
            seed_tag={"lock": args.lock_id, "role": "M3_Nplus_A", "seed": args.seed},
            device=dev,
            n_roots=spec.n_roots,
            cached_proposal=proposal,
        )
        extra_a_info["N+_same_net_A"] = {
            k: v
            for k, v in a_np.items()
            if k
            not in (
                "D_T",
                "D_Z",
                "W",
                "C_orth",
                "S_full",
                "K_full",
                "L_Z",
                "U_TF",
                "S_ZF",
                "K_TF",
                "s_groups",
                "k_c_groups",
            )
        }
        if a_np["status"] == "ok":
            states["N+"] = VNWODeployState(
                n_roots=spec.n_roots,
                D_T=torch.tensor(a_np["D_T"], dtype=torch.float64, device=dev),
                D_Z=torch.tensor(a_np["D_Z"], dtype=torch.float64, device=dev),
                W=torch.tensor(a_np["W"], dtype=torch.float64, device=dev),
                log_scales=nes_ls,
                model=nes_model,
                mask_core=True,
                label="N+",
            )

    summary, raw_blocks = evaluate_paired_bc_audit(
        states,
        H,
        ref,
        anchor,
        anchor_cache,
        seed_tag={"lock": args.lock_id, "role": "M3_BC", "seed": args.seed},
        device=dev,
        center_Eh=center_Eh,
        exact_anchor_energies_Eh=b0["energies_Eh"],
        anchor_key="B",
        b_groups=args.b_groups,
        b_samples_per_group=args.b_samples,
        c_groups=args.c_groups,
        c_outer_per_group=args.c_outer,
        audit_weak_draws=args.audit_weak_draws,
        cached_proposal=proposal,
    )
    summary["extra_a_info"] = extra_a_info
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "audit_blocks.npz", **raw_blocks)
    atomic_write_json(args.out_dir / "audit.json", summary)
    print(
        json.dumps(
            {"seed": args.seed, "methods": summary["methods"], "paired": summary["paired"]},
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="nwo_phase5")
    sub = p.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("m0")
    p0.add_argument("--case-dir", type=Path, required=True)
    p0.add_argument("--blocks", type=Path, required=True)
    p0.add_argument("--checkpoint", action="append", required=True)
    p0.add_argument("--out-dir", type=Path, required=True)
    p0.add_argument("--device", default="cuda")
    p0.add_argument("--b-groups", type=int, default=16)
    p0.add_argument("--b-samples", type=int, default=512)
    p0.add_argument("--c-groups", type=int, default=16)
    p0.add_argument("--c-outer", type=int, default=512)
    p0.add_argument("--a-chains", type=int, default=16)
    p0.add_argument("--a-keep", type=int, default=128)
    p0.add_argument("--weak-draws", type=int, default=128)
    p0.add_argument("--audit-weak-draws", type=int, default=256)
    p0.add_argument("--lock-id", default="dev_v1")

    pw = sub.add_parser("m2-w9")
    pw.add_argument("--w9-dir", type=Path, required=True)
    pw.add_argument("--snapshot", type=Path, required=True)
    pw.add_argument("--out", type=Path, required=True)
    pw.add_argument("--reps", type=int, default=16)
    pw.add_argument("--g-chains", type=int, default=16)
    pw.add_argument("--g-keep", type=int, default=32)
    pw.add_argument("--g-burn", type=int, default=48)
    pw.add_argument("--g-thin", type=int, default=2)
    pw.add_argument("--weak-draws", type=int, default=128)

    pf = sub.add_parser("m2-fe20")
    pf.add_argument("--case-dir", type=Path, required=True)
    pf.add_argument("--blocks", type=Path, required=True)
    pf.add_argument("--out-dir", type=Path, required=True)
    pf.add_argument("--seed", type=int, default=811)
    pf.add_argument("--guide", choices=["G0", "G1", "G1_table"], default="G0")
    pf.add_argument("--repeats", type=int, default=8)
    pf.add_argument("--v-groups", type=int, default=16)
    pf.add_argument("--v-keep", type=int, default=128)
    pf.add_argument("--param-cap", type=float, default=0.05)
    pf.add_argument("--device", default="cuda")
    pf.add_argument("--lock-id", default="dev_v1")

    ptv = sub.add_parser("m3-train-vnwo")
    ptv.add_argument("--case-dir", type=Path, required=True)
    ptv.add_argument("--blocks", type=Path, required=True)
    ptv.add_argument("--out-dir", type=Path, required=True)
    ptv.add_argument("--seed", type=int, required=True)
    ptv.add_argument("--guide", choices=["G0", "G1", "G1_table"], default="G0")
    ptv.add_argument("--micro-steps", type=int, default=8)
    ptv.add_argument("--param-cap", type=float, default=0.05)
    ptv.add_argument("--tangent-cap", type=float, default=0.05)
    ptv.add_argument("--warmup", action="store_true")
    ptv.add_argument("--max-wall-s", type=float, default=1200.0)
    ptv.add_argument("--max-blocks", type=int, default=1000)
    ptv.add_argument("--tail-reserve-s", type=float, default=35.0)
    ptv.add_argument("--from-checkpoint", type=Path, default=None)
    ptv.add_argument("--device", default="cuda")
    ptv.add_argument("--lock-id", default="dev_v1")

    ptn = sub.add_parser("m3-train-nes")
    ptn.add_argument("--case-dir", type=Path, required=True)
    ptn.add_argument("--out-dir", type=Path, required=True)
    ptn.add_argument("--seed", type=int, required=True)
    ptn.add_argument("--width", type=int, default=92)
    ptn.add_argument("--sets", type=int, default=4)
    ptn.add_argument("--n-tuples", type=int, default=256)
    ptn.add_argument("--n-chains", type=int, default=32)
    ptn.add_argument("--sweep-size", type=int, default=16)
    ptn.add_argument("--n-discard", type=int, default=32)
    ptn.add_argument("--lr", type=float, default=0.05)
    ptn.add_argument("--diag-shift", type=float, default=0.01)
    ptn.add_argument("--max-displacement", type=float, default=0.5)
    ptn.add_argument("--max-wall-s", type=float, default=1200.0)
    ptn.add_argument("--from-checkpoint", type=Path, default=None)
    ptn.add_argument("--device", default="cuda")

    pa = sub.add_parser("m3-audit")
    pa.add_argument("--case-dir", type=Path, required=True)
    pa.add_argument("--blocks", type=Path, required=True)
    pa.add_argument("--out-dir", type=Path, required=True)
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--v0-deploy", type=Path, default=None)
    pa.add_argument("--v-deploy", type=Path, default=None)
    pa.add_argument("--nes-ckpt", type=Path, default=None)
    pa.add_argument("--b-groups", type=int, default=16)
    pa.add_argument("--b-samples", type=int, default=512)
    pa.add_argument("--c-groups", type=int, default=16)
    pa.add_argument("--c-outer", type=int, default=512)
    pa.add_argument("--audit-weak-draws", type=int, default=256)
    pa.add_argument("--device", default="cuda")
    pa.add_argument("--lock-id", default="dev_v1")

    args = p.parse_args(argv)
    if args.cmd == "m0":
        _cmd_m0(args)
    elif args.cmd == "m2-w9":
        _cmd_m2_w9(args)
    elif args.cmd == "m2-fe20":
        _cmd_m2_fe20(args)
    elif args.cmd == "m3-train-vnwo":
        _cmd_m3_train_vnwo(args)
    elif args.cmd == "m3-train-nes":
        _cmd_m3_train_nes(args)
    elif args.cmd == "m3-audit":
        _cmd_m3_audit(args)


if __name__ == "__main__":
    main(sys.argv[1:])
