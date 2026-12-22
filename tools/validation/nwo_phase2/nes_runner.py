"""Strong native NES baseline runner for Phase 2 equal-budget competition (W9, W12).

- Shares exact ``build_case_spin_heads`` (same SA-NNBF architecture & parameter count as NWO)
- Explicit ``semistochastic`` action edges everywhere (no hidden exact fallback)
- Zero ground-truth leakage (no FCI energies or exact full-space quantities during training/eval)
- Common unmasked physical residual A/B/C audit (NO gifted T, NO core masking)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import audit_unmasked_states_abc
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective import NES
from nqs_torch.optimizer import BoundedSGD, MinSR
from nqs_torch.sampler import NESMetropolis
from nqs_torch.sampler.rules import CompositeRule, ConstrainedRule, UniformExcitationRule
from nqs_torch.vqs import MultiState
from tools.validation.nwo_phase0.common import (
    atomic_torch_save,
    atomic_write_json,
    model_parameter_digest,
    stream_seed,
)

from .cases import build_case_spin_heads, load_case_bundle
from .runner import build_case_rank_measure


def run_native_nes_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--max-wall-s", type=float, default=300.0)
    parser.add_argument("--n-tuples", type=int, default=128)
    parser.add_argument("--n-chains", type=int, default=32)
    parser.add_argument("--sweep-size", type=int, default=16)
    parser.add_argument("--n-discard", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--diag-shift", type=float, default=1e-2)
    parser.add_argument("--max-displacement", type=float, default=0.5)
    parser.add_argument(
        "--action-method", choices=["exact", "semistochastic"], default="semistochastic"
    )
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--train-weak-draws", type=int, default=128)
    parser.add_argument("--audit-weak-draws", type=int, default=256)
    parser.add_argument("--audit-outer", type=int, default=2048)
    parser.add_argument("--a-groups", type=int, default=8)
    parser.add_argument("--b-groups", type=int, default=16)
    parser.add_argument("--c-groups", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--sets", type=int, default=3)
    parser.add_argument("--skip-final-audit", action="store_true")
    args = parser.parse_args(argv)

    if args.action_method == "semistochastic" and (
        args.threshold <= 0.0 or args.train_weak_draws <= 0
    ):
        raise ValueError("semistochastic NES requires threshold > 0 and train_weak_draws > 0")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t_total_0 = perf_counter()

    spec, _, H, ref, anchor, _ = load_case_bundle(args.input_dir, device=dev)
    t_load_s = perf_counter() - t_total_0

    fam = build_case_spin_heads(
        H.space, spec, args.seed, width=args.width, sets=args.sets, device=dev
    )
    rule = CompositeRule((UniformExcitationRule(), ConstrainedRule()), probabilities=(0.8, 0.2))
    sampler = NESMetropolis(
        mode="guided",
        guide=H.space.constrained_proposal,
        rule=rule,
        n_chains=args.n_chains,
        sweep_size=args.sweep_size,
        n_discard=args.n_discard,
    )
    opt = BoundedSGD(fam.parameters(), lr=args.lr, max_displacement=args.max_displacement)
    state = MultiState(
        H.space,
        model=fam,
        sampling=sampler,
        n_samples=args.n_tuples,
        seed=stream_seed({"stream": "p2_nes_sampler", "case": spec.case_id, "seed": args.seed}),
        device=dev,
        parallel=SampleParallel(),
        chunk_size=1024,
        memory=MemoryPolicy(budget_bytes=2 * 1024**3),
        action_method=args.action_method,
        action_threshold=args.threshold if args.action_method == "semistochastic" else 0.0,
        action_n_draws=args.train_weak_draws if args.action_method == "semistochastic" else 0,
    )
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(energy_reduction="sum"),
        optimizer=opt,
        preconditioner=MinSR(diag_shift=args.diag_shift),
        atomic_step=True,
    )

    steps_path = args.out_dir / "steps.jsonl"
    train_s = 0.0
    steps_done = 0
    failures = 0
    with steps_path.open("w", encoding="utf-8") as fh:
        for step_idx in range(1, int(args.max_steps) + 1):
            if args.max_wall_s > 0.0 and (perf_counter() - t_total_0) >= args.max_wall_s:
                break
            ts0 = perf_counter()
            try:
                rec = engine.step()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                dt = perf_counter() - ts0
                train_s += dt
                steps_done = step_idx
                fh.write(
                    json.dumps(
                        {
                            "step": step_idx,
                            "loss": float(rec.loss),
                            "seconds": dt,
                        }
                    )
                    + "\n"
                )
            except Exception as exc:
                failures += 1
                fh.write(
                    json.dumps({"step": step_idx, "error": f"{type(exc).__name__}: {exc}"}) + "\n"
                )
                if failures >= 5:
                    break

    # Compute frozen log_scales on a quick pilot for unmasked audit stability (no ground truth used).
    audit_policy = build_case_rank_measure(
        spec, ref, anchor, n_outer=args.audit_outer, include_core=True, rank_start=0
    )
    with torch.no_grad():
        p_bat = audit_policy.draw(
            ref.space,
            stream_seed({"stream": "p2_nes_scale", "case": spec.case_id, "seed": args.seed}),
            device=dev,
        )
        logs_p = fam(p_bat.configurations).real.to(torch.float64)
        finite_logs = torch.where(torch.isfinite(logs_p), logs_p, torch.full_like(logs_p, -1e9))
        log_scales = finite_logs.amax(dim=0).detach()

    final_audit: dict[str, Any] | None = None
    final_audit_s = 0.0
    if not args.skip_final_audit:
        ta0 = perf_counter()

        def _draw(tag: str, count: int):
            return [
                audit_policy.draw(
                    ref.space,
                    stream_seed(
                        {
                            "stream": f"p2_nes_audit_{tag}",
                            "case": spec.case_id,
                            "seed": args.seed,
                            "g": g,
                        }
                    ),
                    device=dev,
                )
                for g in range(count)
            ]

        def _gen(tag: str):
            gen = torch.Generator(device=dev)
            gen.manual_seed(
                stream_seed(
                    {"stream": f"p2_nes_audit_e_{tag}", "case": spec.case_id, "seed": args.seed}
                )
            )
            return gen

        final_audit = audit_unmasked_states_abc(
            H,
            states=fam,
            log_scales=log_scales,
            panels_a=_draw("A", args.a_groups),
            panels_b=_draw("B", args.b_groups),
            panels_c=_draw("C", args.c_groups),
            action_method=args.action_method,
            threshold=args.threshold,
            n_draws=args.audit_weak_draws,
            generators={
                "A": _gen("A"),
                "B": _gen("B"),
                "C_edges": _gen("C1"),
                "C_edges_2": _gen("C2"),
            },
            chunk_size=1024,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        final_audit_s = perf_counter() - ta0

    atomic_torch_save(
        args.out_dir / "final_checkpoint.pt",
        {
            "schema": "nwo.phase2.nes_checkpoint.v1",
            "case_id": spec.case_id,
            "seed": args.seed,
            "width": args.width,
            "sets": args.sets,
            "steps_done": steps_done,
            "model_state_dict": {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in fam.state_dict().items()
            },
            "model_digest": model_parameter_digest(fam),
            "log_scales": log_scales.cpu(),
        },
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_alloc_mib = float(torch.cuda.max_memory_allocated(dev) / (1024**2))
        peak_res_mib = float(torch.cuda.max_memory_reserved(dev) / (1024**2))
    else:
        peak_alloc_mib = peak_res_mib = 0.0

    total_s = perf_counter() - t_total_0
    summary = {
        "schema": "nwo.phase2.nes_summary.v1",
        "case_id": spec.case_id,
        "seed": args.seed,
        "device": str(dev),
        "steps_done": steps_done,
        "failures": failures,
        "action_method": args.action_method,
        "threshold": args.threshold,
        "train_weak_draws": args.train_weak_draws,
        "timings_s": {
            "cold_load_s": t_load_s,
            "train_s": train_s,
            "final_audit_s": final_audit_s,
            "total_s": total_s,
        },
        "peak_memory_mib": {"allocated": peak_alloc_mib, "reserved": peak_res_mib},
        "final_audit": None
        if final_audit is None
        else {k: v for k, v in final_audit.items() if k != "coefficients"},
    }
    atomic_write_json(args.out_dir / "summary.json", summary)
    print(
        f"[NES {spec.case_id} s={args.seed}] steps={steps_done} fail={failures} "
        f"train={train_s:.1f}s audit={final_audit_s:.1f}s total={total_s:.1f}s "
        f"U_C={None if final_audit is None else final_audit.get('U_C_mEh')}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_native_nes_cli()
