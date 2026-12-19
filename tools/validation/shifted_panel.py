"""Reference-free Phase XI development panels. Never read formal result files."""

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import shifted_campaign as w
import torch


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def setup(args, arm, *, rows=36, measure="pool", threshold=0.001, pilot=512, draws=256):
    a = w.options(
        [
            "--case",
            args.case,
            "--arm",
            arm,
            "--seed",
            str(args.seed),
            "--inputs",
            str(args.inputs),
            "--root",
            str(args.root),
            "--measure",
            measure,
            "--rows",
            str(rows),
            "--threshold",
            str(threshold),
            "--draws",
            str(draws),
            "--pilot",
            str(pilot),
        ]
    )
    return a


def family(h, a):
    return w.family(
        h, 16 * a.seed, a.width, a.heads, sets=a.sets, device=a.device, execution="auto"
    )


def label(a):
    return "-".join(map(str, (a.arm, a.rows, a.measure, a.threshold, a.pilot, a.draws)))


def append(path, data):
    with path.open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")
    print(path.name, data.get("name"), data.get("time"), flush=True)


def work(info):
    return {k: v for k, v in info["work"].items() if type(v) in (float, int)}


def blocks(args):
    """Rotate order across three repetitions, including burn and compilation in raw logs."""
    for r in range(3):
        cold = [
            setup(args, "exact_st"),
            setup(args, "a1"),
            setup(args, "a2"),
            setup(args, "a2", measure="guided"),
        ]
        if r == 1:
            cold.reverse()
        if r == 2:
            cold = cold[2:] + cold[:2]
        for a in cold:
            h, _, _ = w.inputs(a)
            cfg = label(a)
            out = args.root / f"rep{r}-{cfg}.jsonl"
            end = args.root / f"rep{r}-{cfg}.summary.json"
            if end.exists():
                continue
            if out.exists():
                out.rename(out.with_suffix(f".interrupted-{time.time_ns()}"))
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = clock()
            model = family(h, a)
            engine = w.make_engine(h, model, a)
            elapsed = []
            for i in range(40):
                t = clock()
                result = engine.step(monitor_update=True)
                dt = clock() - t
                delta = float(result.diagnostics["displacement_norm"])
                if not math.isfinite(delta) or delta <= 0:
                    raise ArithmeticError("invalid displacement")
                append(
                    out,
                    dict(
                        name=cfg,
                        index=i,
                        time=dt,
                        delta=delta,
                        loss=result.loss,
                        work=work(result.diagnostics),
                        peak=torch.cuda.max_memory_allocated(),
                        job=os.environ["SLURM_JOB_ID"],
                    ),
                )
                if i >= 8:
                    elapsed.append(dt)
                if a.arm == "exact_st" and r == 0 and i in (15, 39):
                    torch.save(model.state_dict(), args.root / f"dev-{i + 1}.pt")
            w.put(
                end,
                dict(
                    median=torch.tensor(elapsed).quantile(0.5).item(),
                    p90=torch.tensor(elapsed).quantile(0.9).item(),
                    total=clock() - start,
                    job=os.environ["SLURM_JOB_ID"],
                ),
            )
            del engine, model


def profile(args):
    for a in [
        setup(args, "a2"),
        setup(args, "a1"),
        setup(args, "a2", measure="guided"),
        setup(args, "exact_st"),
    ]:
        h, _, _ = w.inputs(a)
        path = args.root / label(a)
        path.mkdir(exist_ok=True)
        if (path / "profile.json").exists():
            continue
        model = family(h, a)
        engine = w.make_engine(h, model, a)
        engine.step(monitor_update=True)
        # Mark network rows by counting inputs, independently of stencil counters.
        count = []

        def observe(module, inputs):
            count.append(len(inputs[0]))

        hooks = [
            m.register_forward_pre_hook(observe) for m in model.get_submodule("states").children()
        ]
        from torch.profiler import ProfilerActivity, profile

        clock()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            result = engine.step(monitor_update=True)
            clock()
        for hook in hooks:
            hook.remove()
        stats = work(result.diagnostics)
        (path / "operations.txt").write_text(
            prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=60)
        )
        w.put(
            path / "profile.json",
            dict(
                work=stats,
                head_rows_seen=sum(count),
                head_calls=len(count),
                heads=a.heads,
                plan={
                    k: v
                    for k, v in engine.state._memory_plan.items()
                    if isinstance(v, (str, int, float))
                },
                job=os.environ["SLURM_JOB_ID"],
            ),
        )
        print(label(a), stats, flush=True)
        del engine, model, result, prof
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["O2", "Fe2S2"])
    p.add_argument("seed", type=int, choices=[91011, 91012])
    p.add_argument("inputs", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["profile", "blocks", "compare", "noise"])
    p.add_argument("--points", type=int, nargs="+", default=[0, 16, 40])
    args = p.parse_args()
    torch.set_default_dtype(torch.float64)
    args.root = args.root / args.case / str(args.seed)
    args.root.mkdir(parents=True, exist_ok=True)
    if args.action in ("compare", "noise"):
        from _st11_panel import compare, noise

        return {"compare": compare, "noise": noise}[args.action](args)
    {"blocks": blocks, "profile": profile}[args.action](args)


if __name__ == "__main__":
    main()
