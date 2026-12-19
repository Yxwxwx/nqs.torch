"""Judge a sealed physical model, keeping response parameters out of the readout."""

import argparse
import hashlib
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import shifted_campaign as train
import shifted_verification as v
import torch
from shifted_remeasurement import evaluate, starts


def restore(inputs, source, step, device):
    if v.read(source / "config.json")["arm"] != "b2_resolvent":
        return v.restore(inputs, source, step, device)
    cfg, seal, path = v.check_files(inputs, source, step)
    key = cfg["case"]
    lock = v.read(inputs / f"{key}.lock.json")
    if cfg["window"] != lock["b2_window"] or cfg["shift_role"] != "given_window":
        raise ValueError("mismatched window")
    a = argparse.Namespace(**cfg, inputs=inputs)
    h, _, _ = train.inputs(a)
    if a.heads != cfg["heads"] or a.sector_sha != cfg["sector_sha"]:
        raise ValueError("incorrect physical basis")
    model = train.family(
        h, 16 * a.seed, a.width, a.heads, sets=a.sets, device=device, execution="auto"
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["step"] != step or payload["key"] != seal["key"]:
        raise ValueError("wrong physical snapshot")
    model.load_state_dict(payload["model"])
    if train.param_sha(model) != seal["parameter_sha"]:
        raise ValueError("failed physical parameter replay")
    return h, model.eval(), cfg, seal


@torch.no_grad()
def verify(args, step):
    t = time.perf_counter()
    device = "cpu" if args.cpu_smoke else "cuda"
    source = args.source
    h, m, cfg, seal = restore(args.inputs, source, step, device)
    lines = (source / "steps.jsonl").read_bytes().splitlines(keepends=True)
    if len(lines) < step or hashlib.sha256(b"".join(lines[:step])).hexdigest() != seal["steps_sha"]:
        raise ValueError("invalid training prefix")
    case, seed = cfg["case"], cfg["seed"]
    bound = v.ceiling(h, m, case, args.refs, cfg["integral_sha"], device)
    if args.cpu_smoke:
        x = h.space.index.unrank(torch.arange(3))
        values, work = v.action(h, m, x)
        np.testing.assert_allclose(values[0], m.amplitude(x).numpy(), atol=1e-13, rtol=1e-9)
        print(case, seed, step, work, bound["weakest_upper"])
        return
    output = source / ("verification" if args.original else "balanced") / str(step)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "result.json"
    if cache.exists():
        prev = v.read(cache)
        if prev["checkpoint_sha"] != seal["checkpoint_sha"] or any(
            row["sha"] != train.sha(output / f"pilot-{i}.npz")
            for i, row in enumerate(prev["panels"])
        ):
            raise ValueError("stale physical evaluation")
        return
    key = 9_000_000_000 + seed * 1000000 + 100 * step
    burn, chains, sweeps = (32, 4, 8) if args.original else (128, 8, 16)
    is_nes = cfg["arm"] == "nes"
    if not args.original:
        key = 80_000_000_000 + seed * 1000000 + 1000 * step
        bank = starts(source / f"state-{step}.chk", device) if is_nes else None
        evaluate(
            h,
            m,
            bank,
            key,
            output,
            seal["checkpoint_sha"],
            device=device,
            chains=chains,
            burn=burn,
            sweeps=sweeps,
        )
    reports = []
    spin = train.SYSTEMS[case][2]
    ref = bound["energies"][int(not is_nes) : -1]
    for i in range(2):
        path = output / f"pilot-{i}.npz"
        panel: dict[str, Any]
        rng = key + i * (20 if args.original else 100)
        if not path.exists():
            raw = v.draw(h, m, rng, chains, sweeps, burn, device)
            values, work = v.action(h, m, raw["x"])
            panel = {
                k: np.asarray(z.cpu() if isinstance(z, torch.Tensor) else z) for k, z in raw.items()
            }
            tmp = path.with_suffix(".tmp.npz")
            panel.update(work)
            panel.update(
                sha=seal["checkpoint_sha"],
                sweeps=sweeps,
                job=os.environ["SLURM_JOB_ID"],
                data=values,
            )
            np.savez(tmp, **panel)
            tmp.replace(path)
        with np.load(path) as f:
            panel = dict(f)
        if (
            str(panel["sha"]) != seal["checkpoint_sha"]
            or int(panel["seed"]) != rng
            or int(panel["sweeps"]) != sweeps
        ):
            raise ValueError("stale physical panel")
        row: dict[str, Any] = dict(
            seed=rng,
            work={k: int(panel[k]) for k in ("unique", "kets", "edges")},
            job=str(panel["job"]),
            sha=train.sha(path),
        )
        for n in (1, 2):
            row[str(n)] = v.analyze(panel, spin, n * sweeps, ref)
        reports.append(row)
    unresolved = any(row["2"]["status"] == "signal_unresolved" for row in reports)
    status = "signal_unresolved" if unresolved else "reference_limited"
    if bound["weakest_upper"] < 0.999:
        status = "fail"
    torch.cuda.synchronize()
    train.put(
        cache,
        dict(
            case=case,
            seed=seed,
            arm=cfg["arm"],
            steps=step,
            heads=cfg["heads"],
            roots=list(range(1, len(bound["energies"]) - 1)),
            judge_job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(),
            panels=reports,
            seconds=time.perf_counter() - t,
            status=status,
            protocol=dict(burn=burn, chains=chains, sweeps=sweeps),
            reference_status="reference_limited",
            external_gap_lower=None,
            residual_gap_upper=None,
            bound=bound,
            ref_sha=bound["ref_sha"],
            checkpoint_sha=seal["checkpoint_sha"],
            steps_sha=seal["steps_sha"],
            **{k: cfg[k] for k in ("integral_sha", "sector_sha", "orbital_order_sha")},
        ),
    )
    print(case, seed, step, status, bound["weakest_upper"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "source", "refs"):
        p.add_argument(arg, type=Path)
    p.add_argument("steps", nargs="+", type=int)
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument(
        "--original", action="store_true", help="Use the original paired panel protocol."
    )
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)
    for step in a.steps:
        verify(a, step)
