"""Run one streaming development trajectory. No ED, saved roots or plan imports."""

import argparse
import hashlib
import json
import os
import resource
from pathlib import Path

import torch

from nqs_torch.driver import ProductPolicy, VibronicPath
from nqs_torch.sampler.vibronic import stencil_guide

from .step import make, sync


def run(a):
    args = {k: v for k, v in vars(a).items() if k not in ("out", "resume", "pause")}
    if not a.resume:
        a.out.mkdir(parents=True, exist_ok=True)
        with (a.out / "config.json").open("x") as file:
            json.dump(args, file)
    name = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()
    tick = sync(a.device)
    case = (a.family, a.n, a.levels, a.target)
    vmc = make(case, a)
    model = vmc.state.model.state_view(0)
    chain = a.family == "ppp"
    vmc.state.sampling.vibration = stencil_guide(
        model.vibration.products, reflect=chain, pair=chain, total=getattr(vmc.H, "total", None)
    )
    tol = {"ppp": 0.004, "bedt": 0.00005, "pyra": 0.0001}[a.family]
    policy = ProductPolicy(tol, backend=a.backend, width=a.m)
    path = VibronicPath(vmc.H, tag=name)

    def record(event):
        with (a.out / "segments.jsonl").open("a") as f:
            print(json.dumps(event, allow_nan=False), file=f)
        print(
            event["attempt"],
            event["start"],
            event["end"],
            event.get("reason", "accepted"),
            event["seconds"],
            flush=True,
        )

    branch = {
        "16": 16,
        "opt0": 0,
        "opt1": 1,
        "gs": 0,
        "plus0": 0,
        "nu1": 12 if a.n == 8 else 13,
        "nu6a_nu1": 61,
    }
    index = branch[a.target] if a.target in branch else int(a.target)
    result = vmc.transport(
        path=path,
        target=(index,),
        policy=policy,
        checkpoint=a.out / "branch.pt",
        resume=a.resume,
        callback=record,
        initial_seconds=sync(a.device) - tick,
        max_attempts=a.pause,
        max_seconds=a.seconds,
    )
    summary = dict(
        status=result.status,
        reason=result.reason,
        tau=result.coordinate,
        accepted=result.accepted,
        attempts=result.attempts,
        wall=result.elapsed,
        stats=result.estimates,
        rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        job=os.getenv("SLURM_JOB_ID"),
    )
    if a.device == "cuda":
        summary.update(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            free=torch.cuda.mem_get_info()[0],
        )
    print(json.dumps(summary), flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("family")
    parser.add_argument("n", type=int)
    parser.add_argument("levels", type=int)
    parser.add_argument("target")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default="joint")
    parser.add_argument("--seconds", type=float, default=1200.0)
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--m", type=int, default=12)
    parser.add_argument("--seed", type=int, default=104109)
    parser.add_argument("--response", action="store_true")
    parser.add_argument("--conditioned", action="store_true")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--pause", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
