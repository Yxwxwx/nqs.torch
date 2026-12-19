"""Resume a single given-window B2 research trajectory from a sealed physical step."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import _st11_recovery as r
import shifted_campaign as w
import torch
from _st11_window import Window, clock


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("o6", "O2", "Fe2S2"), required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--until", type=int, default=4000)
    p.add_argument("--mode", choices=("warm", "cold"), required=True)
    p.add_argument("--blocks", type=int, choices=(2, 4, 8), required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--draws", type=int, required=True)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--ridge", type=float, required=True)
    p.add_argument("--threshold", type=float, default=0.001)
    p.add_argument("--cap", type=float, default=0.12)
    a = p.parse_args()
    if (
        not 1 <= a.until <= 4000
        or min(a.rate, a.ridge, a.cap, a.threshold, a.draws) <= 0
        or a.rows <= 4
    ):
        p.error("invalid training limits")
    return a


def inputs(a):
    a.full = a.case != "o6"
    a.arm = "b2_resolvent"
    h, _, _ = w.inputs(a)
    del a.omega
    if a.full:
        lock = a.inputs / f"{a.case}.lock.json"
        rec = json.loads(lock.read_text())
        a.window = list(map(float, rec["b2_window"]))
        a.window_source = rec["b2_window_source"]
        a.input_lock = w.sha(lock)
        if not a.window_source.strip():
            raise ValueError("missing window provenance")
    else:
        a.window = [-147.57, -147.43]
        a.window_source = "reduced control only"
    lo, hi = a.window
    if not -float("inf") < lo < hi < float("inf"):
        raise ValueError("invalid window")
    a.center = (hi + lo) * 0.5
    a.width_eh = (hi - lo) * 0.5
    a.shift_role = "given_window"
    return h


def configuration(a):
    files = (
        "shifted_window",
        "_st11_resolvent",
        "_st11_window",
        "_st11_recovery",
        "_st11_sampled",
        "_st_direct",
        "_st_pool",
        "shifted_campaign",
        "shifted_full",
    )
    return dict(
        **{k: v for k, v in vars(a).items() if k not in ("root", "until", "inputs")},
        torch_version=str(torch.__version__),
        validation_sha={f: w.sha(Path(__file__).with_name(f + ".py")) for f in files},
    )


def run(a, root):
    started = clock(a.device)
    torch.set_default_dtype(torch.float64)
    h = inputs(a)
    cfg = configuration(a)
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()
    path = root / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError("frozen training config changed")
    else:
        w.put(path, cfg)
    model = r.matched(h, a)
    initial = w.param_sha(model)
    trial = Window(h, model, a)
    mark = root / "sealed.json"
    ledger = root / "steps.jsonl"
    start = 0
    rec = {}
    if mark.exists():
        rec = json.loads(mark.read_text())
        start = rec["step"]
        path = root / f"state-{start}.chk"
        if (
            rec["key"] != key
            or rec["initial_sha"] != initial
            or w.sha(path) != rec["checkpoint_sha"]
        ):
            raise ValueError("resume mismatch")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["step"] != start or ck["key"] != key:
            raise ValueError("wrong saved state")
        trial.restore(ck)
        if rec["parameter_sha"] != w.param_sha(model):
            raise ValueError("parameter replay mismatch")
    lines = ledger.read_bytes().splitlines(keepends=True) if ledger.exists() else []
    prefix = b"".join(lines[:start])
    if start and (len(lines) < start or hashlib.sha256(prefix).hexdigest() != rec["steps_sha"]):
        raise ValueError("prefix mismatch")
    if len(lines) > start:
        (root / f"orphan-{time.time_ns()}.jsonl").write_bytes(b"".join(lines[start:]))
        ledger.write_bytes(prefix)
    if start >= a.until:
        raise ValueError("requested segment already complete")
    setup = clock(a.device) - started
    train = 0.0
    job = os.environ["SLURM_JOB_ID"]
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with ledger.open("a") as log:
        for i in range(start + 1, a.until + 1):
            t = clock(a.device)
            delta, out = trial.step(i)
            seconds = clock(a.device) - t
            train += seconds
            out.update(job=job, step=i, applied=True, displacement=delta, seconds=seconds)
            if a.device == "cuda":
                out.update(
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),
                )
            log.write(json.dumps(out, allow_nan=False) + "\n")
            log.flush()
            if i in w.MILESTONES or i % 200 == 0 or i == a.until:
                os.fsync(log.fileno())
                path = root / f"state-{i}.chk"
                tmp = path.with_suffix(".tmp")
                torch.save(dict(**trial.state(), step=i, key=key), tmp)
                tmp.replace(path)
                rec = dict(
                    step=i,
                    key=key,
                    initial_sha=initial,
                    parameter_sha=w.param_sha(model),
                    checkpoint_sha=w.sha(path),
                    steps_sha=w.sha(ledger),
                )
                w.put(root / f"seal-{i}.json", rec)
                w.put(mark, rec)
                print(job, a.case, a.seed, i, seconds, delta, flush=True)
    segment = dict(
        job=job,
        start=start,
        stop=a.until,
        train_s=train,
        setup=setup,
        elapsed=clock(a.device) - started,
        parameters=sum(p.numel() for p in model.parameters()),
        case=a.case,
        arm=a.arm,
        gpu=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
    )
    with (root / "segments.jsonl").open("a") as f:
        f.write(json.dumps(segment) + "\n")


def main():
    a = options()
    root = a.root / a.case / "b2_resolvent" / str(a.seed)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a, root)


if __name__ == "__main__":
    main()
