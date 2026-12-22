"""Single process per independently budgeted PPP trajectory."""

import argparse
import csv
import hashlib
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .model import Legacy, Vibronic
from .path import Path as PhysicalPath
from .step import sync
from .transport import Settings, Transport


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, allow_nan=False, sort_keys=True))
    tmp.replace(path)


def snapshot(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def training(row, out, device, settings, stop=None, resume=False):
    start = perf_counter()
    elapsed = 0.0
    cap = float(row["state_cap_s"])
    seed = int(row["seed"])
    out.mkdir(parents=True, exist_ok=resume)
    if (out / "seal.json").exists():
        raise RuntimeError("sealed run")
    job = os.environ["SLURM_JOB_ID"]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    meta = dict(
        row=row,
        settings=asdict(settings),
        device=device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        files={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
    )
    if resume:
        if meta != json.loads((out / "config.json").read_text()):
            raise ValueError("configuration changed")
    else:
        write(out / "config.json", meta)

    def seconds():
        return elapsed + perf_counter() - start

    def check():
        if seconds() >= cap:
            raise TimeoutError("trajectory cap")

    def log(event, **fields):
        with (out / "events.jsonl").open("a") as f:
            print(json.dumps(dict(event=event, wall=seconds(), **fields), allow_nan=False), file=f)

    path = PhysicalPath(row["target"], row["path"] == "centered")
    log("anchor", job=job, host=platform.node(), beta=path.beta.tolist(), e0=path.e0)
    net = (
        Legacy(path, seed, device)
        if row["model"] == "joint53"
        else Vibronic(path, seed, row["model"]).to(device)
    )
    engine = Transport(path, net, settings, seed, log, check)
    state = dict(
        tau=0.0, h=settings.initial, attempt=0, p=net.parameters_flat(), risk=True, streak=0
    )
    if resume:
        saved = torch.load(out / "latest.pt", map_location=device, weights_only=True)
        elapsed = saved["elapsed"]
        state = saved["state"]
        engine.cost = saved["cost"]
        frozen = torch.load(out / "model.pt", map_location=device, weights_only=True)
        for key, val in net.state_dict().items():
            if not torch.equal(val, frozen[key]):
                raise ValueError(f"initial frame changed: {key}")
        net.install(state["p"])
        log("resume", attempt=state["attempt"], job=job)
    else:
        snapshot(out / "model.pt", net.state_dict())
        np.savez(
            out / "basis.npz",
            Z=path.Z,
            u=path.u,
            f=path.f,
            Y=path.Y,
            beta=path.beta,
            occ=path.occ,
            sign=path.sign,
            k=path.k,
        )
        snapshot(out / "initial.pt", state)
        sync(state["p"])
        log("init", n=len(state["p"]), sha=sha(out / "initial.pt"))

    def save(current, trial, half, res):
        nonlocal state
        sync(current["p"])
        record = dict(state=current, cost=engine.cost, elapsed=seconds())
        snapshot(
            out / f"trial-{current['attempt']:02}.pt",
            dict(**record, candidate=trial, midpoint=half, metrics=res),
        )
        if not res["ok"] and not (out / "blocked.pt").exists():
            snapshot(out / "blocked.pt", dict(start=state, trial=trial, metrics=res))
        record["elapsed"] = seconds()
        snapshot(out / "latest.pt", record)
        state = current
        if stop and current["attempt"] == stop:
            raise InterruptedError

    status = "stopped"
    try:
        result = engine.run(state, save)
        if result["tau"] == 1:
            status = "endpoint"
    except InterruptedError:
        log("pause", attempt=state["attempt"])
        return
    except TimeoutError:
        status = "budget"
    sync(state["p"])
    report = dict(
        job=job,
        status=status,
        tau=state["tau"],
        attempts=state["attempt"],
        wall=seconds(),
        cost=engine.cost,
        peak=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        pool=torch.cuda.max_memory_reserved() if device == "cuda" else None,
    )
    write(out / "result.json", report)
    write(out / "seal.json", {p.name: sha(p) for p in out.iterdir() if p.is_file()})
    print(row["id"], report, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pause", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with args.matrix.open() as handle:
        records = {r["id"]: r for r in csv.DictReader(handle)}
    for idx in args.ids:
        row = records[idx]
        if row["split"] != "dev" or row["system"] != "ppp":
            raise ValueError("development lock only")
        settings = Settings(
            controller=row["controller"], draws=8192 if row["integration"] == "joint_mc" else 0
        )
        training(row, args.destination / idx, args.device, settings, args.pause, args.resume)


if __name__ == "__main__":
    main()
