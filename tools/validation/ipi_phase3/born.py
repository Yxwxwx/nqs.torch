"""Cold single-device molecular Born comparison. No spectral data in the input bundle."""

import argparse
import hashlib
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import torch

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from tools.nes_sa_nnbf import build_run, parameter_sha256
from tools.validation._st11_born import BornProtocol, cold_start

MILESTONES = (128, 512, 1000, 2000, 4000, 8000, 12000, 16000, 20000)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def time_cuts(seconds):
    """Common cold-wall cuts. Compare only states committed by each cut."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("expected positive finite budget")
    cuts = {30, 120, 600, 1800, *(seconds * i / 4 for i in range(1, 5))}
    return sorted(t for t in cuts if t <= seconds)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("case")
    cli.add_argument("seed", type=int)
    cli.add_argument("--out", type=Path, default=Path("out"))
    cli.add_argument("--steps", type=int, default=20000)
    cli.add_argument("--seconds", type=float)
    cli.add_argument("--pause-at", type=int)
    cli.add_argument("--ground", action="store_true")
    a = cli.parse_args()
    arm = "GS" if a.ground else "NES"
    name = f"{a.case}_{arm}_{a.seed}"
    seed = a.seed + 1000000 * int(a.ground)
    root = a.out / name
    root.mkdir(exist_ok=True, parents=True)
    if (root / "sealed.json").exists():
        raise FileExistsError("refusing to modify a sealed trajectory")
    cuts = time_cuts(a.seconds) if a.seconds is not None else []
    job = os.environ["SLURM_JOB_ID"]
    print(name, job, torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    start = clock()
    path = a.inputs / f"{a.case}.npz"
    spec = json.loads(path.with_suffix(".json").read_text())
    assert digest(path) == spec["npz_sha256"]
    cfg = json.loads(path.with_suffix(".nes.json").read_text())
    if a.ground:
        spec["n_states"] = 1
    cfg.update(seed=16 * seed, sampler_seed=seed)
    identity = dict(
        spec=spec,
        cfg=cfg,
        gpu=torch.cuda.get_device_name(),
        stack=str(torch.__version__),
        seed=a.seed,
        seconds=a.seconds,
        steps=a.steps,
    )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    engine, _ = build_run(cfg, spec, path, device=torch.device("cuda"), parallel=SampleParallel())
    protocol = BornProtocol(engine, cfg, root, key)
    family = engine.state.model
    torch.manual_seed(seed)
    header = dict(
        **identity,
        parameters=sum(p.numel() for p in family.parameters()),
        init=parameter_sha256(family),
        walkers=cold_start(engine, seed),
    )
    mark = root / "committed.json"
    events = root / "events.jsonl"
    i = 0
    spent = 0.0
    prior = None
    if mark.exists():
        rec = json.loads(mark.read_text())
        i = rec["step"]
        state = root / f"state-{i}.chk"
        if (
            rec["key"] != key
            or digest(state) != rec["sha"]
            or header != json.loads((root / "header.json").read_text())
        ):
            raise ValueError("mismatched resume")
        load_checkpoint(engine, state, fingerprint=protocol.restore(i))
        assert engine.iteration == i and parameter_sha256(family) == rec["parameters"]
        lines = events.read_bytes().splitlines(keepends=True)
        if len(lines) > i:
            (root / f"orphan-{job}.jsonl").write_bytes(b"".join(lines[i:]))
            events.write_bytes(b"".join(lines[:i]))
        assert digest(events) == rec["ledger"]
        spent = rec["elapsed"]
        if cuts:
            last = json.loads(lines[i - 1])
            prior = dict(step=i, elapsed=last["elapsed"], model=deepcopy(family.state_dict()))
    else:
        if events.exists():
            raise FileExistsError(events)
        write(root / "header.json", header)
    setup = clock() - start
    write(root / f"start-{job}.json", dict(step=i, setup=setup, prior_cost=spent))
    print("initial", i, header["parameters"], setup)
    if a.pause_at is not None and not i < a.pause_at < a.steps:
        raise ValueError("pause must be in the remaining training interval")
    with events.open("a", buffering=1) as stream:
        while i < a.steps and (a.seconds is None or spent + clock() - start < a.seconds):
            tic = clock()
            result, work = protocol.step(i, diagnostics=True)
            dt = clock() - tic
            dx = float(result.diagnostics["displacement_norm"])
            if not math.isfinite(dx) or dx <= 0 or result.iteration != i + 1:
                raise ArithmeticError("no finite update")
            i += 1
            elapsed = spent + clock() - start
            row = dict(
                job=job,
                step=i,
                elapsed=elapsed,
                seconds=dt,
                loss_pre=result.loss,
                roots_pre=result.diagnostics["nes_direct_eigenvalues_real"],
                imag_pre=result.diagnostics["nes_direct_eigenvalues_imag"],
                move=dx,
                solver=result.solver_residual,
                attempts=result.attempts_used,
                acceptance=result.acceptance_rate,
                work=work,
                lr=engine.optimizer.param_groups[0]["lr"],
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if i in MILESTONES or i % 500 == 0 or i == a.steps or i == a.pause_at:
                tmp = root / "writing.chk"
                save_checkpoint(engine, tmp, fingerprint=protocol.identity)
                state = root / f"state-{i}.chk"
                tmp.replace(state)
                data = dict(
                    job=job,
                    step=i,
                    key=key,
                    sha=digest(state),
                    ledger=digest(events),
                    parameters=parameter_sha256(family),
                )
                data.update(elapsed=spent + clock() - start)
                write(root / f"commit-{i}.json", data)
                write(mark, data)
                if mirror := os.getenv("P3_MIRROR"):
                    import shutil

                    for item in (
                        state,
                        events,
                        root / "header.json",
                        *root.glob("before-*.pt"),
                        *sorted(root.glob("proposal-*.chk"), key=lambda f: f.stat().st_mtime)[-1:],
                        mark,
                    ):
                        temp = Path(mirror) / (item.name + ".partial")
                        shutil.copyfile(item, temp)
                        temp.replace(Path(mirror) / item.name)
                if (
                    i not in MILESTONES
                    and (root / f"state-{i - 500}.chk").exists()
                    and i - 500 not in MILESTONES
                ):
                    (root / f"state-{i - 500}.chk").unlink()
            if i <= 3 or i % 100 == 0 or i in MILESTONES:
                print(json.dumps(row))
            if a.seconds:
                if prior is not None:
                    for t in cuts:
                        if prior["elapsed"] <= t < elapsed:
                            torch.save(prior, root / f"before-{t}.pt")
                if elapsed <= a.seconds:
                    prior = dict(
                        step=i,
                        elapsed=elapsed,
                        model=deepcopy(family.state_dict()),
                    )
            if i == a.pause_at and (a.seconds is None or elapsed <= a.seconds):
                data = json.loads(mark.read_text())
                data.update(elapsed=spent + clock() - start)
                write(mark, data)
                write(root / f"pause-{job}.json", data)
                return
    if prior is not None:
        torch.save(prior, root / "prior.pt")
    seal = dict(
        job=job,
        step=i,
        elapsed=spent + clock() - start,
        setup=setup,
        ledger=digest(events),
        budget=a.seconds,
        files={p.name: digest(p) for p in [root / "header.json", *root.glob("*.pt")]},
        reason="step_limit" if i == a.steps else "budget_exhausted",
    )
    write(root / "sealed.json", seal)
    print(seal)


if __name__ == "__main__":
    main()
