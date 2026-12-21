"""Wall-clock bounded full-sector paired transport. Store only committed comparison frames."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

from nqs_torch.checkpoint import load_checkpoint_metadata
from nqs_torch.driver import IPIPolicy
from tools.validation.ipi_phase1.common import fingerprint, json_line, save

from .born import clock, time_cuts
from .problem import build, prepare


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("case")
    cli.add_argument("arm", choices=("IPI_base", "IPI_edge", "alt"))
    cli.add_argument("seed", type=int)
    cli.add_argument("--out", type=Path, default=Path("out"))
    cli.add_argument("--seconds", type=float, default=1800.0)
    cli.add_argument("--groups", type=int, default=8)
    cli.add_argument("--n", type=int, default=16)
    cli.add_argument("--guard", type=int, default=512)
    cli.add_argument("--segments", type=int, default=16)
    cli.add_argument("--pause-after", type=int)
    a = cli.parse_args()
    pause_after = vars(a).pop("pause_after")
    name = f"{a.case}_{a.arm}_{a.seed}"
    root = a.out / name
    pause = root / "paused.json"
    resume = pause.is_file()
    root.mkdir(parents=True, exist_ok=resume)
    if (root / "sealed.json").exists():
        raise FileExistsError("refusing to modify a sealed trajectory")
    job = os.environ["SLURM_JOB_ID"]
    start = clock()
    s, spec = prepare(a.inputs, a.case)
    groups = None if a.arm == "IPI_base" else a.groups
    driver = build(s, spec, a.seed, a.n, "cuda", a.guard, groups=groups)
    policy = IPIPolicy(segments=a.segments, acceptance="paired")
    model = driver.state.model
    header = dict(
        name=name,
        job=job,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        args=vars(a),
        spec=spec,
        support=s.metadata,
        proposal=driver.state.sampling.checkpoint_metadata(),
        policy=asdict(policy),
        path=s.path.fingerprint,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        audit_edges=driver.state.sampling.audit.edges,
    )
    spent = 0.0
    overhead = 0.0
    if resume:
        state = json.loads(pause.read_text())
        for file, sha in state["files"].items():
            if fingerprint(root / file) != sha:
                raise ValueError("changed transport checkpoint")
        previous = json.loads((root / "header.json").read_text())
        if previous != json.loads(json_line(dict(header, job=previous["job"]))):
            raise ValueError("mismatched transport resume")
        spent = state["elapsed"]
        # The core clock is saved immediately before writing the checkpoint.
        progress = load_checkpoint_metadata(root / "state.chk")["excited"]["transport"]
        overhead = spent - progress["elapsed"]
        if overhead < 0:
            raise ValueError("invalid checkpoint clock")
        pause.rename(root / f"pause-{state['job']}.json")
    else:
        save(root / "header.json", header)
    print(json_line(header))

    def snapshot(tag, row):
        torch.save(
            dict(
                model=model.state_dict(),
                wall=row["wall"],
                coordinate=row["trusted_lambda"],
                attempt=row["attempt"],
            ),
            root / f"{tag}.pt",
        )

    if not resume:
        snapshot("anchor", dict(trusted_lambda=0.0, attempt=0, wall=clock() - start))

    def emit(row, model):
        event = row["event"]
        row.update(
            job=job,
            wall=spent + clock() - start,
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
        if event == "segment_end" and row["valid"] and row["wall"] <= a.seconds:
            row["frame"] = f"commit-{row['attempt']}"
            snapshot(row["frame"], row)
        if event == "step" and row["outcome"] == "accepted" and not (root / "trial.pt").exists():
            snapshot("trial", row)
        with (root / "events.jsonl").open("a") as f:
            f.write(json_line(row) + "\n")
        if event != "step" or row["attempt"] % 4 == 0:
            print(event, row["attempt"], row["trusted_lambda"], row["wall"], row.get("outcome", ""))

    setup = clock() - start
    save(root / f"start-{job}.json", dict(prior_cost=spent, setup=setup))
    result = driver.transport(
        path=s.path,
        target=s.target,
        policy=policy,
        checkpoint=root / "state.chk",
        max_seconds=a.seconds,
        resume=resume,
        max_attempts=pause_after,
        initial_seconds=setup + overhead,
        callback=emit,
    )
    elapsed = spent + clock() - start
    if result.status != "paused":
        snapshot(
            "terminal",
            dict(trusted_lambda=result.coordinate, attempt=result.attempts, wall=elapsed),
        )
    timeline = []
    with (root / "events.jsonl").open() as events:
        for row in map(json.loads, events):
            if "frame" in row:
                timeline.append((row["wall"], row["frame"]))
    info = dict(
        job=job,
        budget=a.seconds,
        cuts={
            str(t): max((f for f in timeline if f[0] <= t), default=(0, None))[1]
            for t in time_cuts(a.seconds)
        },
        status=result.status,
        reason=result.reason,
        coordinate=result.coordinate,
        attempts=result.attempts,
        accepted=result.accepted,
        costs=result.costs,
        elapsed=elapsed,
        setup=setup,
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        files={p.name: fingerprint(p) for p in root.iterdir() if p.is_file()},
    )
    info["elapsed"] = spent + clock() - start
    save(pause if result.status == "paused" else root / "sealed.json", info)
    print(json_line(info))


if __name__ == "__main__":
    main()
