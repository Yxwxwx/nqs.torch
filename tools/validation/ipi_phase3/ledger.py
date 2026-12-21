"""Verify the cold Born trajectory and select the last eligible state at each time cut."""

import csv
import json
import math
from collections import deque
from pathlib import Path

import torch

from .born import MILESTONES, digest, time_cuts


def read(path):
    return json.loads(path.read_text())


def calibration(root: Path, case: str, integral_sha: str, seed: int):
    """Return a budget only after verifying the complete, same-input development run."""
    seal = read(root / "sealed.json")
    header = read(root / "header.json")
    spec = header["spec"]
    if (
        header["seed"] != seed
        or spec["case"] != case
        or spec["npz_sha256"] != integral_sha
        or spec["n_states"] <= 1
        or seal["budget"] is not None
        or seal["step"] != MILESTONES[-1]
    ):
        raise ValueError("expected a complete cold NES development run")
    elapsed = seal["elapsed"]
    ledger = root / "events.jsonl"
    if not math.isfinite(elapsed) or digest(ledger) != seal["ledger"]:
        raise ValueError("inconsistent development ledger")
    count = 0
    last = 0.0
    with ledger.open() as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["step"] != count or not last < row["elapsed"] <= elapsed:
                raise ValueError("nonmonotone development ledger")
            last = row["elapsed"]
    if count != seal["step"]:
        raise ValueError("truncated development ledger")
    for i in MILESTONES:
        mark = read(root / f"commit-{i}.json")
        if mark["step"] != i or digest(root / f"state-{i}.chk") != mark["sha"]:
            raise ValueError("invalid development milestone")
    mark = read(root / f"commit-{count}.json")
    if mark["ledger"] != seal["ledger"] or not last <= mark["elapsed"] <= elapsed:
        raise ValueError("wrong terminal commit")
    return max(1800, math.ceil(elapsed / 60) * 60)


def curve(events: Path, output: Path):
    """Keep complex pre-step spectra separate from the post-seal Ritz estimator."""
    window = deque(maxlen=500)
    output.parent.mkdir(parents=True, exist_ok=True)
    with events.open() as stream, output.open("w", newline="") as f:
        writer = csv.writer(f)
        for step, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["step"] != step:
                raise ValueError("incomplete training curve")
            roots = sorted(zip(row["roots_pre"], row["imag_pre"], strict=True))
            if step == 1:
                writer.writerow(
                    [
                        "step",
                        "elapsed_s",
                        "loss_pre",
                        "max_abs_imag",
                        *[f"E{i}_pre" for i in range(len(roots))],
                        *[f"E{i}_trailing500" for i in range(len(roots))],
                    ]
                )
            energies = [x for x, _ in roots]
            window.append(energies)
            smoothed = (
                [math.fsum(column) / len(window) for column in zip(*window, strict=True)]
                if len(window) == window.maxlen
                else [None] * len(energies)
            )
            writer.writerow(
                [
                    step,
                    row["elapsed"],
                    row["loss_pre"],
                    max(abs(v) for _, v in roots),
                    *energies,
                    *smoothed,
                ]
            )


def time_frames(root: Path):
    """Select by commit time, without inspecting energies or audit measurements."""
    seal = read(root / "sealed.json")
    header = read(root / "header.json")
    files = seal["files"]
    if digest(root / "header.json") != files["header.json"]:
        raise ValueError("unsealed header")
    transport = "args" in header
    budget = seal["budget"]
    frames = []
    for name, sha in files.items():
        if not name.endswith(".pt") or name in {"trial.pt", "terminal.pt"}:
            continue
        path = root / name
        if digest(path) != sha:
            raise ValueError("unsealed comparison frame")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if transport:
            if name != "anchor.pt" and not name.startswith("commit-"):
                raise ValueError("unknown transport frame")
            timestamp, step, lam = payload["wall"], payload["attempt"], payload["coordinate"]
        else:
            if name != "prior.pt" and not name.startswith("before-"):
                raise ValueError("unknown Born frame")
            timestamp, step, lam = payload["elapsed"], payload["step"], 1.0
        if 0 <= timestamp <= budget:
            frames.append((timestamp, step, name, lam))
    result = []
    for cut in time_cuts(budget):
        eligible = [row for row in frames if row[0] <= cut]
        if not eligible:
            result.append(dict(cut=cut, status="no_commit"))
            continue
        timestamp, step, name, lam = max(eligible)
        result.append(
            dict(
                cut=cut,
                seconds=timestamp,
                step=step,
                file=name,
                sha=files[name],
                coordinate=lam,
                status="candidate" if lam == 1.0 else "target_not_reached",
            )
        )
    return result
