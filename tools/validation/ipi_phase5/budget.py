"""Post-seal endpoint diagnostics at fixed time. Never select a checkpoint by energy."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..ipi_phase4.judge import table
from .judge import Reconstruction, Reference, load, verify
from .run import write


def committed(folder):
    state = load(folder / "initial.pt")
    checkpoints = [(0.0, state)]
    for name in sorted(folder.glob("trial-*.pt")):
        trial = load(name)
        candidate = trial["state"]
        if candidate["tau"] > state["tau"]:
            state = candidate
            checkpoints.append((trial["elapsed"], state))
        elif not torch.equal(candidate["p"], state["p"]):
            raise ValueError(f"non-atomic step at {name}")
    if state["tau"] != json.loads((folder / "result.json").read_text())["tau"]:
        raise ValueError("incomplete history")
    return checkpoints


@torch.no_grad()
def score(root, starts, out):
    tic = perf_counter()
    inputs = {}
    for first in starts:
        folders = []
        for k in range(3):
            idx = f"{first[0]}{int(first[1:]) + k:03}"
            (folder,) = root.glob(f"sai/*/out/{idx}")
            row = verify(folder)
            if row["id"] != idx or row["target"] != ("gs", "opt0", "opt1")[k]:
                raise ValueError(idx)
            folders.append((folder, row))
        for key in ("split", "seed", "model", "controller", "integration", "path"):
            if len({r[key] for _, r in folders}) != 1:
                raise ValueError(key)
        inputs[first] = folders
    ref = Reference()
    records = []
    for first, group in inputs.items():
        bases = {}
        for folder, row in group:
            history = committed(folder)
            rec = Reconstruction(folder, row)
            path = rec.path
            used = -1
            x = np.empty(0)
            metrics = {}
            duration = json.loads((folder / "result.json").read_text())["wall"]
            for wall in (120, 600, 1800):
                time, state = next(item for item in reversed(history) if item[0] <= wall)
                if used != time:
                    x = rec(state["p"])
                    metrics = ref.physical(x, path)
                    used = time
                entry = dict(
                    id=row["id"],
                    group=first,
                    limit_s=wall,
                    charged_s=min(wall, duration),
                    snapshot_s=time,
                    attempt=state["attempt"],
                    tau=state["tau"],
                    reached=state["tau"] == 1.0,
                    **metrics,
                )
                if row["target"] == "gs":
                    bases[wall] = x, entry
                else:
                    base, other = bases[wall]
                    strength = np.sum(base * ref.dx[:, None] * x) ** 2
                    entry.update(
                        gap=entry["E_eV"] - other["E_eV"],
                        gap_error_meV=entry["delta_meV"] - other["delta_meV"],
                        strength=strength,
                        strength_error=abs(strength - ref.lines[path.k]["x_charge_sq_A2"]),
                    )
                records.append(entry)
        print(first, perf_counter() - tic, flush=True)
    table(out, records)
    write(
        out.with_suffix(".json"), dict(job=os.environ["SLURM_JOB_ID"], seconds=perf_counter() - tic)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("groups", nargs="+")
    args = parser.parse_args()
    score(args.root, args.groups, args.out)
