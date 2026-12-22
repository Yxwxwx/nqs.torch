"""Fail closed on an altered matrix, controller, physical input, environment or source."""

import argparse
import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import torch

from .run import sha, training
from .small import execute
from .transport import Settings


def validate(lock, digest):
    if sha(lock) != digest:
        raise ValueError("manifest hash mismatch")
    spec = json.loads(lock.read_text())
    for name, expected in spec["files"].items():
        if sha(Path(name)) != expected:
            raise ValueError(f"input changed: {name}")
    return spec


def main(lock, digest, out, ids):
    spec = validate(lock, digest)
    matrix = Path(spec["matrix"])
    with matrix.open() as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream)}
    for idx in ids:
        row = rows[idx]
        if row["split"] != "formal" or row != spec["rows"][idx]:
            raise ValueError(f"unregistered formal ID: {idx}")
        ppp = row["system"] == "ppp"
        stack = dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            scipy=scipy.__version__,
        )
        if stack != spec["gpu" if ppp else "cpu"]:
            raise RuntimeError(f"stack mismatch: {stack}")
        if ppp:
            if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != spec["card"]:
                raise RuntimeError("expected one registered V100")
            route = row["controller"]
            settings = Settings(
                controller=spec["Cstar"] if route == "Cstar" else route,
                draws=8192 if row["integration"] == "joint_mc" else 0,
            )
            if asdict(settings) != spec["settings"][idx]:
                raise ValueError("solver configuration mismatch")
            training(row, out / idx, "cuda", settings)
        else:
            execute(matrix, out, [idx], formal=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("sha256")
    ap.add_argument("out", type=Path)
    ap.add_argument("ids", nargs="+")
    args = ap.parse_args()
    main(args.manifest, args.sha256, args.out, args.ids)
