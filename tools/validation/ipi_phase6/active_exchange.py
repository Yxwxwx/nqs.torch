"""Restart with bounded support selected only on independent pilot observations."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .active_path import Trial, run
from .seal import digest
from .systems import pyrazine


@torch.no_grad()
def exchange(source, dest, *, directional=False, seed=901027):
    started = perf_counter()
    receipt = json.loads((source / "seal.json").read_text())
    for f in ("trial.jsonl", "path.npz"):
        if digest(source / f) != receipt[f]:
            raise ValueError("damaged pilot source")
    record = json.loads((source / "trial.jsonl").read_text().splitlines()[-1])
    data = np.load(source / "path.npz")
    target = record["target"]
    selected = torch.from_numpy(data["x"])
    trial = Trial(
        pyrazine(4, 17, shifted=True), target, len(selected), 8192, seed, selected=selected
    )
    panels = trial.panels
    p = np.full(len(selected), 1.0 / len(selected))
    t = data["t"][-1]
    y = data["q"][-1]
    inside = np.zeros(len(y))
    outside = np.zeros(len(panels.edges))
    probe = y
    if directional:
        # The previous midpoint approximates the direction of travel. Remove
        # its radial part before scoring support, without a second trained state.
        previous = data["q"][-2]
        mixture = 0.5 * (y * y + previous * previous)
        ids = panels.rng().choice(len(y), panels.n, p=mixture / mixture.sum())
        coeff = (previous[ids] / mixture[ids]) @ y[ids] / ((y[ids] / mixture[ids]) @ y[ids])
        probe = previous - coeff * y
        if np.linalg.norm(probe) < 1.0e-10:
            raise ArithmeticError("unresolved directional pilot")
        probe /= np.linalg.norm(probe)
    for i in range(16):
        q, h, keys, idx = panels.draw(y if i % 2 == 0 else probe, t, p)
        q2 = torch.zeros(len(keys), dtype=q.dtype).index_add_(0, idx, q.square())
        h2 = torch.zeros(len(keys), dtype=h.dtype).index_add_(0, idx, h.square())
        for z, a, b in zip(keys, q2.tolist(), h2.tolist(), strict=True):
            if z in trial.core.states:
                inside[trial.core.states[z]] += a
            elif z in panels.boundary:
                outside[panels.boundary[z]] += b
    inside[trial.core.seeds] = np.inf
    size = min(len(selected) // 8, np.count_nonzero(outside))
    add = np.argsort(-outside)[:size]
    remove = np.argsort(inside)[:size]
    selected = selected.clone()
    selected[remove] = panels.edges[add]
    info = dict(
        job=os.environ["SLURM_JOB_ID"],
        input=receipt,
        pilot_seed=seed,
        prior_seconds=record["elapsed"],
        tau=t,
        draws=(16 + int(directional)) * panels.n,
        directional=directional,
        removed=remove.tolist(),
        new=selected[remove].tolist(),
        fraction=outside[add].sum() / outside.sum(),
        pilot_seconds=perf_counter() - started,
    )
    dest.with_suffix(".pilot.json").write_text(json.dumps(info, allow_nan=False))
    run(dest, target, selected)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--directional", action="store_true")
    parser.add_argument("--seed", type=int, default=901027)
    args = parser.parse_args()
    exchange(args.source, args.dest, directional=args.directional, seed=args.seed)
