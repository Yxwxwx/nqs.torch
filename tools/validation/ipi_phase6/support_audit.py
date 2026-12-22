"""Quantify structural support loss independently of parameter optimization.

Only for the shifted four-mode ED judge. If all product factors vanish at
a configuration, its amplitude is zero for every finite choice of readout
parameters. Projection onto the union of supports therefore bounds squared
overlap from above, even allowing arbitrary readouts on the supported rows.
"""

import argparse
import json
import os
from pathlib import Path

import torch

from ..ipi_phase4.common import reference
from ..ipi_phase5.small_judge import roots
from .surface_judge import replay


@torch.no_grad()
def inspect(folder):
    cfg, summary, seal, model, times, states = replay(folder)
    if (cfg["family"], cfg["n"], cfg["levels"]) != ("pyra", 4, 17):
        raise ValueError("only the small four-mode oracle is supported")
    x = torch.tensor(reference("pyra4").operators(16)[0], dtype=torch.long)
    bank = model.vibration.products
    # Use elementwise exact zeros. A tiny product or underflow in a long
    # product must never be treated as an identically forbidden amplitude.
    mask = torch.ones((len(x), len(bank)), dtype=torch.bool)
    for i in range(x.shape[1]):
        mask &= bank[:, i, :].T[x[:, i]] != 0
    missing = ~mask.any(1)
    for theta in (states[0], states[-1]):
        if torch.count_nonzero(model.amplitude(x[missing], theta)):
            raise ArithmeticError("support mask disagrees with the state")
    k = int(cfg["target"])
    for tau in sorted(set((0.0, float(times[-1]), 1.0))):
        _, e, u = roots(tau)
        exact = torch.from_numpy(u[:, k])
        absent = missing * exact.square()
        weights, idx = absent.topk(6)
        yield dict(
            job=os.environ["SLURM_JOB_ID"],
            source_job=summary["job"],
            seal=seal,
            k=k,
            tau=tau,
            dimension=len(x),
            reachable=int((~missing).sum()),
            missing_mass=float(absent.sum()),
            fidelity_ceiling=float(exact[~missing].square().sum()),
            gap_meV=1000 * min(abs(e[k] - v) for j, v in enumerate(e) if j != k),
            top_missing=[
                dict(occupations=x[i].tolist(), probability=float(w))
                for w, i in zip(weights, idx, strict=True)
                if w > 1.0e-22
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    with args.out.open("x") as stream:
        for folder in args.folders:
            for row in inspect(folder):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(row["k"], row["tau"], row["reachable"], row["fidelity_ceiling"], flush=True)
