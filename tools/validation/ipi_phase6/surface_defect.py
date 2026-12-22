"""Offline four-mode response audit in the same finite basis as the path.

Compare signed correction, realized wavefunction and best frozen-energy residual
using either all parameters or the actual first rejected chart. No new trajectory.
"""

import argparse
import json
from pathlib import Path

import torch

from nqs_torch.gradient._product_fit import retract
from nqs_torch.optimizer._projected_correction import signed_step

from ..ipi_phase4.common import reference
from ..ipi_phase5.small_judge import roots
from .surface_judge import replay


@torch.no_grad()
def audit(folder):
    cfg, summary, stamp, model, times, theta = replay(folder)
    if (cfg["family"], cfg["n"], cfg["levels"]) != ("pyra", 4, 17):
        raise ValueError("requires the shifted four-mode benchmark")
    target = int(cfg["target"])
    x = torch.tensor(reference("pyra4").operators(16)[0], dtype=torch.long)
    # Small-space judge only. H is rebuilt by a different implementation.
    panel = (x, torch.zeros(len(x), dtype=torch.float64))
    events = [json.loads(line) for line in (folder / "segments.jsonl").read_text().splitlines()]
    last = events[-1]
    if last["accepted"] or last["start"] != times[-1] or not last["events"]:
        raise ValueError("expected a failed final interval")
    selected = last["events"][0]["directions"]
    for stage, t in [("retained", times[-1]), ("attempt", last["end"])]:
        h, e, u = roots(float(t))
        gap = min(abs(e[j] - e[target]) for j in range(len(e)) if j != target)
        root = torch.from_numpy(u[:, target])

        def score(q):
            q = q / q.norm()
            hq = torch.from_numpy(h @ q.numpy())
            return dict(
                rho_meV=float((hq - (q @ hq) * q).norm() * 1000), F=float((root @ q).square())
            )

        for label, ids in [("pilot", selected), ("full", list(range(len(model.theta))))]:
            model.theta.copy_(theta[-1])
            chart = model.chart(torch.tensor(ids))
            f = chart(x)
            hf = torch.from_numpy(h @ f.numpy())
            step = signed_step(f.T @ f, f.T @ hf)
            q = f[:, 0] / f[:, 0].norm()
            coeff = step.target()
            before = score(q)
            linear = score(f @ coeff)
            fit, distance = retract(model, chart, coeff, panel, panel)
            realized = score(model.amplitude(x))
            # Optimize the fixed-E defect in the entire resolved horizontal
            # space. This oracle uses no inverse and cannot propose a new state.
            z = step.basis
            y = hf - step.energy * f
            r = y @ step.base
            d = torch.linalg.lstsq(y @ z, -r, driver="gelsd", rcond=1.0e-12).solution
            projected = score(q + (f @ z) @ d)
            reachable = (q @ root).square() + ((f @ z).T @ root).square().sum()
            row = dict(
                job=summary["job"],
                seal=stamp,
                stage=stage,
                chart=label,
                tau=t,
                k=target,
                gap_meV=1000 * gap,
                rank=z.size(1),
                before=before,
                linear=linear,
                realized=realized,
                fit=fit,
                distance=distance,
                fixed_E_least_squares=projected,
                fixed_E_step=float(d.norm()),
                span_overlap2=float(reachable),
            )
            print(json.dumps(row, allow_nan=False), flush=True)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    with args.out.open("x") as stream:
        for folder in args.folders:
            for record in audit(folder):
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
