"""Paired frozen-state evaluation and out-of-pool SR test at the physical Hamiltonian."""

import json
import os
from pathlib import Path
from typing import Any

import torch

from nqs_torch.estimator._product_forms import pool_forms
from nqs_torch.estimator._product_guard import _core_moments, residual_pilot
from nqs_torch.sampler.vibronic import PilotMixture, ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.split import energy_sr
from tools.validation.ipi_ppp.trial import clock


def paired(a, b):
    # Rows in a block are paired before deleting that block.
    x = a.sum(0)
    jk = x - a.reshape(32, -1).sum(1)
    y = b.sum(0)
    return torch.cat(((x / y).reshape(1), jk / (y - b.reshape(32, -1).sum(1))))


def stats(x):
    return [float(x[0]), float((31 / 32) ** 0.5 * (x[1:] - x[1:].mean()).norm())]


@torch.no_grad()
def run():
    t = clock()
    torch.use_deterministic_algorithms(True)
    case = "gs"
    op, template, old, meta, _ = restore(case, 0)
    model = template.source
    core = template.profiles.new.y
    root = Path("runs/ipi_ppp_repair4/saved")
    prior = Path("runs/ipi_ppp_repair/validation/3872171")
    log = json.loads((root / "log.json").read_bytes())
    initial = json.loads((prior / "log.json").read_bytes())
    assert (
        initial["meta"] == meta
        and initial["legs"][-1]["sha"] == log["initial"]
        and log["coupling"] == [1.0] * 3
    )
    files = [(6, prior / "leg1.pt", log["initial"])] + [
        (s["step"], root / f"vmc{s['step']}.pt", s["sha"]) for s in log["checks"]
    ]
    seed = 1887411200

    def panels(n, inc):
        return ProductPanels(old.electronic, old.vibration, n, seed + inc)

    out: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"], seed=seed, states=[], transport=False
    )

    def save():
        out.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated())
        Path("out/log.json").write_text(json.dumps(out, allow_nan=False))

    p = panels(32768, 0)
    p1, p2 = p.pools(), p.pools()
    first = prev = None
    for n, path, sha in files:
        assert digest(path) == sha
        model.theta = torch.nn.Parameter(
            torch.load(path, map_location="cuda", weights_only=True)["theta"].clone()
        )
        e = paired(*_core_moments(op, model, 1.0, p1, core, None, 512))
        r2 = paired(*_core_moments(op, model, 1.0, p2, core, e[0], 512))
        if first is None or prev is None:
            first = prev = e
        item = dict(
            n=n,
            sha=sha,
            energy=stats(e),
            rho=stats(r2.sqrt()),
            change=stats(e - prev),
            since6=stats(e - first),
        )
        out["states"].append(item)
        prev = e
        print(item, flush=True)
        save()
    # Evaluate each candidate on every other pool without reselecting the tangent.
    p = panels(8192, 10000)
    rows, mass, chart = residual_pilot(op, model, 1.0, p, width=log["width"])
    k = model.n_electronic
    p.electronic = PilotMixture(p.electronic, rows[:, :k], mass)
    p.vibration = PilotMixture(p.vibration, rows[:, k:], mass)
    forms = [pool_forms(op, chart.left, chart.right, chart.mix, *p.pools(), 1.0) for _ in range(8)]
    out["pool_tests"] = []
    for i, (g, h) in enumerate(forms):
        rec: dict[str, Any] = dict(train=i)
        a = energy_sr(g, h, rec)
        rec["delta"] = [float(a @ v @ a / (a @ u @ a) - v[0, 0] / u[0, 0]) for u, v in forms]
        out["pool_tests"].append(rec)
        print(rec, flush=True)
    save()


if __name__ == "__main__":
    run()
