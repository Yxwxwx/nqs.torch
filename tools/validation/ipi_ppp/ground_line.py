"""Freeze a direct energy SR direction and minimize its held Rayleigh quotient."""

import json
import os
import sys
from copy import copy
from pathlib import Path
from typing import Any

import torch

from nqs_torch.estimator._product_forms import pool_forms
from nqs_torch.estimator._product_guard import _core_moments, residual_pilot
from nqs_torch.gradient._product_fit import retract
from nqs_torch.sampler.vibronic import PilotMixture, ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.ground_probe import paired, stats
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.split import energy_sr
from tools.validation.ipi_ppp.trial import clock


def held_fraction(base, target, g, h):
    """Minimize E(base + t*(target-base)) on 0 <= t <= 1, including endpoints."""
    span = torch.stack([base, target - base], dim=1)
    gram = span.T @ g @ span
    k = span.T @ h @ span
    lower, info = torch.linalg.cholesky_ex((gram + gram.T) * 0.5)
    if info:
        raise ArithmeticError("unresolved SR line")
    inv = torch.linalg.solve_triangular(
        lower, torch.eye(2, dtype=g.dtype, device=g.device), upper=False
    )
    _, vectors = torch.linalg.eigh(inv @ ((k + k.T) * 0.5) @ inv.T)
    a, b = inv.T @ vectors[:, 0]
    if a != 0 and 0 < b / a < 1:
        return float(b / a)
    return float(target @ h @ target / (target @ g @ target) < k[0, 0] / gram[0, 0])


@torch.no_grad()
def run():
    t = clock()
    torch.use_deterministic_algorithms(True)
    op, template, old, _, _ = restore("gs", 0)
    m = template.source
    core = template.profiles.new.y
    root = Path("runs/ipi_ppp_repair4/saved")
    log = json.loads((root / "log.json").read_bytes())
    source = root / "vmc24.pt"
    assert digest(source) == log["checks"][-1]["sha"]
    theta = torch.load(source, map_location="cuda", weights_only=True)["theta"]
    m.theta = torch.nn.Parameter(theta.clone())
    seed = 1887711200
    p = ProductPanels(old.electronic, old.vibration, 8192, seed)
    rows, mass, chart = residual_pilot(op, m, 1.0, p, width=log["width"])
    k = m.n_electronic
    p.electronic = PilotMixture(p.electronic, rows[:, :k], mass)
    p.vibration = PilotMixture(p.vibration, rows[:, k:], mass)

    def average(n):
        pairs = [
            pool_forms(op, chart.left, chart.right, chart.mix, *p.pools(), 1.0) for _ in range(n)
        ]
        return tuple(torch.stack(arr).mean(0) for arr in zip(*pairs, strict=True))

    if len(sys.argv) > 2:
        path = Path(sys.argv[2])
        if digest(path) != sys.argv[3]:
            raise ValueError("wrong frozen matrix archive")
        train, select, check = torch.load(path, weights_only=True, map_location="cuda")
        p.cursor += 2 * 3 * 4
    else:
        train, select, check = average(4), average(4), average(4)
    torch.save((train, select, check), "out/forms.pt")
    out: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"],
        seed=seed,
        initial=digest(source),
        forms=digest(Path("out/forms.pt")),
        cases=[],
    )
    target = energy_sr(train[0], train[1], out)
    base = torch.zeros_like(target)
    base[0] = train[0][0, 0].rsqrt()
    frac = held_fraction(base, target, *select)
    fit, test = p.joint(), p.joint()
    # Draw once as before, chunk only the large row by component density array.
    law = copy(old.vibration)
    law.log_prob = lambda x: torch.cat([old.vibration.log_prob(z) for z in x.split(2048)])
    fresh = ProductPanels(old.electronic, law, 32768, seed + 10000)
    p1, p2 = fresh.pools(), fresh.pools()
    e0 = None
    print("selected", frac, flush=True)
    for f in dict.fromkeys([0.0, 1.0, frac]):
        m.theta.copy_(theta)
        a = base + f * (target - base)
        changes = [
            float(a @ h @ a / (a @ g @ a) - h[0, 0] / g[0, 0]) for g, h in (train, select, check)
        ]
        loss, size = retract(m, chart, a, fit, test) if f else (0.0, 0.0)
        e = paired(*_core_moments(op, m, 1.0, p1, core, None, 512))
        r2 = paired(*_core_moments(op, m, 1.0, p2, core, e[0], 512))
        if e0 is None:
            e0 = e
        rec = dict(
            fraction=f,
            changes=changes,
            fit=loss,
            size=size,
            energy=stats(e),
            rho=stats(r2.sqrt()),
            delta=stats(e - e0),
        )
        out["cases"].append(rec)
        out.update(fraction=frac, elapsed=clock() - t, peak=torch.cuda.max_memory_allocated())
        print(rec, flush=True)
        Path("out/log.json").write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    run()
