"""Paired cold PPP paths. Fixed-work probes never promote a checkpoint."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

from nqs_torch.driver import VibronicPath
from nqs_torch.estimator._product_forms import pool_forms
from nqs_torch.estimator._product_guard import observe, residual_pilot, weighted_distance
from nqs_torch.gradient._product_fit import retract
from nqs_torch.hamiltonian._peierls_path import Coupling
from nqs_torch.optimizer import IPISolver
from nqs_torch.optimizer._projected_correction import _horizontal
from nqs_torch.sampler.vibronic import PilotMixture, ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.trial import clock


def energy_sr(g, h, log):
    # Exact line minimization of the measured energy along the natural gradient.
    base, basis, e, mat, z = _horizontal(g, h, 1e-6, None)
    force = basis.T @ (z @ base)
    if not force.norm() > 0:
        raise ArithmeticError("stationary energy")
    d = -force / force.norm()
    k = d @ mat @ d
    f = force.norm()
    optimum = (2 * f) / (torch.hypot(k, 2 * f) + k) if k > 0 else torch.ones_like(k)
    step = optimum.clamp_max(0.15)
    log.update(rank=len(force), energy=float(e), force=float(f), step=float(step))
    return base + step * (basis @ d)


def advance(op, m, p, steps, solver, width, mode):
    rows, mass, chart = residual_pilot(op, m, 1.0, p, width=width)
    el, vib = p.electronic, p.vibration
    log: dict[str, Any] = dict(cursor=p.cursor, columns=chart.indices.tolist())
    steps.append(log)
    try:
        if float(mass.sum()) > 1.0e-24:
            split = m.n_electronic
            p.electronic = PilotMixture(el, rows[:, :split], mass)
            p.vibration = PilotMixture(vib, rows[:, split:], mass)
        ep, vp = p.pools()
        g, h = pool_forms(op, chart.left, chart.right, chart.mix, ep, vp, 1.0)
        if mode == "sr":
            target = energy_sr(g, h, log)
        elif mode == "ipi":
            direction = solver.solve_moments(g, h)
            log.update(
                rank=len(direction.spectrum),
                energy=float(direction.energy),
                defect=float(direction.defect),
            )
            target = direction.target()
        else:
            raise ValueError(mode)
        err, size = retract(m, chart, target, p.joint(), p.joint())
        log.update(fit=err, displacement=size)
        if not err <= 0.1:
            raise ArithmeticError("retraction_limited")
    finally:
        p.electronic, p.vibration = el, vib


def protocol(case, arm, mode):
    if mode is None:
        return "sr" if case == "gs" and arm == "direct" else "ipi"
    if mode not in ("sr", "ipi"):
        raise ValueError(mode)
    return mode


@torch.no_grad()
def main(case, arm, width="96", mode=None):
    mode = protocol(case, arm, mode)
    t = clock()
    op, model, old, meta, _ = restore(case, 0)
    # Only the original free-start basis is shared. Discard every fitted readout and profile.
    m = model.source
    m.theta = torch.nn.Parameter(torch.zeros_like(m.theta))
    s = meta["tau"]
    joint = (s, s, s)
    path = {
        "direct": [(1.0, 1.0, 1.0)] * 2,
        "sync": [(s / 2,) * 3, joint],
        "split": [(s, s, 0.0), joint],
        "sub": [(s, 0.0, 0.0), (0.0, s, 0.0)],
        "e_first": [(s, 0.0, 0.0), joint],
        "v_first": [(0.0, s, 0.0), joint],
    }[arm]
    seed = (755300000 if arm == "direct" else 740300000) + 10000 * int(case == "opt")

    def sampler(key):
        return ProductPanels(old.electronic, old.vibration, 8192, seed + key)

    p = sampler(0)
    start = observe(op, m, 0.0, sampler(3000), core=model.profiles.new.y)
    assert start["rho"] < 1.0e-9
    data: dict[str, Any] = dict(
        mode=mode,
        width=int(width),
        job=os.environ["SLURM_JOB_ID"],
        start=start,
        path=path,
        meta=meta,
        seed=seed,
        legs=[],
    )
    for i, abc in enumerate(path):
        if arm == "sub":
            m.theta.zero_()
        theta = m.theta.clone()
        h = Coupling(*abc).apply(op)
        solver = None
        if mode == "ipi":
            solver = IPISolver(rcond=meta["rtol"])
            VibronicPath(h).driver(m, p, solver=solver)._validate_pair()
        leg: dict[str, Any] = dict(abc=abc, steps=[])
        data["legs"].append(leg)
        try:
            for j in range(3):
                advance(h, m, p, leg["steps"], solver, int(width), mode)
                leg["steps"][-1].update(elapsed=clock() - t)
        except ArithmeticError as exc:
            leg.update(rejected=str(exc))
            m.theta.copy_(theta)
        leg["check"] = observe(h, m, 1.0, sampler(4000 + 50 * i), core=model.profiles.new.y)
        leg["verify"] = observe(h, m, 1.0, sampler(5000 + 50 * i), core=model.profiles.new.y)
        _, leg["overlap"] = weighted_distance(m, theta, m.theta, p)
        save = Path(f"out/leg{i}.pt")
        torch.save(dict(theta=m.theta.detach(), cursor=p.cursor), save)
        leg.update(sha=digest(save), elapsed=clock() - t)
        data.update(peak=torch.cuda.max_memory_allocated(), elapsed=clock() - t)
        Path("out/log.json").write_text(json.dumps(data, allow_nan=False))
        print(abc, leg["verify"], flush=True)
        if "rejected" in leg and arm != "sub":
            break


if __name__ == "__main__":
    main(*sys.argv[1:])
