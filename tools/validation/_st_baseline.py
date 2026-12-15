"""Native Born tuple training and independent physical Ritz evaluation for Phase II."""

from __future__ import annotations

import json
from dataclasses import asdict
from time import perf_counter

import torch
from _shifted_steps import RefinedMinSR
from _st_paired import Guide, draw
from shifted_molecules import model

from nqs_torch._precision.failure import NumericalSolverError, NumericalValueError
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import NESMetropolis
from nqs_torch.vqs import MultiState


def family(h, cfg, r):
    count = 1 if r["arm"] == "ground" else r["k"] + 1
    split = count if r["arm"] == "nes_total" else 1
    return StateCollection([model(h, r["seed"], cfg["width"], split, j) for j in range(count)])


@torch.no_grad()
def physical(h, net, cfg, seed, stage, step):
    # A fresh common physical measure, with a complete Ritz solve per JK deletion.
    batch = draw(Guide(h.space), cfg[stage], seed, 0, step, stage)
    a = estimate_subspace(h, states=net, sampling=batch)
    d = a.sampling_diagnostics
    healthy = (
        not a.rank_deficient
        and d["statistical_status"] == "valid"
        and a.energy_errors is not None
        and bool(torch.isfinite(a.energy_errors).all())
        and min(d["ritz_importance_ess"]) >= 4
        and max(d["ritz_max_importance_weight"]) < 0.5
    )
    if a.physical_residual_norms is None or a.log_scales is None:
        raise ValueError("physical action and scales required")
    ev: dict = dict(
        healthy=healthy,
        rank=a.effective_rank,
        min_gram=float(a.gram_eigenvalues.min()),
        energies=a.energies.tolist(),
        sigma=a.physical_residual_norms.tolist(),
        radii=None if a.energy_errors is None else (2.13145 * a.energy_errors).tolist(),
        gap_radii=None if a.gap_errors is None else (2.13145 * a.gap_errors).tolist(),
        status=d["statistical_status"],
        ess=d["ritz_importance_ess"],
        max_share=d["ritz_max_importance_weight"],
    )
    if stage == "F":
        c = a.eigenvectors.to(torch.complex128)
        ev.update(scales=a.log_scales.tolist(), real=c.real.tolist(), imag=c.imag.tolist())
    return ev


def train(h, net, cfg, r, out, deadline):
    seed = r["seed"] + (1000003 if r["arm"] == "ground" else 0)
    sampler = NESMetropolis(
        mode="born", guide=Guide(h.space), n_chains=64, sweep_size=1, n_discard=16, n_rethermalize=2
    )
    state = MultiState(
        h.space,
        model=net,
        sampling=sampler,
        n_samples=cfg["tuples"],
        seed=seed + 50000,
        memory=None,
    )
    driver = ExcitedVMC(
        h,
        state=state,
        objective=NES(),
        optimizer=torch.optim.SGD(net.parameters(), lr=cfg["lr"]),
        preconditioner=RefinedMinSR(cfg["ridge"]),
    )
    status = "budget_exhausted"
    passing = 0
    attempt = 0
    with (out / "events.jsonl").open("x") as events:
        for i in range(1, cfg["attempts"] + 1):
            start = perf_counter()
            if start >= deadline:
                break
            attempt = i
            event: dict = dict(attempt=i, tuples=state.n_samples, K=net.n_states)
            try:
                result = driver.step(monitor_update=True)
                event.update(result=asdict(result), decision="accept")
                if i % 5 == 0:
                    tic = perf_counter()
                    ev = physical(h, net, cfg, seed, "V", i)
                    event.update(V=ev, monitor_s=perf_counter() - tic)
                    good = ev["healthy"] and ev["sigma"][-1] <= cfg["stop_sigma"]
                    passing = passing + 1 if good else 0
                    if passing >= 2:
                        status = "stopped_candidate"
            except (NumericalSolverError, NumericalValueError) as exc:
                status = (
                    "solver_failure" if isinstance(exc, NumericalSolverError) else "invalid_measure"
                )
                event.update(decision=status, exception=str(exc))
            event.update(seconds=perf_counter() - start)
            events.write(json.dumps(event, allow_nan=False) + "\n")
            events.flush()
            if status != "budget_exhausted":
                break
    return dict(status=status, accepted=driver.iteration, attempts=attempt)
