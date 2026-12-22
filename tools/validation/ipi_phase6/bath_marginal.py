"""Paired independent residual checks with the active oscillator integrated out."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide

from .bath_judge import _mass_stats, restore
from .bath_path import Bank
from .bath_response import BathResponse, residual_guide
from .ledger import emit, require
from .path import free_index
from .seal import digest
from .systems import pyrazine


def collapse_site(law, site):
    """Marginal on spectators with a zero placeholder at the summed site."""
    if isinstance(law, PilotMixture):
        rows = law.states.clone()
        rows[:, site] = 0
        # Summation may collapse distinct table rows. Keep all their masses.
        return PilotMixture(
            collapse_site(law.base, site), rows, law.p, mass=law.mass, limit=len(rows)
        )
    if not isinstance(law, ProductGuide) or law.total is not None:
        raise ValueError("requires independent local cutoffs")
    tables = law.tables.clone()
    tables[:, site] = 0
    tables[:, site, 0] = 1
    return ProductGuide(law.weights, tables)


def fields(b, state, law, rows, *, integrate):
    """All oscillator occupations share a passive contraction and one IID draw."""
    site = b.site
    x = rows.clone()
    if integrate:
        x[:, site] = 0
    z, inv = torch.unique(x, dim=0, return_inverse=True)
    prob = torch.cat([law.log_prob(t) for t in z.split(512)])
    spectator = z.clone()
    spectator[:, site] = 0
    passive, selected = torch.unique(spectator, dim=0, return_inverse=True)
    blocks = [b.ladder(r, *state, 1.0) for r in passive.split(256)]
    q, h = (torch.cat(tensors) for tensors in zip(*blocks, strict=True))
    if integrate:
        q, h = q[selected], h[selected]
    else:
        q, h = (a[selected, z[:, site], None] for a in (q, h))
    scale = (-0.5 * prob[:, None]).exp()
    return (scale * q)[inv], (scale * h)[inv]


def paired(b, state, laws, count, key):
    generator = torch.Generator().manual_seed(key)
    # The two estimators use identical joint draws. Energy and residual use
    # independent streams of samples. Never split a ladder into extra samples.
    x, y = [laws[0].draw(count, generator) for _ in range(2)]
    results = []
    for integrate, law in zip((False, True), laws, strict=True):
        q, h = fields(b, state, law, x, integrate=integrate)
        mass = q.square().sum(1)
        energy = (q * h).sum() / mass.sum()
        q, h = fields(b, state, law, y, integrate=integrate)
        norm = q.square().sum(1)
        residual = (h - energy * q).square().sum(1)
        checks = [_mass_stats(a) for a in (mass, norm, residual)]
        results.append(
            dict(
                integrate=integrate,
                count=count,
                seed=key,
                E=float(energy),
                r2=float(1e6 * residual.sum() / norm.sum()),
                ess=min(x[0] for x in checks),
                peak=max(x[1] for x in checks),
                residual_ess=checks[2][0],
                residual_peak=checks[2][1],
            )
        )
    return results


@torch.no_grad()
def run(folder, dest, seed):
    tic = time.perf_counter()
    c, last = restore(folder)
    require(last["tau"] == 1.0, "paired diagnostic requires full coupling")
    n, levels = c["n"], c["levels"]
    op = pyrazine(n, levels)
    idx = free_index(op, c["target"])
    require(idx == c["free_index"], "incorrect anchor")
    b = BathResponse(op, idx, capacity=32768, relaxed=c["relaxed"], enriched=c["enriched"])
    state = Bank(b, 1.0, last["center"], last["frame"], c["seed"]).freeze(last["theta"])
    weights = b.law.weights.clone()
    weights[-1] = 0.002
    base = ProductGuide(
        torch.cat((weights, weights.new_tensor([0.08]))),
        torch.cat((b.law.tables, b.frame.rotation[:, 0].square()[None])),
    )
    x = base.draw(32768, torch.Generator().manual_seed(seed))
    q, h = fields(b, state, base, x, integrate=False)
    e = (q * h).sum() / q.square().sum()
    z = torch.unique(x, dim=0)
    guide = residual_guide(b, state, z, e, base_law=base)
    amps = fields(b, state, base, z, integrate=False)[0].flatten()
    p = torch.cat([base.log_prob(t) for t in z.split(512)]).exp()
    law = PilotMixture(guide, z, amps.square() * p, mass=0.20, limit=1024)
    laws = [law, collapse_site(law, b.site)]
    dest.mkdir(parents=True, exist_ok=False)
    pilots = [paired(b, state, laws, 8192, seed + 1 + i) for i in range(4)]
    low = min(v["ess"] for pair in pilots for v in pair)
    first = 8192
    while first < 131072 and low * first < 256 * 8192:
        first *= 2
    meta = dict(
        job=os.environ["SLURM_JOB_ID"],
        train=c["job"],
        seed=seed,
        state=digest(folder / "states.pt"),
        solver=digest(Path(__file__)),
        panels=32,
        first=first,
        pilots=pilots,
    )
    emit(dest / "budget.json", meta)
    require(low * first >= 256 * 8192, "unresolved pilot")
    records = []
    summary = []
    for group, count in enumerate((first, first * 2)):
        for panel in range(32):
            records.extend(paired(b, state, laws, count, seed + 5 + 32 * group + panel))
        emit(dest / "panels.jsonl", records)
        for integrate in (False, True):
            selected = [
                item
                for item in records
                if item["count"] == count and item["integrate"] == integrate
            ]
            values = np.array([v["r2"] for v in selected])
            margin = values.std(ddof=1) * t.isf(0.05 / (2 * 512), 31) / np.sqrt(32)
            summary.append(
                dict(
                    job=meta["job"],
                    train=c["job"],
                    n=n,
                    levels=levels,
                    target=c["target"],
                    seed=seed,
                    size=count,
                    integrate=integrate,
                    min_ess=min(v["ess"] for v in selected),
                    max_share=max(v["peak"] for v in selected),
                    rho_meV=np.sqrt(values.mean()),
                    upper_meV=np.sqrt(values.mean() + margin),
                    r2_sd=values.std(ddof=1),
                    seconds_both=time.perf_counter() - tic,
                )
            )
            print(summary[-1], flush=True)
    emit(dest / "comparison.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, required=True)
    run(**vars(p.parse_args()))
