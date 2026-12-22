"""Check a retained bath state against the ordered spectrum at its own coupling.

Input is a frozen training trajectory or immutable prefix. The shift is fixed
before measuring anything. The probe uses new IID spectator draws and sums
all occupations of the active oscillator, including amplitude nodes. This
does not replace the final energy, intensity or cost assessments.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from nqs_torch.sampler._marginal import spectator_guide
from nqs_torch.sampler.vibronic import PilotMixture

from .bath_angle import enclose
from .bath_ci import local
from .bath_isolation import _low_strings
from .bath_judge import _mass_stats, restore
from .bath_path import Bank
from .bath_response import BathResponse, residual_guide
from .ledger import emit, require
from .path import free_index
from .seal import digest
from .systems import pyrazine


def _ladders(b, state, rows):
    return tuple(
        torch.cat(parts)
        for parts in zip(*(b.ladder(x, *state, state[0]) for x in rows.split(256)), strict=True)
    )


def _panel(b, state, law, energy, seed, size):
    draws = law.draw(size, torch.Generator().manual_seed(seed))
    rows, inverse = torch.unique(draws, dim=0, return_inverse=True)
    prob = torch.cat([law.log_prob(x) for x in rows.split(256)]).exp()
    psi, image = _ladders(b, state, rows)
    norm = (psi.abs().square().sum(1) / prob)[inverse]
    residual = ((image - energy * psi).abs().square().sum(1) / prob)[inverse]
    ne, npk = _mass_stats(norm)
    re, rpk = _mass_stats(residual)
    return dict(
        seed=seed,
        size=size,
        unique=len(rows),
        norm=float(norm.mean()),
        residual=float(residual.mean()),
        ess=min(ne, re),
        peak=max(npk, rpk),
    )


def _summary(panels):
    # Bound the numerator and denominator separately at this frozen shift.
    # These are empirical Student margins, not distribution-free bounds.
    count = len(panels)
    require(count == 32, "incomplete panel set")
    factor = float(t.isf(0.05 / (2 * 512), count - 1)) / math.sqrt(count)

    def moment(key, sign):
        values = np.array([p[key] for p in panels])
        return float(values.mean() + sign * factor * values.std(ddof=1))

    floor = moment("norm", -1)
    upper = moment("residual", 1)
    require(floor > 0 and math.isfinite(upper), "unresolved residual moments")
    ess = min(p["ess"] for p in panels)
    peak = max(p["peak"] for p in panels)
    return dict(
        size=panels[0]["size"],
        minimum_ess=ess,
        peak=peak,
        rho=math.sqrt(moment("residual", 0) / moment("norm", 0)),
        upper=math.sqrt(upper / floor),
        stats_ok=ess >= 32 and peak <= 0.10,
    )


def _retained(b, state, pilot, cfg, low_count, extra):
    n, levels = cfg["n"], cfg["levels"]
    h, _, rotation = local(n, levels)
    unitary = rotation.transpose(0, 2, 1) @ b.frame.rotation.numpy()
    phase = np.sign(unitary.diagonal(axis1=1, axis2=2))
    np.testing.assert_allclose(unitary, phase[:, :, None] * np.eye(levels), rtol=1e-10, atol=1e-10)
    low, _ = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), low_count, 0)
    words = torch.nn.functional.pad(torch.tensor(low, dtype=torch.long), (1, 0))
    combined, inv = torch.unique(torch.cat((words, pilot)), dim=0, return_inverse=True)
    available = torch.ones(len(combined), dtype=torch.bool)
    available[inv[: len(words)]] = False
    amplitudes, _ = _ladders(b, state, combined)
    score = amplitudes[available].abs().square().sum(1)
    ids = torch.argsort(score, descending=True, stable=True)[:extra]
    selected = torch.cat([inv[: len(words)], torch.where(available)[0][ids]])
    rows = combined[selected, 1:].numpy()
    signs = phase[0, None, :] * phase[np.arange(1, n), rows].prod(1)[:, None]
    return rows, (signs * amplitudes[selected].numpy())[:, 1::2]


@torch.no_grad()
def run(folder, dest, point, seed, low_count, extra):
    start = time.perf_counter()
    require(point >= 1 and extra >= 0 and low_count > 0, "invalid point or support")
    cfg, last = restore(folder)
    records = torch.load(folder / "states.pt", weights_only=True, map_location="cpu", mmap=True)
    events = [
        event
        for row in map(json.loads, (folder / "trial.jsonl").read_text().splitlines())
        if row["accept"]
        for event in row["events"][1:]
    ]
    require(len(events) == len(records) and point <= len(events), "unknown retained point")
    item = records[point - 1]
    ev = events[point - 1]
    require(ev["tau"] == item["tau"] <= last["tau"], "coupling mismatch")
    checks = ev["steps"][-1]["checks"]
    energy = sum(c["energy"] for c in checks) / len(checks)
    op = pyrazine(cfg["n"], cfg["levels"])
    index = free_index(op, cfg["target"])
    require(cfg["free_index"] == index and cfg["sign"] == (-1) ** index, "branch mismatch")
    b = BathResponse(
        op,
        index,
        poles=cfg.get("poles", 20),
        capacity=32768,
        relaxed=cfg["relaxed"],
        enriched=cfg["enriched"],
    )
    require(b.site == 0, "unexpected flipping mode")
    state = Bank(b, item["tau"], item["center"], item["frame"], cfg["seed"]).freeze(item["theta"])
    dest.mkdir(parents=True, exist_ok=False)
    pilot = spectator_guide(b.law, b.site).draw(65536, torch.Generator().manual_seed(seed))
    pilot = torch.unique(pilot, dim=0)
    rows, lower = _retained(b, state, pilot, cfg, low_count, extra)
    np.savez(dest / "basis.npz", rows=rows, lower=lower)
    guide = residual_guide(b, state, pilot, energy)
    mass = _ladders(b, state, pilot)[0].abs().square().sum(1)
    law = PilotMixture(spectator_guide(guide, b.site), pilot, mass, mass=0.2, limit=1024)
    pilots = [_panel(b, state, law, energy, seed + i, 8192) for i in range(1, 5)]
    size = 8192
    minimum = min(r["ess"] for r in pilots)
    while size < 131072 and minimum * size < 256 * 8192:
        size *= 2
    meta: dict[str, object] = dict(
        job=os.environ["SLURM_JOB_ID"],
        source=digest(Path(__file__)),
        angle=digest(Path(__file__).with_name("bath_angle.py")),
        seal=digest(folder / "seal.json"),
        basis=digest(dest / "basis.npz"),
        point=point,
        index=index,
        tau=item["tau"],
        energy=energy,
        seed=seed,
        low_count=low_count,
        extra=extra,
        retained=len(rows),
        pilots=pilots,
        size=size,
    )
    emit(dest / "budget.json", meta)
    require(minimum * size >= 256 * 8192, "insufficient pilot ESS")
    groups = []
    with (dest / "panels.jsonl").open("x") as f:
        for k in range(2):
            panels = []
            for i in range(32):
                r = _panel(b, state, law, energy, seed + 5 + 32 * k + i, size * (k + 1))
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
                panels.append(r)
            groups.append(_summary(panels))
            print(groups[-1], flush=True)
    rho = max(g["upper"] for g in groups)
    meta.update(
        groups=groups,
        stats_ok=all(g["stats_ok"] for g in groups),
        residual_upper=rho,
        measure_seconds=time.perf_counter() - start,
    )
    emit(dest / "measurement.json", meta)
    try:
        result = enclose(
            cfg["n"],
            cfg["levels"],
            item["tau"],
            index=index,
            energy=energy,
            residual_upper=rho,
            passive=rows,
            lower=lower,
            low_count=low_count,
            window=0.001,
        )
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        result = {"unresolved": str(exc)}
    meta.update(result=result, seconds=time.perf_counter() - start)
    emit(dest / "angle.json", meta)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("point", type=int, help="One-based retained midpoint or endpoint")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--low-count", type=int, default=512)
    p.add_argument("--extra", type=int, default=128)
    run(**vars(p.parse_args()))
