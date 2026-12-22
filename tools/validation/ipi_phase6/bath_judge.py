"""Post-seal repeated measurements with a separately computed truncated CI control."""

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nqs_torch.models.vibronic import Features
from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide

from .bath_bound import ground_bounds
from .bath_response import BathResponse, residual_guide
from .ledger import emit, require
from .path import free_index
from .seal import digest
from .systems import pyrazine


def _mass_stats(mass):
    total = mass.sum()
    require(bool(torch.isfinite(total) & (total > 0)), "unresolved importance mass")
    return float(total.square() / mass.square().sum()), float(mass.max() / total)


def _pilot_size(proposal, physical, energy, dest, seed):
    """Freeze the evaluation budget on four disjoint pilot panels."""
    pilot = []
    for j in range(4):
        y = proposal.draw(8192, torch.Generator().manual_seed(seed + j + 1))
        z, inv = torch.unique(y, dim=0, return_inverse=True)
        q, h = physical(z).T
        inverse = torch.cat([proposal.log_prob(x) for x in z.split(512)]).neg().exp()
        norm, _ = _mass_stats((q.square() * inverse)[inv])
        residual, _ = _mass_stats(((h - energy * q).square() * inverse)[inv])
        pilot.append(min(norm, residual))
    size = 8192
    while size < 131072 and min(pilot) * size / 8192 < 256:
        size *= 2
    locked = dict(seed=seed, minimum_ess=pilot, size=size, panels=32, family=512)
    (dest / "budget.json").write_text(json.dumps(locked, allow_nan=False))
    require(min(pilot) * size / 8192 >= 256, "insufficient pilot ESS for capped budget")
    return size


def restore(folder):
    seal = json.loads((folder / "seal.json").read_text())
    require(set(seal) == {"states.pt", "config.json", "trial.jsonl"}, "incomplete training seal")
    require(
        all(digest(folder / name) == sig for name, sig in seal.items()),
        "training file digest mismatch",
    )
    c = json.loads((folder / "config.json").read_text())
    states = torch.load(folder / "states.pt", weights_only=True)
    require(len(states) > 0, "empty trajectory")
    times = []
    cursor = 0
    last = 0.0
    for row in map(json.loads, (folder / "trial.jsonl").read_text().splitlines()):
        require(
            row["start"] == last < row["end"] <= 1 and row["cursor"] > cursor,
            "trajectory is not contiguous",
        )
        cursor = row["cursor"]
        if not row["accept"]:
            continue
        require(0 <= row["distance"] <= 0.01 and row["ov"] >= 0.9, "failed distance or overlap")
        require(
            [v["tau"] for v in row["events"]] == [row["end"], (last + row["end"]) / 2, row["end"]],
            "wrong midpoint",
        )
        for v in row["events"]:
            require(v["ov"] >= 0.9 and "reject" not in v, "invalid accepted update")
            require(all(p["fit"] <= 0.1 for p in v["steps"]), "failed neural fit")
            checks = v["steps"][-1]["checks"]
            require(len(checks) == 2, "missing independent check")
            for r in checks:
                require(
                    0 <= r["upper"] <= min(0.0001, 0.2 * r["gap"])
                    and min(r["ess"], r["norm_ess"]) >= 32
                    and r["rank"] == c["rank"]
                    and r["sign"] == c["sign"]
                    and (c.get("guard") != "pole4" or r["inertia"] == c["free_index"]),
                    "failed physical or statistical gate",
                )
        times.extend([(last + row["end"]) / 2, row["end"]])
        last = row["end"]
    require([item["tau"] for item in states] == times, "state sequence mismatch")
    return c, states[-1]


@torch.no_grad()
def run(folder, ref, dest, seed, *, ladder_pilot=False, confirm=False):
    tic = time.perf_counter()
    c, record = restore(folder)
    require(record["tau"] == 1.0, "path did not reach the full operator")
    dest.mkdir(exist_ok=False)
    op = pyrazine(c["n"], c["levels"])
    idx = free_index(op, c["target"])
    require(c["sign"] == (-1) ** idx, "orientation mismatch")
    if c.get("guard") == "pole4":
        require(c["free_index"] == idx, "wrong free index")
    b = BathResponse(
        op, idx, capacity=32768, relaxed=c.get("relaxed", False), enriched=c.get("enriched", False)
    )
    theta = record["theta"]
    net = Features(1, len(theta), torch.Generator().manual_seed(c["seed"]))
    features = net(torch.arange(op.levels, dtype=torch.double)[:, None])
    coefficients = (
        torch.cat(
            [
                torch.ones(op.levels, 1, dtype=torch.double),
                theta * (1 + 0.1 * torch.tanh(features * theta)),
            ],
            1,
        )
        @ record["frame"].T
    )

    def physical(x):
        out = []
        for r in x.split(512):
            q, h, d, u = b.split(b.prepare(r), 1.0, record["center"])
            i = r[:, b.site]
            amp = (q * coefficients[i]).sum(1)
            image = (
                h * coefficients[i]
                + d * coefficients[(i - 1).clamp_min(0)]
                + u * coefficients[(i + 1).clamp_max(op.levels - 1)]
            ).sum(1)
            out.append(torch.stack([amp, image], 1))
        return torch.cat(out)

    with np.load(ref) as npz:
        data = dict(npz)
    require(not idx or len(data["e"]) == idx + 2, "CI column index mismatch")
    require(
        ref.name.endswith("-1.0.npz") and data["rows"].shape[1] == op.modes,
        "wrong CI endpoint",
    )
    rot = torch.from_numpy(data["rotation"])
    signs = (rot * b.frame.rotation).sum(1)
    torch.testing.assert_close(signs.abs(), torch.ones_like(signs), rtol=1e-12, atol=1e-12)
    rows = torch.from_numpy(data["rows"]).long()
    oracle = torch.from_numpy(data["amplitudes"][:, int(idx != 0)]) * signs.gather(1, rows.T).prod(
        0
    )
    require(abs(float(oracle.norm()) - 1.0) < 1.0e-8, "non-normalized CI wavefunction")

    def condon(x):
        return b.frame.rotation[:, 0].gather(1, x.T).prod(0) * (x[:, b.site] % 2 == 0)

    p_ref = (oracle[rows[:, b.site] % 2 == 0]).square().sum()
    a_ref = oracle @ condon(rows)
    table = dict(zip(map(tuple, rows.tolist()), oracle.tolist(), strict=True))

    gen = torch.Generator().manual_seed(seed)
    tables = b.law.tables.clone()
    weights = b.law.weights.clone()
    weights[-1] = 0.002
    vac = b.frame.rotation[:, 0].square()
    tables = torch.cat((tables, vac[None]))
    base = ProductGuide(torch.cat((weights, weights.new_tensor([0.08]))), tables)
    x, hits = torch.unique(base.draw(32768, gen), dim=0, return_counts=True)
    p = torch.cat([base.log_prob(z) for z in x.split(512)])
    q, h = physical(x).T
    w = hits * (-p).exp()
    e = (w * q * h).sum() / (w * q * q).sum()
    if ladder_pilot:
        proposal = residual_guide(b, (1.0, record["center"], coefficients), x, e, base_law=base)
    else:
        proposal = PilotMixture(base, x, w * (h - e * q).square(), mass=0.35, limit=512)
    if confirm:
        # Combine a frozen norm proposal with the residual proposal. Each
        # table contains unique rows, so their squared amplitudes enter once.
        proposal = PilotMixture(proposal, x, q.square(), mass=0.20, limit=1024)
    target = torch.tensor([table.get(tuple(y), 0.0) for y in x.tolist()], dtype=torch.double)
    scale = (q * w * target).sum() / (q * q * w).sum()
    require(scale.isfinite() and scale.abs() > 0.1, "unresolved pilot overlap")
    meta: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"],
        seed=seed,
        ladder_pilot=ladder_pilot,
        train=c["job"],
        state=digest(folder / "states.pt"),
        reference=digest(ref),
        eref=float(data["e"][idx]),
        s2ref=float(p_ref),
        cref=float(a_ref.square()),
    )
    estimates = []
    first = _pilot_size(proposal, physical, e, dest, seed) if confirm else 8192
    sizes = (first, 2 * first)
    if confirm:
        gen.manual_seed(seed + 5)
        meta["confirm"] = True
    with (dest / "panels.jsonl").open("x") as fp:
        for size in sizes:
            batch = max(1, min(4, 65536 // size))
            for group in range(32 // batch):
                y = torch.cat([proposal.draw(size, gen) for _ in range(3 * batch)])
                z, inv = torch.unique(y, dim=0, return_inverse=True)
                prob = torch.cat([proposal.log_prob(part) for part in z.split(512)])
                weight = (-0.5 * prob).exp()
                refq = torch.tensor(
                    [table.get(tuple(v), 0.0) for v in z.tolist()], dtype=torch.double
                )
                stats = (
                    torch.cat((physical(z), refq[:, None], condon(z)[:, None]), 1) * weight[:, None]
                )
                p = stats[inv].reshape(batch, 3, size, 4)
                active = (y[:, b.site] % 2 == 0).reshape(batch, 3, size)
                for i, row in enumerate(p):
                    q, h, _, _ = row[0].T
                    e = (q @ h) / (q @ q)
                    q, h, _, _ = row[1].T
                    r = (h - e * q).square()
                    info = dict(
                        E=float(e),
                        r2=float(1e6 * r.sum() / (q @ q)),
                        ess=float(r.sum().square() / r.square().sum()),
                        peak=float(r.max() / r.sum()),
                        norm_ess=float((q @ q) ** 2 / q.pow(4).sum()),
                    )
                    if confirm:
                        norms = [_mass_stats(panel[:, 0].square()) for panel in row]
                        info["norm_ess"] = min(s for s, _ in norms)
                        info["norm_peak"] = max(v for _, v in norms)
                    q, _, v, vacuum = row[2].T
                    # Write the rescaled sampled wavefunction as reference + diff.
                    # Use the known unit reference norm for the control variate.
                    diff = scale * q - v
                    correction = diff * (diff + 2 * v)
                    norm = 1 + correction.mean()
                    err = (diff.square().mean() - (diff * v).mean().square()) / norm
                    info.update(
                        F=1 - float(err),
                        s2=float((p_ref + (correction * active[i, 2]).mean()) / norm),
                        condon=float((a_ref + (vacuum * diff).mean()).square() / norm),
                    )
                    item = dict(
                        **meta,
                        panel=batch * group + i,
                        size=size,
                        **info,
                        seconds=time.perf_counter() - tic,
                    )
                    estimates.append(item)
                    print(json.dumps(item, allow_nan=False), file=fp, flush=True)
    result = []
    for count in sizes:
        rows = [r for r in estimates if r["size"] == count]
        require(len(rows) == 32, "missing panels")
        summary: dict[str, Any] = dict(
            samples=count,
            min_ess=min(r["ess"] for r in rows),
            min_norm=min(r["norm_ess"] for r in rows),
            peak=max(r["peak"] for r in rows),
        )
        factor = 3.0
        if confirm:
            from scipy.stats import t

            summary["norm_peak"] = max(r["norm_peak"] for r in rows)
            factor = float(t.isf(0.05 / (2 * 512), len(rows) - 1))
            summary["factor"] = factor
        for key in ("E", "r2", "F", "s2", "condon"):
            values = [r[key] for r in rows]
            summary[key] = statistics.mean(values)
            summary[key + "_margin"] = factor * statistics.stdev(values) / math.sqrt(len(rows))
        summary["delta_CI_meV"] = 1000 * (summary["E"] - meta["eref"])
        summary["rms_meV"] = math.sqrt(summary["r2"])
        summary["upper_meV"] = math.sqrt(summary["r2"] + summary["r2_margin"])
        if not idx:
            try:
                summary.update(
                    ground_bounds(
                        op.modes,
                        op.levels,
                        1.0,
                        energy_upper=summary["E"] + summary["E_margin"],
                        rho_upper=summary["upper_meV"] / 1000,
                    )
                )
            except ArithmeticError:
                summary["isolation"] = "unresolved"
        result.append({**meta, **summary})
    emit(dest / "summary.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ladder-pilot", action="store_true")
    p.add_argument(
        "--confirm", action="store_true", help="Pilot-locked panel sizes and simultaneous intervals"
    )
    run(**vars(p.parse_args()))
