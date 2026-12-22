"""Post-seal, common-coupling PPP optical pilot. No identity assessment."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.estimator._product_guard import physical_rows
from nqs_torch.hamiltonian.vibronic import PeierlsChain
from nqs_torch.sampler.vibronic import stencil_guide

from .banks import prepare
from .ledger import read, require, trajectory
from .seal import verify


def state(path, device):
    cfg = read(path / "config.json")
    summary = read(path / "summary.json")
    receipt = read(path / "receipt.json")
    seal = verify(path)
    require(receipt["train_hash"] == seal and cfg["family"] == "ppp", path)
    op = PeierlsChain(cfg["n"], nmax=cfg["levels"] - 1, device=device)
    m, g, _ = prepare(
        op,
        cfg["target"],
        cfg["capacity"],
        cfg["seed"],
        response=True,
        conditioned=True,
        linear=cfg.get("linear", False),
    )
    if g is None:
        raise ValueError("missing electronic guide")
    saved = torch.load(path / "branch.pt", weights_only=True, map_location=device)
    m.load_state_dict(saved["model"])
    checkpoints = {summary["tau"]: m.theta.clone()}
    if "steps" not in summary:
        times, _, _ = trajectory(path, cfg, summary)
        checkpoints[0.0] = torch.zeros_like(m.theta)
        for line in (path / "segments.jsonl").read_text().splitlines():
            event = json.loads(line)
            if event["accepted"]:
                checkpoints[event["end"]] = m.theta.new_tensor(event["params"])
                checkpoints[(event["start"] + event["end"]) / 2] = m.theta.new_tensor(
                    event["midpoint"]
                )
        require(sorted(checkpoints) == times and torch.equal(m.theta, checkpoints[times[-1]]), path)
    return cfg, op, m, g, checkpoints, seal, receipt["id"]


def local_images(model, x, n, levels):
    # Each hop is within one ordered spin string. The displacement
    # convention is B=(b+b†)/2. Retain all valid one-row moves.
    d = x[:, : 2 * n].reshape(len(x), 2, n)
    y = x[:, 2 * n :]
    rr, ss, ii = torch.where(d[:, :, 1:] != d[:, :, :-1])
    j = ss * n + ii
    z = x[rr]
    ids = torch.arange(len(rr), device=x.device)
    z[ids, j] = 1 - z[ids, j]
    z[ids, j + 1] = 1 - z[ids, j + 1]
    bond = model.theta.new_zeros((len(x), n - 1))
    bond.index_put_((rr, ii), model.amplitude(z), accumulate=True)
    position = bond.new_zeros((len(x), n))
    for sign in (1, -1):
        rr, ii = torch.where(y < levels - 1 if sign == 1 else y > 0)
        z = x[rr]
        z[torch.arange(len(z), device=x.device), ii + 2 * n] += sign
        element = (y[rr, ii] + int(sign == 1)).double().sqrt() * 0.5
        position[rr, ii] += element * model.amplitude(z)
    return bond, position


def profile(op, model, x, w, tau):
    q, h = physical_rows(op, model, x, tau, chunk=1024)
    values = q * w
    norm = values @ values
    weights = values * w / norm
    energy = weights @ h
    n = op.n
    part = [local_images(model, z, n, op.levels) for z in x.split(256)]
    b, r = (weights @ torch.cat(items) for items in zip(*part, strict=True))
    occ = values.square() @ x[:, 2 * n :].double() / norm
    prob = values.square() / norm
    return (
        values / norm.sqrt(),
        float(energy),
        dict(
            energy=float(energy),
            bonds=b.tolist(),
            B=r.tolist(),
            displacement_difference=r.diff().tolist(),
            occupancy=occ.tolist(),
            mean_phonons=float(occ.mean()),
            ess=float(1 / prob.square().sum()),
            max_mass=float(prob.max()),
        ),
    )


@torch.no_grad()
def run(inputs, out, key, device, reps, count):
    start = perf_counter()

    def name(i):
        return f"VI{i:03d}"

    c, op, g, dg, a, hg, source = state(inputs / name(key), device)
    b, _, e, de, p, he, other = state(inputs / name(key + 1), device)
    require(
        c["target"] == "gs"
        and b["target"] == "opt0"
        and source == name(key)
        and other == name(key + 1),
        source,
    )
    require(all(b[k] == c[k] for k in ("seed", "n", "levels", "capacity", "count")), source)
    require(torch.equal(g.vibration.products, e.vibration.products), source)
    tau = max(a.keys() & p.keys())
    g.theta.copy_(a[tau])
    e.theta.copy_(p[tau])
    v = stencil_guide(g.vibration.products, reflect=True, pair=True)
    pos = op.positions[:, 0]
    with (out / (source + ".jsonl")).open("x") as f:
        for rep in range(reps):
            seed = 1_300_000_000 + key * 100_000 + 4 * rep

            def rng(i):
                return torch.Generator(device=device).manual_seed(seed + i)

            pick = torch.rand(count, 1, generator=rng(0), device=device) < 0.5
            d = torch.where(pick, dg.draw(count, rng(1)), de.draw(count, rng(2)))
            y = v.draw(count, rng(3))
            x = torch.cat((d, y), 1)
            logp = (
                torch.logaddexp(dg.log_prob(d), de.log_prob(d))
                - math.log(2)
                + torch.cat([v.log_prob(z) for z in y.split(512)])
            )
            w = (-0.5 * logp).exp()
            q, e0, r0 = profile(op, g, x, w, tau)
            r, e1, r1 = profile(op, e, x, w, tau)
            dipole = (d[:, : op.n] + d[:, op.n :] - 1).double() @ pos
            amp = float((q * r) @ dipole)
            result = dict(
                job=os.environ["SLURM_JOB_ID"],
                ids=[source, other],
                seals=[hg, he],
                tau=tau,
                seed=seed,
                count=count,
                diagnostic_only=True,
                ground=r0,
                optical=r1,
                dipole=amp,
                strength=amp**2,
                gap=e1 - e0,
                wall=perf_counter() - start,
            )
            print(json.dumps(result, allow_nan=False), file=f, flush=True)
            print(source, tau, rep, result["gap"], result["strength"], result["wall"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+", type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--count", type=int, default=8192)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for key in args.keys:
        run(args.inputs, args.out, key, args.device, args.reps, args.count)
