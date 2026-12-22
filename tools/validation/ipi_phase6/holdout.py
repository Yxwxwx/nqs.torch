"""Independent joint-row diagnostic of a sealed, possibly incomplete IPI path.

Never assign an identity or a physical pass from sampling alone. The pilot is
kept separate from the two fixed-size confirmation streams.
"""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.estimator._product_forms import row_action
from nqs_torch.estimator._product_guard import physical_rows
from nqs_torch.models.vibronic import orbital_frame
from nqs_torch.sampler.vibronic import DeterminantGuide, ProductGuide, stencil_guide

from .surface_judge import replay
from .systems import operator


def proposal(model, config):
    chain = config["family"] == "ppp"
    e = None
    if chain:
        e = DeterminantGuide(
            orbital_frame(config["n"], device=model.theta.device),
            optical=config["target"] != "gs",
            uniform=0.15,
        )
    z = stencil_guide(model.vibration.products, reflect=chain, pair=chain)
    # Merge repeated product laws before evaluating the mixture. Keep the
    # uniform mass intact and flatten the remaining component distribution.
    tables, indices = torch.unique(z.tables[:-1], dim=0, return_inverse=True)
    p = z.weights.new_zeros(len(tables)).index_add_(0, indices, z.weights[:-1]).pow(0.9)
    return e, ProductGuide(
        torch.cat((0.95 * p / p.sum(), z.weights[-1:])), torch.cat((tables, z.tables[-1:]))
    )


def diagnostics(mass):
    total = mass.sum()
    if not (total > 0 and total.isfinite()):
        return 0.0, 1.0
    prob = mass / total
    return float(prob.square().sum().reciprocal()), float(prob.max())


def sample(op, model, laws, tau, seed, count):
    electronic, vibration = laws

    def part(law, substream):
        gen = torch.Generator(device=model.theta.device).manual_seed(substream)
        rows = law.draw(count, gen)
        density = torch.cat([law.log_prob(block) for block in rows.split(512)])
        return rows, density

    def draw(stream):
        x, p = part(vibration, seed + stream)
        if electronic is not None:
            # Disjoint across requests as well as between factors.
            d, logd = part(electronic, 20_000_000 + seed + stream)
            x, p = torch.cat((d, x), 1), p + logd
        return x, (-0.5 * p).exp()

    x, w = draw(0)
    q, hq = physical_rows(op, model, x, tau, chunk=256 if model.n_electronic else 128)
    # Cross-check the accelerated action against individually connected rows.
    sl = slice(0, 8)
    direct = row_action(op, x[sl], lambda y: model.amplitude(y)[:, None], tau)
    for actual, oracle in zip((q, hq), direct, strict=True):
        torch.testing.assert_close(actual[sl], oracle.flatten(), atol=1.0e-11, rtol=1.0e-10)
    q = q * w
    energy = q @ (hq * w) / (q @ q)
    ess, high = diagnostics(q.square())
    x, w = draw(1)
    v, hv = physical_rows(op, model, x, tau, chunk=256 if model.n_electronic else 128)
    sq = ((hv - energy * v) * w).square()
    den = (v * w).square()
    ess2, high2 = diagnostics(den)
    essr, highr = diagnostics(sq)
    result = dict(
        seed=seed,
        count=count,
        energy=float(energy),
        rho2=float(sq.sum() / den.sum()),
        norm_ess=min(ess, ess2),
        max_norm=max(high, high2),
        residual_ess=essr,
        max_residual=highr,
        zero_center_count=int((v == 0).sum()),
        zero_center_rho2=float(sq[v == 0].sum() / den.sum()),
    )
    if not model.n_electronic:
        x, w = draw(2)
        m = (w * model.amplitude(x)).square()
        result.update(
            surface2=float(m[op.surface(x) == 1].sum() / m.sum()),
            occupancies=((m / m.sum()) @ x.double()).tolist(),
            condon=float(model.amplitude(torch.zeros_like(x[:1]))[0].square() / m.mean()),
        )
    return result


@torch.no_grad()
def evaluate(folder, out, device, *, confirm=False, point=-1):
    start = perf_counter()
    config, summary, seal, model, times, theta = replay(folder)
    if config["n"] < 8:
        raise ValueError("use the small-space ED judge")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if receipt["train_hash"] != seal or receipt["job"] != summary["job"]:
        raise ValueError("receipt does not match checkpoint")
    key = receipt["id"]
    point = point if point >= 0 else len(times) - 1
    tau = float(times[point])
    op = operator(config["family"], config["n"], config["levels"], config["target"], device)
    model.theta.copy_(theta[point])
    model = model.to(device)
    laws = proposal(model, config)
    seed = 260000000 + int(key[2:]) * 100000 + point * 256
    out.mkdir(parents=True, exist_ok=False)
    with (out / "panels.jsonl").open("x") as stream:

        def batch(size, offset, repeats):
            results = []
            for i in range(repeats):
                result = sample(op, model, laws, tau, seed + offset + 3 * i, size)
                print(json.dumps(result, allow_nan=False), file=stream, flush=True)
                results.append(result)
            return results

        pilot = batch(8192, 0, 4)
        # Use the smaller mean ESS as a conservative pilot estimate.
        ess = min(sum(x[k] for x in pilot) / 4 for k in ("norm_ess", "residual_ess"))
        n = 8192
        while n < 131072 and ess * n / 8192 < 256:
            n *= 2
        policy = dict(
            id=key,
            job=os.environ["SLURM_JOB_ID"],
            train_hash=seal,
            source_job=summary["job"],
            device=device,
            point=point,
            tau=tau,
            size=n,
            seed=seed,
        )
        (out / "design.json").write_text(json.dumps(policy))
        if confirm:
            batch(n, 16, 32)
            batch(2 * n, 128, 32)
    meta = dict(
        **policy,
        seconds=perf_counter() - start,
        pilot_mean_energy=sum(z["energy"] for z in pilot) / 4,
        pilot_rho_meV=1000 * math.sqrt(sum(z["rho2"] for z in pilot) / 4),
        min_ess=min(min(z["norm_ess"], z["residual_ess"]) for z in pilot),
        max_fraction=max(max(z["max_norm"], z["max_residual"]) for z in pilot),
        mode="confirmation" if confirm else "pilot",
    )
    (out / "measurement.json").write_text(json.dumps(meta, allow_nan=False))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--point", type=int, default=-1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    evaluate(args.folder, args.out, args.device, point=args.point, confirm=args.confirm)
