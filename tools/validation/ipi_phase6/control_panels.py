"""Independent physical panels for post-seal VMC and NES control endpoints.

A dedicated IID stream determines the NES subspace rotation. The independent
energy, residual and observable streams never select states or step sizes.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.estimator._product_forms import row_action
from nqs_torch.estimator._product_guard import physical_rows
from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide, stencil_guide

from .physical import SurfaceHeads, build
from .seal import verify


def draw(laws, n, seed):
    blocks = []
    logp = []
    for j, law in enumerate(laws):
        if law is None:
            continue
        gen = torch.Generator(device=laws[1].tables.device).manual_seed(seed + 20_000_000 * j)
        x = law.draw(n, gen)
        logp.append(torch.cat([law.log_prob(z) for z in x.split(512)]))
        blocks.append(x)
    return torch.cat(blocks, 1), torch.exp(-0.5 * torch.stack(logp).sum(0))[:, None]


def bath_law(model):
    # Use equal anchor weights. Include one-hop images, including nodes.
    k = len(model.theta)
    raw = []
    for p in model.products:
        z = stencil_guide(p)
        raw.append((z.tables, z.weights / k))
    u, idx = torch.unique(torch.cat([x for x, _ in raw]), dim=0, return_inverse=True)
    w = u.new_zeros(len(u)).index_add_(0, idx, torch.cat([x for _, x in raw]))
    return None, ProductGuide(w, u)


def rows(op, model, x):
    if isinstance(model, SurfaceHeads):
        blocks = [row_action(op, z, model.values, 1.0, edge_chunk=2048) for z in x.split(512)]
        return tuple(torch.cat(a) for a in zip(*blocks, strict=True))
    q, hq = physical_rows(op, model, x, 1.0, chunk=2048)
    return q[:, None], hq[:, None]


def rotation(op, model, laws, seed):
    if not isinstance(model, SurfaceHeads):
        x, _ = draw(laws, 8, seed)
        q, hq = rows(op, model, x)
        v, hv = row_action(op, x, lambda y: model.amplitude(y)[:, None], 1.0)
        torch.testing.assert_close(v, q, rtol=1.0e-10, atol=1.0e-11)
        torch.testing.assert_close(hv, hq, rtol=1.0e-10, atol=1.0e-11)
        return q.new_ones(1, 1)
    k = len(model.theta)
    s = model.theta.new_zeros(k, k)
    h = torch.zeros_like(s)
    for i in range(8):
        x, w = draw(laws, 8192, seed + i)
        q, hq = rows(op, model, x)
        s.addmm_((q * w).T, q * w)
        h.addmm_((q * w).T, hq * w)
    e, u = torch.linalg.eigh(s)
    if not e[0] > 1.0e-12 * e[-1]:
        raise ArithmeticError("singular independent rotation")
    r = u * e.rsqrt()
    _, v = torch.linalg.eigh(r.T @ ((h + h.T) * 0.5) @ r)
    return (r @ v) * (8192 * 8) ** 0.5


def guided_law(op, model, laws, c, seed):
    # Fit a discrete residual component from a stream disjoint from rotation,
    # budget selection and every measured quantity. Never discard the floor.
    locations = []
    amplitudes = []
    images = []
    for i in range(8):
        x, w = draw(laws, 8192, seed + 8 + i)
        q, hq = rows(op, model, x)
        locations.append(x)
        amplitudes.append((q @ c) * w)
        images.append((hq @ c) * w)
    f, hf = torch.cat(amplitudes), torch.cat(images)
    energy = (f * hf).sum(0) / f.square().sum(0)
    score = (hf - f * energy).square()
    score = score / score.sum(0).clamp_min(torch.finfo(score.dtype).tiny)
    if not score.sum() > 0:
        return laws
    return None, PilotMixture(laws[1], torch.cat(locations), score.sum(1), mass=0.4, limit=4096)


def panel(op, model, laws, c, seed, n):
    def estimate(offset):
        x, w = draw(laws, n, seed + offset)
        q, hq = rows(op, model, x)
        return (q @ c) * w, (hq @ c) * w

    q, hq = estimate(0)
    norm = q.square().sum(0)
    e = (q * hq).sum(0) / norm
    v, hv = estimate(1)
    square = (hv - v * e).square()
    rho2 = square.sum(0) / v.square().sum(0)
    x, w = draw(laws, n, seed + 2)
    if isinstance(model, SurfaceHeads):
        raw = torch.cat([model.values(b) for b in x.split(1024)])
        mass = ((raw @ c) * w).square()
        condon = (model.values(torch.zeros_like(x[:1])) @ c).square()[0] / mass.mean(0)
        probs = mass / mass.sum(0)
        obs = dict(
            condon=condon.tolist(),
            surface2=probs[op.surface(x) == 1].sum(0).tolist(),
            occupancy=(probs.T @ x.double()).tolist(),
        )
    else:
        raw = torch.cat([model.amplitude(b) for b in x.split(2048)])
        mass = (raw[:, None] * w).square()
        probs = mass / mass.sum(0)
        obs = dict(occupancy=(probs.T @ x[:, 2 * op.n :].double()).tolist())
    checks = torch.stack((q.square(), v.square(), square, mass))
    den = checks.sum(1, keepdim=True)
    ratios = checks / den.clamp_min(torch.finfo(den.dtype).tiny)
    ess = ratios.square().sum(1).clamp_min(1.0 / n).reciprocal()
    return dict(
        seed=seed,
        count=n,
        energy=e.tolist(),
        rho2=rho2.tolist(),
        min_ess=ess.amin(0).tolist(),
        max_mass=ratios.amax((0, 1)).tolist(),
        node_rho2=(square.masked_fill(v != 0, 0).sum(0) / v.square().sum(0)).tolist(),
        zero_mass=(den == 0).squeeze(1).any(0).tolist(),
        **obs,
    )


@torch.no_grad()
def run(folder, device, request, *, pilot_only=False):
    start = perf_counter()
    seal = verify(folder)
    cfg = json.loads((folder / "config.json").read_bytes())
    if cfg["n"] < 8:
        raise ValueError("use full small-space scoring")
    op, model, panels = build(dict(cfg, device=device))
    saved = torch.load(folder / "branch.pt", weights_only=True, map_location=device)
    model.load_state_dict(saved["model"])
    laws = (
        bath_law(model)
        if isinstance(model, SurfaceHeads)
        else (panels.electronic, stencil_guide(model.vibration.products, reflect=True, pair=True))
    )
    seed = 710_000_000 + int(request[2:]) * 100_000
    c = rotation(op, model, laws, seed)
    if isinstance(model, SurfaceHeads):
        laws = guided_law(op, model, laws, c, seed)
    out = folder / "evaluation"
    out.mkdir(exist_ok=False)
    with (out / "panels.jsonl").open("x") as stream:

        def batch(n, reps, offset):
            z = []
            for i in range(reps):
                data = panel(op, model, laws, c, seed + offset + i * 3, n)
                print(json.dumps(data, allow_nan=False), file=stream, flush=True)
                z.append(min(data["min_ess"]))
            print(n, reps, min(z), perf_counter() - start, flush=True)
            return sum(z) / len(z)

        pilot = batch(8192, 4, 16)
        n = 8192
        while n < 131072 and pilot * n / 8192 < 256:
            n *= 2
        policy = dict(
            id=request,
            job=os.environ["SLURM_JOB_ID"],
            seal=seal,
            seed=seed,
            device=device,
            size=n,
            rotation=c.tolist(),
            pilot_only=pilot_only,
        )
        (out / "design.json").write_text(json.dumps(policy, allow_nan=False))
        if not pilot_only:
            batch(n, 32, 64)
            batch(n * 2, 32, 192)
    policy["seconds"] = perf_counter() - start
    (out / "measurement.json").write_text(json.dumps(policy, allow_nan=False))
    print(request, n, policy["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("request")
    p.add_argument("--device", default="cpu")
    p.add_argument("--pilot-only", action="store_true")
    args = p.parse_args()
    run(args.folder, args.device, args.request, pilot_only=args.pilot_only)
