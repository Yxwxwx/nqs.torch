"""Small development trials on real Hamiltonians. No endpoint certification."""

import argparse
import json
import os
import resource
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.driver import VibronicPath
from nqs_torch.estimator._product_forms import joint_forms, pool_forms
from nqs_torch.estimator._product_guard import observe
from nqs_torch.gradient._product_fit import retract
from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.sampler.vibronic import ProductPanels

from .banks import prepare
from .systems import operator


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def make(case, args):
    family, n, levels, target = case
    op = operator(family, n, levels, target, args.device)
    model, e, v = prepare(
        op,
        target,
        getattr(args, "capacity", None) or args.m,
        args.seed,
        linear=getattr(args, "linear", False),
        response=getattr(args, "response", False),
        conditioned=getattr(args, "conditioned", False),
    )
    panels = ProductPanels(e, v, args.count, args.seed + 901)
    return VibronicPath(op).driver(model, panels)


@torch.no_grad()
def run(case, args, mode, folder):
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = sync(args.device)
    vmc = make(case, args)
    op = vmc.H
    model = vmc.state.model.state_view(0)
    panels = vmc.state.sampling
    checkpoint = folder / "before.pt"
    torch.save(dict(state=model.state_dict(), cursor=panels.cursor), checkpoint)
    chart = model.chart()
    x, _ = panels.joint()
    direction = model.theta.new_ones(len(model.theta))
    jvp = model.jvp(x, direction)
    jerr = float((jvp - chart(x)[:, 1:] @ direction).abs().max())
    assert jerr < 1.0e-10
    pre = observe(op, model, args.tau, panels)
    t0 = sync(args.device)
    if mode == "pools":
        s, k = pool_forms(op, chart.left, chart.right, chart.mix, *panels.pools(), tau=args.tau)
    else:
        s, k = joint_forms(op, chart, *panels.joint(), tau=args.tau)
    t1 = sync(args.device)
    steps = [signed_step(s, k, hermitian=h) for h in (False, True)]
    step = steps[0]
    coeff = step.target()
    t2 = sync(args.device)
    error, distance = retract(model, chart, coeff, panels.joint(), panels.joint())
    t3 = sync(args.device)
    post = observe(op, model, args.tau, panels)
    t4 = sync(args.device)
    limit = dict(ppp=0.004, pyra=0.0001, bedt=0.00005)[case[0]]
    approved = bool(post["upper"] <= limit and error <= 0.1 and post["norm_ess"] >= 32)
    torch.save(
        dict(state=model.state_dict(), cursor=panels.cursor, s=s, k=k, coeff=coeff),
        folder / "candidate.pt",
    )
    # Demonstrate a rejection followed by exact continuation, even when a candidate is good.
    cursor = panels.cursor
    saved = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(saved["state"])
    assert panels.cursor == cursor and torch.allclose(
        chart(x)[:, 0], model.amplitude(x), rtol=1.0e-12, atol=1.0e-18
    )
    torch.save(dict(state=model.state_dict(), cursor=cursor), folder / "restored.pt")
    fresh = make(case, args)
    restored = torch.load(folder / "restored.pt", weights_only=True)
    fresh.state.model.state_view(0).load_state_dict(restored["state"])
    fresh.state.sampling.cursor = restored["cursor"]
    for x1, x2 in zip(panels.joint(), fresh.state.sampling.joint(), strict=True):
        assert torch.equal(x1, x2)
    t5 = sync(args.device)
    record = dict(
        case=case,
        job=os.environ["SLURM_JOB_ID"],
        mode=mode,
        N=args.count,
        m=args.m,
        tau_trial=args.tau,
        rank=len(step.spectrum),
        negative=int((step.spectrum < 0).sum()),
        defect=float(step.defect),
        skew=float(step.skew),
        raw_norm=float(step.coefficients.norm()),
        hermitian_norm=float(steps[1].coefficients.norm()),
        fit=error,
        distance=distance,
        initial=pre,
        candidate=post,
        approval_test=approved,
        jvp_error=jerr,
        forced_rollback=True,
        resumed=True,
        committed_tau=0.0,
        times=[t0 - start, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4],
        total=t5 - start,
        rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if args.device == "cuda":
        record.update(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            free=torch.cuda.mem_get_info()[0],
        )
    print(json.dumps(record), flush=True)
    (folder / "result.json").write_text(json.dumps(record, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("family", choices=["bedt", "pyra", "ppp"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--tau", type=float, default=1 / 32)
    parser.add_argument("--seed", type=int, default=104101)
    parser.add_argument("--m", type=int, default=12)
    a = parser.parse_args()
    cases = {
        "ppp": [(30, 3, "opt0"), (30, 6, "gs"), (18, 3, "opt0"), (10, 3, "gs"), (6, 3, "opt1")],
        "bedt": [(2, 24, "16"), (2, 24, "gs")],
        "pyra": [(24, 16, "nu1"), (24, 24, "nu6a_nu1"), (8, 16, "nu1"), (4, 17, "9")],
    }
    for n, levels, target in cases[a.family]:
        for backend in ["pools", "joint"] if a.family == "ppp" else ["joint"]:
            folder = a.out / f"{a.family}-{n}-{levels}-{target}-{backend}"
            folder.mkdir(exist_ok=False, parents=True)
            run((a.family, n, levels, target), a, backend, folder)
