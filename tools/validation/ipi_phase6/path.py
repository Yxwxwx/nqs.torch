"""Run one streaming development trajectory. No ED, saved roots or plan imports."""

import argparse
import hashlib
import json
import os
import resource
from pathlib import Path

import torch

from nqs_torch.driver import ProductPolicy, VibronicPath
from nqs_torch.models.vibronic import low_products
from nqs_torch.sampler.vibronic import stencil_guide

from .step import make, sync
from .systems import PYRA_BANDS, pyrazine_label


def free_index(op, target):
    if target in PYRA_BANDS:
        label = pyrazine_label(target, op.modes)
        values = torch.linalg.eigvalsh(op.local_matrices())
        for index, (_, occ) in enumerate(low_products(values, op.offset, op.parity, 128)):
            if occ == label:
                return index
        raise ValueError("anchor absent from the first 128 free branches")
    if target in ("gs", "opt0", "opt1"):
        return int(target == "opt1")
    return int(target)


def run(a):
    args = {k: v for k, v in vars(a).items() if k not in ("out", "resume", "pause")}
    if not a.resume:
        a.out.mkdir(parents=True, exist_ok=True)
        with (a.out / "config.json").open("x") as file:
            json.dump(args, file)
    name = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()
    tick = sync(a.device)
    case = (a.family, a.n, a.levels, a.target)
    vmc = make(case, a)
    model = vmc.state.model.state_view(0)
    chain = a.family == "ppp"
    if getattr(a, "coulomb", False):
        from .coulomb import with_coulomb

        if not (chain and a.conditioned):
            raise ValueError("Coulomb probes require conditioned chain channels")
        with_coulomb(model, vmc.H)
    if getattr(a, "charge_products", False):
        from .coulomb import add_charge_products

        if (
            not getattr(a, "coulomb", False)
            or getattr(a, "linked", False)
            or getattr(a, "dressed", False)
        ):
            raise ValueError("reserve surplus channels exclusively for the Coulomb products")
        add_charge_products(model, vmc.H)
    if getattr(a, "linked", False):
        from .linked import add_linked

        if not (chain and a.conditioned):
            raise ValueError("linked probes require conditioned chain channels")
        add_linked(model, vmc.H)
    if getattr(a, "dressed", False):
        from .dressed import add_dressing

        if not (chain and a.conditioned):
            raise ValueError("dressed probes require conditioned chain channels")
        add_dressing(model, vmc.H)
    if getattr(a, "mixed_response", False):
        from .mixed_response import attach, fit

        if not (chain and getattr(a, "dressed", False) and getattr(a, "cross", False)):
            raise ValueError("mixed probes require dressed vacuum profiles with the linked product")
        transform, info = fit(vmc.H, model, vmc.state.sampling.electronic, a.count, a.seed + 751)
        attach(model, vmc.H, transform)
        print(json.dumps(dict(pilot=info), allow_nan=False), flush=True)
    if getattr(a, "cross", False) or hasattr(a, "gram_rtol"):
        from nqs_torch.optimizer import IPISolver

        panels = vmc.state.sampling
        if getattr(a, "cross", False):
            from .cross import CrossState

            model = CrossState(model, panels.electronic, a.count, a.seed + 47111)
        solver = IPISolver(rcond=getattr(a, "gram_rtol", 1e-9))
        vmc = VibronicPath(vmc.H).driver(model, panels, solver=solver)
    if getattr(a, "complete", False):
        from nqs_torch.models._vibronic_response import complete_oscillator_bank

        if chain:
            raise ValueError("oscillator completion requires a two-surface operator")
        op = vmc.H
        model.vibration.products.copy_(
            complete_oscillator_bank(
                model.vibration.products, op.local_matrices(), op.offset, op.parity, total=op.total
            )
        )
    if getattr(a, "returns", False):
        from .collective import return_products

        if chain or not a.response or getattr(a, "complete", False):
            raise ValueError("return probes require the original two-surface response bank")
        op = vmc.H
        values = torch.linalg.eigvalsh(op.local_matrices())
        label = low_products(values, op.offset, op.parity, free_index(op, a.target) + 1)[-1][1]
        model.vibration.products.copy_(return_products(op, model.vibration.products, label))
    if hasattr(a, "frame"):
        from .oscillator_frame import condition

        if chain or a.frame < 0 or not a.response:
            raise ValueError("require a surface bank and a nonnegative count of nearby labels")
        vmc.state.sampling.vibration = condition(
            model, vmc.H, free_index(vmc.H, a.target), a.count, a.seed + 47111, a.frame
        )
    else:
        vmc.state.sampling.vibration = stencil_guide(
            model.vibration.products, reflect=chain, pair=chain, total=getattr(vmc.H, "total", None)
        )
    tol = {"ppp": 0.004, "bedt": 0.00005, "pyra": 0.0001}[a.family]
    policy = ProductPolicy(tol, backend=a.backend, width=a.m)
    path = VibronicPath(vmc.H, tag=name)

    def record(event):
        with (a.out / "segments.jsonl").open("a") as f:
            print(json.dumps(event, allow_nan=False), file=f)
        print(
            event["attempt"],
            event["start"],
            event["end"],
            event.get("reason", "accepted"),
            event["seconds"],
            flush=True,
        )

    index = free_index(vmc.H, a.target)
    result = vmc.transport(
        path=path,
        target=(index,),
        policy=policy,
        checkpoint=a.out / "branch.pt",
        resume=a.resume,
        callback=record,
        initial_seconds=sync(a.device) - tick,
        max_attempts=a.pause,
        max_seconds=a.seconds,
    )
    summary = dict(
        status=result.status,
        reason=result.reason,
        tau=result.coordinate,
        accepted=result.accepted,
        attempts=result.attempts,
        wall=result.elapsed,
        stats=result.estimates,
        rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        job=os.getenv("SLURM_JOB_ID"),
    )
    if a.device == "cuda":
        summary.update(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            free=torch.cuda.mem_get_info()[0],
        )
    print(json.dumps(summary), flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("family")
    parser.add_argument("n", type=int)
    parser.add_argument("levels", type=int)
    parser.add_argument("target")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default="joint")
    parser.add_argument("--seconds", type=float, default=1200.0)
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--m", type=int, default=12)
    parser.add_argument("--seed", type=int, default=104109)
    parser.add_argument("--response", action="store_true")
    parser.add_argument("--charge-products", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--coulomb", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--linked", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--dressed", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--mixed-response", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--cross", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--gram-rtol", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--complete", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--frame", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--returns", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--conditioned", action="store_true")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--pause", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
