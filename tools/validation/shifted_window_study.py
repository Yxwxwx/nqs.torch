"""Fixed-source inversion controls. No physical parameter update is counted."""

import argparse
import json
import os
from pathlib import Path

import _st11_recovery as r
import _st11_resolvent as b
import shifted_campaign as w
import torch
from _st11_window import Window, clock, equation, geometry
from shifted_window import inputs

from nqs_torch.local_energy._one_hop import OneHop


def correction(eq, model, rhs, mode):
    # An ordinary projected iteration uses two real networks.
    values = [eq.evaluate(n) for n in model]
    error = values[0][1] + 1j * values[1][1] - rhs
    if mode == "diagonal":
        target = error / eq.diagonal()[:, None]
    elif mode == "damped":
        diag = eq.diagonal()
        target = error * diag.conj()[:, None] / (diag.abs().square() + eq.eta**2)[:, None]
    else:
        target = -1j * error
    pieces = []
    for net, block in zip(model, (target.real, target.imag), strict=True):
        raw = b.center_design(net, eq.x, eq.weights)
        delta, _, _ = b.regularized(raw, block, 0.1)
        pieces.append(delta)
        del raw
    return torch.cat(pieces), error


def accelerated(history):
    # Real affine combination of parameters. Differences of the full complex
    # residuals on the very same panel set its coefficients.
    residuals = torch.stack([torch.view_as_real(pair[1]).flatten() for pair in history], 1)
    params = torch.stack([pair[0] for pair in history], 1)
    differences = residuals[:, :-1] - residuals[:, [-1]]
    c, info = b.least_squares(differences, -residuals[:, [-1]])
    coeff = torch.cat([c.flatten(), 1 - c.sum().view(1)])
    return params @ coeff, dict(norm=coeff.norm(), rank=info["retained_rank"])


def projected(eq, m, model, mode, cap):
    joint = torch.nn.ModuleList(model)
    rhs = m.amplitude(eq.x) * eq.weights[:, None] * eq.eta
    history = []
    count = 0
    tic = 0.0
    while count < 8:
        start = clock(eq.x.device)
        d, error = correction(eq, model, rhs, mode)
        count += 1
        extra = {}
        if mode == "anderson":
            origin = torch.nn.utils.parameters_to_vector(joint.parameters())
            history = (history + [(origin - 0.05 * d, error)])[-3:]
            if len(history) > 1:
                extrapolated, extra = accelerated(history)
                d = (origin - extrapolated) / 0.05
        if mode == "extragradient":
            previous = [p.clone() for p in joint.parameters()]
            b.move(joint, d, 0.05, cap)
            d, _ = correction(eq, model, rhs, mode)
            count += 1
            for p, x in zip(joint.parameters(), previous, strict=True):
                p.copy_(x)
        delta = b.move(joint, d, 0.05, cap)
        tic += clock(eq.x.device) - start
        if count in (1, 2, 4, 8):
            eye = torch.eye(m.n_states, device=eq.x.device)
            coeff = torch.cat((eye, 1j * eye))
            yield (
                count,
                b.Fitted(list(model), coeff, [], count),
                dict(time=tic, displacement=delta, extrapolate=extra, real_actions=2 * count),
            )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("seed", type=int)
    p.add_argument("inputs", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--rows", type=int, default=36)
    p.add_argument("--draws", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.001)
    p.add_argument("--exact", action="store_true")
    return p.parse_args()


@torch.no_grad()
def study(a):
    torch.set_default_dtype(torch.float64)
    h = inputs(a)
    m = r.matched(h, a)
    root = a.root / a.case / str(a.seed)
    root.mkdir(parents=True, exist_ok=True)
    trial = Window(h, m, a)
    start = clock(a.device)

    def eq(key, id_, exact):
        return equation(h, m, trial.draw(key), a, a.seed * 1000 + id_, exact)[0]

    train = eq("basis", 0, a.exact)
    ls = eq("coeff", 1, a.exact)
    outer = trial.draw("outer")
    held = [eq("audit", 2, True), eq("repeat", 3, True)]
    weight = outer.normalized_weights().sqrt()
    ox = outer.configurations
    x = m.amplitude(ox) * weight[:, None]
    raw = b.center_design(m, ox, weight)
    prefix = dict(
        job=os.environ["SLURM_JOB_ID"],
        source=w.param_sha(m),
        geometry=[geometry(m, s) for s in held],
        operator_counts=[s.counts() for s in [train, ls, *held]],
        setup=clock(a.device) - start,
    )
    exact_d = None
    if not a.full:
        full = h.space.index.unrank(torch.arange(h.space.index.dimension, device=a.device))
        op = OneHop.build(h, full, torch.ones(len(full), device=a.device))
        dense = op.apply(
            torch.eye(len(full), device=a.device)[h.space.index.rank(op.states)], a.center
        )[1]
        source = m.amplitude(full)
        phi = a.width_eh * torch.linalg.solve(
            dense + 1j * a.width_eh * torch.eye(len(full), device=a.device),
            source.to(torch.complex128),
        )
        goal = b.window_action(x, phi[h.space.index.rank(ox)] * weight[:, None])
        exact_d = b.physical(x, goal, raw, 0.1)[0]
    path = root / ("exact.jsonl" if a.exact else "sampled.jsonl")
    with path.open("x") as log:

        def write(row):
            log.write(json.dumps(r.plain(row), allow_nan=False) + "\n")
            log.flush()

        write(prefix)
        target = None

        def report(mode, budget, resp, info):
            nonlocal target
            start = clock(a.device)
            kx = b.window_action(x, resp.response(ox) * weight[:, None])
            d, g, status = b.physical(x, kx, raw, 0.1)
            if target is None:
                target = d
            t = clock(a.device)
            audit = [resp.audit(s) for s in held]
            write(
                dict(
                    mode=mode,
                    budget=budget,
                    fit=resp.info,
                    stats=info,
                    outer=status,
                    support_cos=d @ target / (d.norm() * target.norm()),
                    oracle_cos=None
                    if exact_d is None
                    else d @ exact_d / (d.norm() * exact_d.norm()),
                    audit=audit,
                    outer_s=t - start,
                    audit_s=clock(a.device) - t,
                )
            )

        for j in (8, 4, 2):
            t = clock(a.device)
            resp = b.fit(m, train, ls, j)
            report("short", j, resp, dict(time=clock(a.device) - t, real_actions=2 * j - 1))
        for mode in ("projected", "diagonal", "extragradient", "damped", "anderson"):
            nets = [
                w.family(
                    h,
                    16 * a.seed + k,
                    a.width,
                    a.heads,
                    sets=a.sets,
                    device=a.device,
                    execution="auto",
                )
                for k in (4, 8)
            ]
            for n, resp, info in projected(train, m, nets, mode, 0.12):
                report(mode, n, resp, info)
        print(path, clock(a.device) - start, flush=True)


if __name__ == "__main__":
    study(options())
