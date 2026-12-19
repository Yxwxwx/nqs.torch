"""Nested edge/center controls on frozen, label-free development networks."""

from dataclasses import replace
from typing import Any
from unittest.mock import patch

import torch
from _st11_sampled import _SampledRows
from _st_pool import measure_block_values
from shifted_panel import append, clock, family, label, setup, w


def grid(args):
    yield setup(args, "exact_st")
    for cutoff in (0.001, 0.003):
        for k in (64, 256, 1024):
            yield setup(args, "a1", draws=k, threshold=cutoff)
        for f, k in ((128, 64), (512, 256), (1024, 256)):
            yield setup(args, "a2", pilot=f, draws=k, threshold=cutoff)
    for measure in ("pool", "guided"):
        for n in (36, 72, 144, 288):
            if n == 36 and measure == "pool":
                continue
            yield setup(args, "a2", measure=measure, rows=n)


def draw(engine, seed):
    s = engine.state
    s.sampler_state = None
    s.sampler_rng.manual_seed(seed)
    views = [s.model.state_view(i) for i in range(s.n_states)]
    batch, _ = s.draw_physical_batch(views)
    return replace(batch, model_revision=None)


def solve(h, engine, batch, pilot, derivative):
    s, obj = engine.state, engine.objective
    s.set_fixed_batch(batch)
    s.plan_memory(
        h, preconditioner=engine.preconditioner, objective=obj, need_tangent=True, atomic_step=False
    )
    with patch.object(_SampledRows, "_seeds", staticmethod(lambda _: (pilot, derivative))):
        e = obj.evaluate(h, s, need_tangent=True)
    t = e.tangent.design_matrix()
    k = t @ t.T
    k.diagonal().add_(0.1)
    d = t.T @ torch.linalg.solve(k, e.target)
    rel = float((t.T @ (t @ d) + 0.1 * d - e.force).norm() / e.force.norm())
    if not rel <= 1e-8:
        raise ArithmeticError(f"unresolved primal defect {rel}")
    meta = e.diagnostics
    work = meta["work"]
    if "derivative_kets" in work and work.get("factor_rows") != work["derivative_kets"]:
        raise ArithmeticError(f"derivative work mismatch {work}")
    raw = batch.configurations
    stats: dict[str, Any] = dict(
        loss=float(e.loss),
        support=len(raw.unique(dim=0)),
        work=work,
        primal=rel,
        rank=int((meta["physical_singular"] > 1e-10 * meta["physical_singular"][0]).sum()),
        column_ess=meta["column_ess"].tolist(),
        largest=meta["max_leverage"].tolist(),
        log_measure_range=[float(batch.log_measure.min()), float(batch.log_measure.max())],
    )
    return e.force.clone(), d, min(obj.rate, 0.12 / float(d.norm())), stats


def cosine(x, y):
    return float(x @ y / (x.norm() * y.norm()))


def measure_gain(model, state, h, batch, a, d, rate, loss):
    params = list(model.parameters())
    saved = [p.detach().clone() for p in params]
    flat = d.split([p.numel() for p in params])
    result = []
    try:
        for frac in (1.0, 0.5, 0.25):
            for p, x, g in zip(params, saved, flat, strict=True):
                p.copy_(x - frac * rate * g.view_as(x))
            trial, _, _ = measure_block_values(h, state, batch, a.omega)
            result.append(loss - float(trial))
    finally:
        for p, x in zip(params, saved, strict=True):
            p.copy_(x)
    return result


def frozen(args, step):
    a = setup(args, "exact_st")
    h, _, _ = w.inputs(a)
    model = family(h, a)
    if step:
        model.load_state_dict(
            torch.load(args.root / f"dev-{step}.pt", map_location="cpu", weights_only=True)
        )
    return h, a, model


@torch.no_grad()
def compare(args):
    for step in args.points:
        h, base, model = frozen(args, step)
        audit = w.make_engine(h, model, base)
        held = draw(audit, 70000000 + args.seed + step)
        start = clock()
        g, _, _, info = solve(h, audit, held, 190, 191)
        overhead = clock() - start
        ref = None
        file = args.root / f"screen-{step}.jsonl"
        for a in grid(args):
            w.inputs(a)
            torch.cuda.reset_peak_memory_stats()
            engine = w.make_engine(h, model, a)
            start = clock()
            batch = draw(engine, 40000000 + args.seed + step)
            f, d, rate, entry = solve(h, engine, batch, 111000 + args.seed, 222000 + args.seed)
            elapsed = clock() - start
            if ref is None:
                ref = (f, d)
            start = clock()
            improvement = measure_gain(model, audit.state, h, held, a, d, rate, info["loss"])
            entry.update(
                name=label(a),
                time=elapsed,
                parameter_sha=w.param_sha(model),
                force_cosine=cosine(f, ref[0]),
                direction_cosine=cosine(d, ref[1]),
                rate=rate,
                first_order=float(g @ d),
                held_gain=improvement,
                audit_time=clock() - start,
                held_loss=info["loss"],
                held_setup=overhead,
                peak=torch.cuda.max_memory_allocated(),
                step=step,
            )
            append(file, entry)
            del engine


def trials(i, seed):
    # Three independent draws, plus two crossed repeats of each component.
    b = seed * 10000 + i * 100
    for j in range(3):
        yield "both", j, b + j, b + 10 + j
    for j in (1, 2):
        yield "pilot", j, b + j, b + 10
        yield "derivative", j, b, b + 10 + j


@torch.no_grad()
def noise(args):
    h, a, model = frozen(args, 0)
    audit = w.make_engine(h, model, a)
    held = draw(audit, 71000000 + args.seed)
    g, _, _, info = solve(h, audit, held, 90, 91)
    for measure in ("pool", "guided"):
        a = setup(args, "a2", measure=measure)
        w.inputs(a)
        for i in range(12):
            file = args.root / f"cross-{measure}-{i}.pt"
            if file.exists():
                continue
            engine = w.make_engine(h, model, a)
            batch = draw(engine, 50000000 + 13 * args.seed + i)
            data = []
            for mode, j, pilot, deriv in trials(i, args.seed):
                start = clock()
                force, d, rate, entry = solve(h, engine, batch, pilot, deriv)
                elapsed = clock() - start
                start = clock()
                gain = (
                    measure_gain(model, audit.state, h, held, a, d, rate, info["loss"])
                    if mode == "both"
                    else None
                )
                entry.update(
                    mode=mode,
                    rep=j,
                    center=i,
                    rate=rate,
                    time=elapsed,
                    score_time=clock() - start,
                    gain=gain,
                    first_order=float(g @ d),
                    force=force.cpu(),
                    direction=d.cpu(),
                )
                data.append(entry)
            tmp = file.with_suffix(".part")
            torch.save(data, tmp)
            tmp.replace(file)
            print(file, flush=True)
