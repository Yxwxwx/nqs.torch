"""Paired, label-free exact/sampled forward and derivative experiments."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import _st11_recovery as r
import shifted_campaign as w
import torch

from nqs_torch.gradient._grassmann import whiten
from nqs_torch.objective._block_shifted import _trace
from nqs_torch.sampler import MeasureBatch


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def cosine(x, y):
    return x.dot(y) / (x.norm() * y.norm())


class Proxy:
    """One held quadrature. Keep sparse rows but release the dense Jacobian."""

    def __init__(self, h, m, a, seed, rows):
        start = clock()
        if not a.full:
            x = h.space.index.unrank(torch.arange(h.space.index.dimension, device=a.device))
            batch = MeasureBatch(x, torch.zeros(len(x), device=x.device))
            stats = {"exact_sum": True}
        else:
            batch, stats = r.Centers(h, m, "long", rows, seed).draw(0)
        j = r.Panel(h, m, batch, a.omega, threshold=a.threshold)
        self.ops = j.draw(0, seed, "reference")
        x, y = j.values(self.ops)
        self.diag = j.diagnostics(x, y)
        raw = j.jacobian(self.ops)
        self.g, self.d, info = r.direct(x, y, raw)
        _, pair, *_ = _trace(x, y, None, horizontal=False)
        self.true_grad = raw.flatten(0, 1).T @ pair[1].flatten()
        del raw
        self.true_grad += j.jacobian().flatten(0, 1).T @ pair[0].flatten()
        self.j, self.x, self.y = j, x, y
        self.meta = dict(
            time=clock() - start, measure=stats, fit=info, work=j.stats, diagnostics=self.diag
        )
        self.base = [p.clone() for p in j.layout.parameters]

    def evaluate(self, d, rate, train_time):
        j = self.j
        rows = []
        begin = clock()
        try:
            for fraction in (1.0, 0.5, 0.25):
                r.change(j.layout, self.base, -fraction * rate * d)
                x, y = j.values(self.ops)
                after = j.diagnostics(x, y)
                gain = self.diag["ritz"] - after["ritz"]
                rows.append(
                    dict(
                        fraction=fraction,
                        loss_gain=self.diag["loss"] - after["loss"],
                        energy_gain=gain,
                        per_second=gain / train_time,
                        variance=after["variance"],
                        physical_motion=r.subspace(self.x, x),
                        transformed_motion=r.subspace(self.y, y),
                    )
                )
        finally:
            for p, x in zip(j.layout.parameters, self.base, strict=True):
                p.copy_(x)
        return dict(held_seconds=clock() - begin, finite=rows)


def noise(y, z, t):
    white = whiten(y)[0]
    diff = (z - t) @ white
    q = y @ white
    u = z @ whiten(z)[0]
    _, s, vh = torch.linalg.svd(y, full_matrices=False)
    sv = ((z - t) @ vh.T / s).square().sum(0) * 0.5
    return dict(
        generalized=torch.linalg.eigvalsh(diff.T @ diff / 2),
        ordered=sv,
        principal_cos=torch.linalg.svdvals(q.T @ u),
        inflation=torch.linalg.svdvals(z @ white).square(),
    )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("seed", type=int)
    p.add_argument("inputs", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--scheme", choices=["original", "fixed", "long", "pool"], default="original")
    p.add_argument("--centers", type=int, default=4)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--hold", type=int, default=144)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


@torch.no_grad()
def experiment(o):
    torch.set_default_dtype(torch.float64)
    a = w.options(
        [
            "--case",
            o.case,
            "--seed",
            str(o.seed),
            "--root",
            str(o.root),
            "--arm",
            "a2",
            "--inputs",
            str(o.inputs),
            "--device",
            "cpu" if o.cpu else "cuda",
            "--rows",
            "36",
        ]
    )
    h, _, _ = w.inputs(a)
    src = (
        o.root / "original" / a.case / "a2" / str(a.seed) / f"state-{o.step}.chk"
        if o.step
        else None
    )
    m = r.matched(h, a, src)
    directory = o.root / "direction" / a.case / str(a.seed) / str(o.step)
    directory.mkdir(exist_ok=True, parents=True)
    seed = a.seed * 10000 + o.step * 10
    proxies = [Proxy(h, m, a, seed - 500 - i, o.hold) for i in range(2 if a.full else 1)]
    base = proxies[0]
    comp = dict(
        direction_cos=cosine(base.d, proxies[-1].d), force_cos=cosine(base.g, proxies[-1].g)
    )
    details = dict(
        job=os.environ["SLURM_JOB_ID"],
        model=w.param_sha(m),
        compare=comp,
        proxy=[p.meta for p in proxies],
    )
    path = directory / f"{o.scheme}-{o.first}.jsonl"
    with path.open("x") as stream:
        stream.write(json.dumps(r.plain(details), allow_nan=False) + "\n")
        for i in range(o.first, o.centers):
            offset = seed + 100 * i
            tic = clock()
            batch, meta = r.Centers(h, m, o.scheme, a.rows, offset).draw(0)
            j = r.Panel(h, m, batch, a.omega, threshold=a.threshold)
            shared = clock() - tic
            tic = clock()
            op = j.draw(0, offset, "exact")
            x, y = j.values(op)
            ef = clock() - tic
            tic = clock()
            deriv = j.jacobian(op)
            ed = clock() - tic
            gg, dd, _ = r.direct(x, y, deriv)

            def record(k, name, z, raw, cost, nstats):
                tic = clock()
                g, d, info = r.direct(x, z, raw)
                rate, caps = r.limited(d, a.rate, a.cap, info["poles"])
                elapsed = cost + shared + clock() - tic
                held = [
                    dict(
                        force_cos=cosine(g, p.g),
                        direction_cos=cosine(d, p.d),
                        horizontal=p.g.dot(d),
                        frozen_derivative=p.true_grad.dot(d),
                    )
                    for p in proxies
                ]
                row: dict[str, Any] = dict(
                    name=name,
                    group=i,
                    repeat=k,
                    seed=offset,
                    seconds=elapsed,
                    scheme=o.scheme,
                    centers=meta,
                    work=dict(j.stats),
                    same_force=cosine(gg, g),
                    same_direction=cosine(dd, d),
                    noise=nstats,
                    solver=info,
                    caps=caps,
                    held=held,
                    diag=j.diagnostics(x, z),
                    layer_norms=[v.norm() for v in j.layout.unflatten(d)],
                )
                row.update(base.evaluate(d, rate, elapsed))
                stream.write(json.dumps(r.plain(row), allow_nan=False) + "\n")
                stream.flush()

            record(-1, "EE", y, deriv, ef + ed, {})
            series = []
            for k in range(3):
                tic = clock()
                xx, z = j.values(j.draw(a.pilot, offset + 2 * k + 1, "forward"))
                torch.testing.assert_close(x, xx)
                series.append((z, clock() - tic))
            for k, (z, sf) in enumerate(series):
                tic = clock()
                sd = j.jacobian(j.draw(a.draws, (1 << 31) + offset + 2 * k + 2, "derivative"))
                st = clock() - tic
                noiseinfo = noise(y, z, series[(k + 1) % 3][0])
                record(k, "ES", y, sd, ef + st, {})
                record(k, "SE", z, deriv, sf + ed, noiseinfo)
                record(k, "SS", z, sd, sf + st, noiseinfo)
                del sd
                if o.quick:
                    break
            del deriv
            print(path, i, r.plain(comp), flush=True)
    assert w.param_sha(m) == details["model"]


if __name__ == "__main__":
    experiment(options())
