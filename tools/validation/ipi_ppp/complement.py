"""Screen against the entire old action, then compare real fits with paired physical rows."""

from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import torch

from nqs_torch.estimator._product_guard import observe
from nqs_torch.gradient._product_fit import retract
from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.optimizer._residual_selection import residual_order
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_ppp.directions import Bank
from tools.validation.ipi_ppp.lift import WithHeads
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.trial import clock


def paired(op, p, model, bank, indices, seed, tau):
    ch = model.chart(indices)
    p0 = ProductPanels(p.electronic, p.vibration, 8192, seed)
    (d, ld), (y, ly) = p0.pools()
    k = ch.mix.shape[0]

    def el(x):
        a = model._columns(x, True, model.theta)
        return torch.cat((ch.left(x), bank.left(x, a)), 1)

    def vib(x):
        a = model._columns(x, False, model.theta)
        return torch.cat((ch.right(x), bank.right(x, a)), 1)

    parts = []
    for dx, yx in zip(d.split(1024), y.split(1024), strict=True):
        # Coalesce only the evaluation of duplicate oscillator words.
        yy, ix = torch.unique(yx, dim=0, return_inverse=True)
        u, v = el(dx), vib(yy)
        q = u * v[ix]
        h = torch.zeros_like(q)
        for coeff, a, b in op.factor_actions(dx, yy, u, v, el, vib, tau):
            h.addcmul_(a, b[ix], value=coeff)
        parts.append(torch.cat([torch.cat((z[:, :k] @ ch.mix, z[:, k:]), 1) for z in (q, h)], 1))
    rows = torch.cat(parts, 0)
    return (rows * (-0.5 * (ld + ly)).exp()[:, None]).chunk(2, 1)


@torch.no_grad()
def main(case, job):
    t = clock()
    op, m, p, meta, indices = restore(case, 2)
    Panel = import_module("ppp_trust").Panel
    bank = Bank(m, op)
    path = Path("logs/ipi_ppp_repair/sai") / job / "out"
    assert json.loads((path / "pilot.json").read_bytes())["src"] == meta["src"]
    for name, value in torch.load(path / "bank.pt", weights_only=True, map_location="cuda").items():
        setattr(bank, name, value)
    tau = meta["tau"]
    key = 758300000 + 10000 * int(case == "opt")
    q, h = paired(op, p, m, bank, indices, key, tau)
    n = len(indices)
    chosen, gains = residual_order(q[:, 0], h[:, 0], q[:, 1:], h[:, 1:], 4, existing=n)
    data: dict[str, Any] = dict(
        job=os.environ["SLURM_JOB_ID"],
        meta=meta,
        seed=key,
        pilot=[i - n for i in chosen],
        gains=gains,
        arms={},
    )
    print("outside", data["pilot"], gains, flush=True)
    q, h = paired(op, p, m, bank, indices, key + 100, tau)
    ids = bank.arms["inside"]
    model = WithHeads(m, bank.mix_e[:, ids], bank.mix_v[:, ids])
    start = model.theta.clone()

    def stream(offset, count=8192):
        return ProductPanels(p.electronic, p.vibration, count, key + offset)

    core = m.profiles.new.y
    arms = {"zero": start}
    for label, extra in [("old", []), ("both", ids)]:
        cols = list(range(n + 1)) + [n + 1 + i for i in extra]
        x, y = q[:, cols], h[:, cols]
        ipi = signed_step(x.T @ x, x.T @ y, rtol=meta["rtol"])

        def arr(z):
            return z.cpu().numpy()

        panel = Panel(
            arr(x[:, 0]), arr(y[:, 0]), arr(x[:, 1:]), arr(y[:, 1:]), arr(torch.ones_like(x[:, 0]))
        )
        ls = panel.fit(0.15, meta["rtol"] ** 0.5)
        targets = {
            "signed": ipi.target() / ipi.base[0],
            "least": q.new_tensor([1 - float((ls.gauge @ ls.coeff).real), *ls.coeff]),
        }
        which = torch.cat([indices, torch.arange(len(extra), device=q.device) + model.size])
        for method, target in targets.items():
            tag = f"{label}_{method}"
            model.theta.copy_(start)
            chart = model.chart(which)
            err, size = retract(model, chart, target, stream(200).joint(), stream(300).joint())
            arms[tag] = model.theta.clone()
            pred = panel.score(ls, arr(target[1:]))
            data["arms"][tag] = dict(
                rank=ls.rank, fit=err, size=size, pred=float(pred["linear"]), valid=err <= 0.1
            )
    torch.save(arms, "out/arms.pt")
    data["measure"] = {}
    for name, theta in arms.items():
        model.theta.copy_(theta)
        data["measure"][name] = [
            observe(op, model, tau, stream(500 + 10 * i, 2048), core=core) for i in range(6)
        ]
        data.update(seconds=clock() - t, peak=torch.cuda.max_memory_allocated())
        Path("out/log.json").write_text(json.dumps(data, allow_nan=False))
        print(name, data["seconds"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
