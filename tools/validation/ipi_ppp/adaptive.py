"""Paired, independently screened directions at an accepted synchronous parent."""

import json
import os
import sys
from pathlib import Path

import torch

from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.optimizer._residual_selection import residual_order
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.continuation import latest
from tools.validation.ipi_ppp.directions import Bank
from tools.validation.ipi_ppp.recover import factors
from tools.validation.ipi_ppp.trial import clock, compressed, moment, realize, score


def verify(m, p, b, seed, states):
    d, y, we, wv = factors(m, p, 2048, seed)
    u, v, *_ = m.factor_values(d, y)
    x, z = b.left(d, u), b.right(y, v)
    h = (d.unflatten(1, (2, -1)).sum(1) - 1).double().square().mean(1, keepdim=True)
    q = u @ v.T
    wt = we.sqrt()[:, None] * wv.sqrt()

    def ranks(w):
        s = torch.linalg.svdvals((w * wt).cpu())
        return [int((s > r * s[0]).sum()) for r in (1e-6, 1e-9, 1e-12)]

    result = {"before": ranks(q)}
    for name, (ids, theta) in states.items():
        a = x[:, ids] * theta * (1 + 0.1 * h * theta.tanh())
        after = q + a @ z[:, ids].T
        if not b.rbf[:, ids].any() and not set(b.arms["phonon"]).intersection(ids):
            compact = (u + a @ b.mix_v[:, ids].T) @ v.T
            torch.testing.assert_close(compact, after, rtol=1e-9, atol=1e-13)
        result[name] = ranks(after)
    return result


@torch.no_grad()
def main(case):
    t = clock()
    cfg, op, m, _, p, _, origin = latest(case)
    seed = 756300000 + 10000 * int(case == "opt")
    tau = origin["tau"]
    b = Bank(m, op)
    stats = b.train(op, m, p, tau, seed, orthogonalize=True)
    print("generated", stats, flush=True)

    def draw(i, joint=False):
        return moment(op, m, b, p, 2048, seed + 10 * i, tau, stats["energy"], joint=joint)[0]

    k = b.coef.shape[1]
    q, h = compressed(draw(1))
    idx, gains = residual_order(q[:, 0], h[:, 0], q[:, 1 : k + 1], h[:, 1 : k + 1], 4)
    arms = {**b.arms, "choose2": idx[:2], "choose4": idx}
    q, h = compressed(draw(2))
    x, y = [compressed(draw(i))[0] for i in [3, 4]]
    results = {}
    models = {}
    table = {}
    for name, ids in arms.items():
        cols = [0, *[j + 1 for j in ids]]
        u = q[:, cols]
        step = signed_step(u.T @ u, u.T @ h[:, cols], rtol=cfg["gram_rtol"])
        cols.extend(1 + k + j for j in ids)
        target = torch.nn.functional.pad(step.target(), (0, len(ids)))
        theta, err, held = realize(x[:, cols], y[:, cols], target)
        models[name] = (ids, theta)
        results[name] = dict(ids=ids, rank=len(step.spectrum), fit=err, test=held, panels=[])
        table[name] = (cols, target, theta)
    path = Path("out/before_compaction.pt")
    torch.save(
        dict(
            models=models,
            bank={k: getattr(b, k) for k in ["coef", "mix_e", "mix_v", "rows", "rbf", "arms"]},
        ),
        path,
    )
    log = dict(
        job=os.environ["SLURM_JOB_ID"],
        origin=origin,
        pilot=stats,
        arms=results,
        gains=gains,
        seed=seed,
        source=digest(path),
        time_fit=clock() - t,
    )
    for i in range(6):
        g = draw(5 + i, True)
        for name, state in table.items():
            results[name]["panels"].append(score(g, *state))
    log.update(time_hold=clock() - t)
    log["ranks"] = verify(m, p, b, seed + 500, models)
    log.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated())
    Path("out/log.json").write_text(json.dumps(log, allow_nan=False))
    print(log["ranks"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
