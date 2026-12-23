"""A paired single-state test. No conditional wavefunction table or second-hop action."""

import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

import torch

from nqs_torch.optimizer._projected_correction import signed_step
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.directions import Bank
from tools.validation.ipi_ppp.recover import factors, restore


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def moment(op, m, b, panels, n, seed, tau, shift, save=False, *, joint=False):
    # Current state, all new channels and their nonlinear readout products.
    d, y, we, wv = factors(m, panels, n, seed)

    def left(x):
        u = m._columns(x, True, m.theta)
        f = b.left(x, u)
        hidden = (x.unflatten(1, (2, -1)).sum(1) - 1).double().square().mean(1, keepdim=True)
        return torch.cat([u, f, f * hidden], 1)

    def right(x):
        v = m._columns(x, False, m.theta)
        f = b.right(x, v)
        return torch.cat([v, f, f], 1)

    u, v = left(d), right(y)
    k = u.shape[1] - 2 * b.coef.shape[1]

    def combine(a, c):
        return torch.cat([(a[:, :k] @ c[:, :k].T)[:, :, None], a[:, None, k:] * c[None, :, k:]], 2)

    q = combine(u, v)
    h = torch.zeros_like(q)
    for w, a, c in op.factor_actions(d, y, u, v, left, right, tau):
        h.add_(combine(a, c), alpha=w)
    h -= shift * q
    wt = we.sqrt()[:, None, None] * wv.sqrt()[None, :, None]
    if joint:
        # Redraw the very same IID pool, with the original (pre-unique) row map.
        vrows = panels.vibration.draw(n, torch.Generator(device=y.device).manual_seed(seed + 1))
        keep = vrows.sum(1) > 2
        tail, inv = torch.unique(vrows[keep], dim=0, return_inverse=True)
        k0 = len(m.profiles.new.y)
        assert torch.equal(tail, y[k0:])
        pair = we.new_zeros((n, len(y)))
        pair[:, :k0] = 1
        pair[keep, k0 + inv] = (-panels.vibration.log_prob(vrows[keep])).exp()
        wt = (we[:, None] * pair).sqrt()[:, :, None]
    z = torch.cat((q * wt, h * wt), 2).flatten(0, 1)
    if save:
        rows = torch.cat((d[:128], y[:128]), 1)
        torch.testing.assert_close(
            m.amplitude(rows), q[torch.arange(128), torch.arange(128), 0], rtol=1e-10, atol=1e-14
        )
    return z.T @ z, dict(seed=seed, d=len(d), y=len(y), active_k=k, calls=op.n + 1)


def compressed(g):
    # A square root of the small Gram is an isometry of all measured columns.
    a, z = torch.linalg.eigh((g + g.T) * 0.5)
    assert a.min() > -1e-11 * a.max()
    return (z * a.clamp_min(0).sqrt()).T.chunk(2, 1)


def encode(theta):
    return torch.cat([theta, 0.1 * theta * torch.tanh(theta)])


def realize(x, y, target):
    # Fit normalized wavefunction with a two-coordinate residual neural head.
    def unit(v):
        return v / v.norm()

    def fit_err(M):
        actual = M[:, 0] + M[:, 1:] @ encode(theta)
        want = unit(M @ target)
        return (unit(actual) - want).norm() / (unit(M[:, 0]) - want).norm().clamp_min(1e-15)

    theta = target[1 : 1 + (x.shape[1] - 1) // 2] / target[0]
    want = unit(x @ target)
    for _ in range(4):
        amp = x[:, 0] + x[:, 1:] @ encode(theta)
        z = unit(amp)
        zeta = theta.tanh()
        slope = 0.1 * (zeta + theta * (1 - zeta.square()))
        linear, nonlinear = x[:, 1:].chunk(2, 1)
        j = (linear + nonlinear * slope) / amp.norm()
        j -= z[:, None] * (z @ j)
        theta = theta + torch.linalg.lstsq(j, (want - z)).solution
    return theta, float(fit_err(x)), float(fit_err(y))


def score(g, cols, target, theta):
    q, h = compressed(g)
    q, h = q[:, cols], h[:, cols]

    def rho(c):
        a, t = q @ c, h @ c
        E = (a @ t) / (a @ a)
        return ((t - E * a).norm() / a.norm()) ** 2

    c = torch.zeros_like(target)
    c[0] = 1
    finite = rho(target)
    real = rho(torch.cat([c[:1], encode(theta)]))
    base = rho(c)
    return [float(x * 1e6) for x in (base, finite, real)]


@torch.no_grad()
def run(case, job):
    t = clock()
    op, m, p, meta, idx = restore(case, 2)
    Panel = import_module("ppp_trust").Panel

    b = Bank(m, op)
    root = Path("logs/ipi_ppp_repair/sai") / job / "out"
    pilot = json.loads((root / "pilot.json").read_bytes())
    assert pilot["src"] == meta["src"] and pilot["source_job"] == job
    for key, value in torch.load(root / "bank.pt", weights_only=True, map_location="cuda").items():
        setattr(b, key, value)
    anchor = pilot["bank"]["energy"]
    offset = 10000 * int(case == "opt")
    stages = []

    def panel(seed, save=False):
        start = clock()
        g, info = moment(op, m, b, p, 2048, seed + offset, meta["tau"], anchor, save)
        stages.append(dict(**info, seconds=clock() - start))
        print(seed, stages[-1], flush=True)
        return g

    solve = panel(735100000, True)
    fit = panel(736100000)
    test = panel(736100002)
    iq, ih = compressed(solve)
    x = compressed(fit)[0]
    y = compressed(test)[0]
    arms = {}
    states = {}
    for key, ids in b.arms.items():
        linear = [0, *[i + 1 for i in ids]]
        cols = [*linear, *[i + 1 + b.coef.shape[1] for i in ids]]
        q, h = iq[:, linear], ih[:, linear]
        step = signed_step(q.T @ q, q.T @ h, rtol=meta["rtol"])
        bases = [f"{key}_{style}" for style in ("signed", "least")]

        def array(x):
            return x.cpu().numpy()

        tr = Panel(
            array(q[:, 0]),
            array(h[:, 0]),
            array(q[:, 1:]),
            array(h[:, 1:]),
            array(torch.ones_like(q[:, 0])),
        )
        ls = tr.fit(0.15, meta["rtol"] ** 0.5)
        assert len(step.spectrum) == ls.rank
        st = step.target() / step.base[0]
        ref = q.new_tensor([1 - float((ls.gauge @ ls.coeff).real), *ls.coeff])
        for name, raw in zip(bases, (st, ref), strict=True):
            target = torch.nn.functional.pad(raw, (0, len(ids)))
            theta, loss, err = realize(x[:, cols], y[:, cols], target)
            diagnostics = tr.score(ls, array(raw[1:]))
            states[name] = (cols, target, theta)
            arms[name] = dict(
                rank=ls.rank,
                fit=loss,
                test=err,
                finite_train=score(solve, cols, target, theta),
                linear=float(diagnostics["linear"] ** 2 * 1e6),
                size=float(diagnostics["step"]),
                held=[],
            )
    torch.save(dict(states=states, source=digest(root / "bank.pt")), "out/states.pt")
    print("trained", clock() - t, flush=True)
    for j in range(6):
        g = panel(738100000 + 2 * j)
        for key, z in states.items():
            arms[key]["held"].append(score(g, *z))
        data: dict[str, Any] = dict(
            **meta,
            job_id=os.environ["SLURM_JOB_ID"],
            pilot=job,
            pilot_seconds=pilot["elapsed"],
            stages=stages,
            arms=arms,
            peak=torch.cuda.max_memory_allocated(),
            elapsed=clock() - t,
        )
        Path("out/data.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    run(*sys.argv[1:])
