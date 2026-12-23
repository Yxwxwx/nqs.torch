"""Held one-phonon calibration only. No targets consumed by transport."""

import json
import sys
from pathlib import Path
from typing import Any

import torch

from nqs_torch.models._vibronic_response import OrbitalResponse
from tools.validation.ipi_phase6.linked import fields
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.trial import clock


@torch.no_grad()
def main(case):
    start = clock()
    op, m, p, meta, indices = restore(case, 0)
    m.theta.zero_()
    n = op.n
    b = m.profiles.new.feats.frame.bank.bank.bonds
    y = torch.eye(n, device=m.theta.device, dtype=torch.long)
    oracle = OrbitalResponse(op.omega, op.t)
    chart = m.chart()
    v = chart.right(y)
    force = fields(op, b.optical)[0]
    tau = 0.001

    def batch(seed):
        law = p.electronic
        d = law.draw(2048, torch.Generator(device=y.device).manual_seed(seed))
        w = (-law.log_prob(d) / 2).exp()[:, None]
        q, t = b(d)
        mean = q[:, None] * force
        response = (sum(oracle(d, b).chunk(2, 1)) - mean) * (-op.t * op.g / 2) / op.omega
        src = (torch.nn.functional.pad(t, (1, 0)) - torch.nn.functional.pad(t, (0, 1)) + mean) * (
            op.t * op.g / 2
        )
        energy = -op.t * ((q * w[:, 0] ** 2) @ t.sum(1)) / (q @ (q * w[:, 0] ** 2))
        u = chart.left(d)

        def el(x):
            return torch.cat(
                (
                    chart.left(x),
                    (sum(oracle(x, b).chunk(2, 1)) - b(x)[0][:, None] * force)
                    * (-op.t * op.g / 2)
                    / op.omega,
                ),
                1,
            )

        def vib(x):
            return torch.cat((chart.right(x), x.double()), 1)

        *_, (_, a, _), _ = op.factor_actions(d, y, el(d), vib(y), el, vib, 0.0)
        he, hr = a.split((u.shape[1], n), 1)
        err = float((((hr + (op.omega - energy) * response - src) * w).norm()) / ((src * w).norm()))
        assert err < 1e-8

        def slab(z):
            for sl in range(0, n, 3):
                rng = slice(sl, sl + 3)
                x = (z[:, None, :] * v[None, rng, :]) @ chart.mix[:, 1:]
                yield x

        def pair():
            for j, (x, h) in enumerate(zip(slab(u), slab(he), strict=True)):
                sl = slice(3 * j, 3 * j + 3)
                h = h + x * (op.omega[sl] - energy)[None, :, None]
                yield x * w[:, :, None], h * w[:, :, None], response[:, sl] * w, src[:, sl] * w

        g = m.theta.new_zeros(len(m.theta) + 1, len(m.theta) + 1)
        gh = torch.zeros_like(g)
        for x, h, r, s in pair():
            for X, z, G in [(x, r, g), (h, s, gh)]:
                f = torch.cat((X, z[:, :, None]), 2).flatten(0, 1)
                G.addmm_(f.T, f)
        return g, gh, err, (d, w, response, q)

    g, _, err, _ = batch(747100000)
    test, ht, err2, (d, w, r, q) = batch(747200000)
    data: dict[str, Any] = dict(meta=meta, action_error=[err, err2])
    for name, ids in [("old96", indices), ("readout", torch.arange(len(m.theta), device=y.device))]:
        a = g[ids, :][:, ids]
        ev, z = torch.linalg.eigh(a)
        keep = ev > ev[-1] * 1e-10
        z = z[:, keep]
        c = z @ ((z.T @ g[ids, -1]) / ev[keep])
        delta = torch.zeros_like(m.theta)
        delta[ids] = c

        def defect(G):
            e = torch.cat((delta, delta.new_tensor([-1.0])))
            return float(((e @ G @ e / G[-1, -1]).clamp_min(0)).sqrt())

        m.theta.copy_(delta * tau)
        u, vv, *_ = m.factor_values(d, y)
        realized = (u @ vv.T) / tau
        data[name] = dict(
            rank=int(keep.sum()),
            train=defect(g),
            test=defect(test),
            equation=defect(ht),
            finite=float(((realized - r) * w).norm() / (r * w).norm()),
        )
        m.theta.zero_()
    data.update(seconds=clock() - start, peak=torch.cuda.max_memory_allocated())
    print(data, flush=True)
    Path("out/log.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main(*sys.argv[1:])
