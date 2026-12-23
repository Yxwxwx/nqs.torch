"""Train charge and pair factors, then compare the exact one-hop actions on paired rows."""

import json
import os
import sys
from pathlib import Path

import torch

from nqs_torch.models._vibronic_layers import MirrorCharge, PairCreation
from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.optimizer._residual_selection import residual_order
from tools.validation.ipi_phase6.linked import fields
from tools.validation.ipi_ppp.recover import factors, restore
from tools.validation.ipi_ppp.trial import clock, compressed, realize, score


def vacuum_fit(op, m, p, tau, seed):
    """Project the vacuum residual in the mirror-tied charge chart. No H squared."""
    d, y, we, _ = factors(m, p, 16384, seed)
    n = op.n
    layer = MirrorCharge(n, device=d.device)
    y = y[:1]
    assert y.sum() == 0

    def vib(x):
        return m._columns(x, False, m.theta)

    v = vib(y)

    def el(x):
        u = m._columns(x, True, m.theta)
        return torch.cat((u, (u @ v.T) * layer.features(x)), 1)

    z = []
    w = v.shape[1]
    for x in d.split(256):
        u = el(x)
        q = u[:, :w] @ v.T
        h = torch.zeros_like(q)
        b = None
        for coeff, a, c in op.factor_actions(x, y, u, v, el, vib, tau):
            h.addmm_(a[:, :w], c.T, alpha=coeff)
            if c is v:
                b = a[:, w:] + 0.5 * op.omega.sum() * u[:, w:]
        assert b is not None
        z.append(torch.cat((q, h, u[:, w:], b), 1))
    z = torch.cat(z, 0) * we.sqrt()[:, None]
    psi, h = z[:, :1], z[:, 1:2]
    D, T = z[:, 2:].chunk(2, 1)
    E = (psi.T @ h) / (psi.T @ psi)
    r = h - E * psi
    A = T - E * D - r * ((psi.T @ D) / (psi.T @ psi))
    A = A - psi * ((psi.T @ A) / (psi.T @ psi))
    gram = A.T @ A
    val, vec = torch.linalg.eigh(gram)
    keep = val > val[-1] * 1e-9
    basis = vec[:, keep]
    layer.weight.copy_(-(basis @ ((basis.T @ (A.T @ r)) / val[keep, None])).flatten())
    return (
        layer,
        float(E),
        dict(
            rank=int(keep.sum()),
            norm=float(layer.weight.norm()),
            ratio=float((r + A @ layer.weight[:, None]).norm() / r.norm()),
        ),
    )


def moments(op, m, p, tau, jastrow, creation, seed, energy):
    d, y, we, wv = factors(m, p, 2048, seed)
    v0 = m._columns(y[:1], False, m.theta)
    n = v0.shape[1]

    def el(x):
        u = m._columns(x, True, m.theta)
        h = (x.unflatten(1, (2, -1)).sum(1) - 1).double().square().mean(1, keepdim=True)
        j = jastrow(x)[:, None]
        q = u @ v0.T
        cols = torch.cat((u * j, q * j, q, q), 1)
        return torch.cat((u, cols, cols * h), 1)

    def vib(x):
        v = m._columns(x, False, m.theta)
        vacuum = (x.sum(1) == 0).double()
        disp, both = creation
        f = disp(x)
        cols = torch.cat((v, torch.stack([vacuum, f - vacuum, both(x) - f], 1)), 1)
        return torch.cat((v, cols, cols), 1)

    def contract(u, v):
        def product(a, b):
            mat = a[:, :n] @ b[:, :n].T
            return torch.cat((mat[:, :, None], a[:, None, n:] * b[None, :, n:]), 2)

        a, b, c = u.split([n, n + 3, n + 3], 1)
        x, z, t = v.split([n, n + 3, n + 3], 1)
        return torch.cat(((a @ x.T)[:, :, None], product(b, z), product(c, t)), 2)

    u, v = el(d), vib(y)
    q = contract(u, v)
    h = -energy * q
    for weight, a, b in op.factor_actions(d, y, u, v, el, vib, tau):
        h.add_(contract(a, b), alpha=weight)
    z = torch.cat((q, h), 2) * we.sqrt()[:, None, None] * wv.sqrt()[None, :, None]
    return torch.stack(
        [
            z[:, group].reshape(-1, 18).T @ z[:, group].reshape(-1, 18)
            for group in (y.sum(1) == 0, y.sum(1) == 1, y.sum(1) == 2, y.sum(1) > 2)
        ]
    )


@torch.no_grad()
def main(case):
    t = clock()
    op, m, p, meta, _ = restore(case, 2)
    tau = meta["tau"]
    seed = 754100000 + 10000 * int(case == "opt")
    j, e, diag = vacuum_fit(op, m, p, tau, seed)
    _, a, b = fields(op, m.profiles.new.feats.frame.optical)
    creation = [PairCreation(tau * a, jj * tau * b, op.levels - 1) for jj in [0, 1]]

    def panel(index):
        return moments(op, m, p, tau, j, creation, seed + 10 * index, e)

    pilot = panel(1)
    q, h = compressed(pilot.sum(0))
    ids, gains = residual_order(q[:, 0], h[:, 0], q[:, 1:5], h[:, 1:5], 2)
    arms = dict(vac=[1], shared=[0], pair=[2, 3], selector=ids)
    q, h = compressed(panel(2).sum(0))
    fit, test = [compressed(panel(i).sum(0))[0] for i in (3, 4)]
    data = {}
    for name, index in arms.items():
        line = [0] + [1 + z for z in index]
        c = line + [5 + z for z in index]
        sub = q[:, line]
        step = signed_step(sub.T @ sub, sub.T @ h[:, line], rtol=meta["rtol"])
        target = torch.nn.functional.pad(step.target(), (0, len(index)))
        theta, err, held = realize(fit[:, c], test[:, c], target)
        data[name] = (c, target, theta, err, held)
    torch.save(dict(layer=j.state_dict(), arms=data), Path("out/state.pt"))
    held = [panel(i) for i in range(5, 11)]
    results = {}
    for name, (c, target, theta, err, check) in data.items():
        results[name] = dict(
            ids=c, fit=err, test=check, panels=[score(g.sum(0), c, target, theta) for g in held]
        )
    torch.save(held, "out/shell-moments.pt")
    summary = dict(
        meta=meta,
        job=os.environ["SLURM_JOB_ID"],
        seed=seed,
        gains=gains,
        pilot=diag,
        arms=results,
        seconds=clock() - t,
        peak=torch.cuda.max_memory_allocated(),
    )
    Path("out/log.json").write_text(json.dumps(summary, allow_nan=False))
    print(diag, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
