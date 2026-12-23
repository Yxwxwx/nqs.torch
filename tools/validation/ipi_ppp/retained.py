"""Frozen two-step repair with physical selection and fresh independent approval."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from nqs_torch.estimator._product_guard import observe
from nqs_torch.estimator._schmidt import SchmidtFrame, weighted_pair
from nqs_torch.models._factor_mixing import FactorMix
from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.optimizer._residual_selection import residual_order
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.directions import reflect
from tools.validation.ipi_ppp.recover import action, factors, restore
from tools.validation.ipi_ppp.trial import clock, compressed, moment, realize


class Mixed(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.base = m
        self.layers = nn.ModuleList()
        self.n_electronic = m.n_electronic

    @property
    def profiles(self):
        return self.base.profiles

    @property
    def theta(self):
        return self.base.theta

    def _columns(self, x, left, t):
        u = self.base._columns(x, left, t)
        if left:
            h = (x.unflatten(1, (2, -1)).sum(1) - 1).double().square().mean(1, keepdim=True)
            for layer in self.layers:
                u = layer(u, h)
        return u

    def factor_values(self, d, y):
        def left(x):
            return self._columns(x, True, self.theta)

        def right(x):
            return self._columns(x, False, self.theta)

        return left(d), right(y), left, right

    def amplitude(self, x):
        d, y = x.split([self.n_electronic, x.shape[1] - self.n_electronic], 1)
        u, v, _, _ = self.factor_values(d, y)
        return (u * v).sum(1)


class Retained:
    def __init__(self, a, b):
        self.coef = a
        self.vib = b

    def left(self, d, u):
        return u @ self.coef

    def right(self, y, v):
        return v @ self.vib


def generate(op, m, p, tau, seed, sign, width=12, n=2048):
    d, y, we, wv = factors(m, p, n, seed)
    d = torch.cat([d, reflect(d)])
    we = we.repeat(2) / 2
    y, ix = torch.unique(torch.cat([y, y.flip(1)]), dim=0, return_inverse=True)
    wv = wv.new_zeros(len(y)).index_add_(0, ix, wv.repeat(2) / 2)
    mirror = ix.new_empty(len(y))
    mirror[ix] = ix.roll(len(ix) // 2)
    character = (1 - 2 * (y.sum(1) % 2)).double()
    psi, h, _, u, v = action(op, m, d, y, tau)
    q, r, e = weighted_pair(psi, h, we, wv)
    torch.testing.assert_close(
        q, q.roll(len(d) // 2, 0)[:, mirror] * character * sign, atol=1e-10, rtol=1e-7
    )
    norm = (psi * we.sqrt()[:, None] * wv.sqrt()).norm()
    frame = SchmidtFrame.decompose(q.cpu()).truncate(1e-6)
    a, s, b = frame.left.to(d.device), frame.values.to(d.device), frame.right.to(d.device)
    # Diagonalize only the physical residual between active Schmidt supports.
    x, sv, z = torch.linalg.svd((a.T @ r @ b).cpu(), full_matrices=False)
    k = min(len(s), width)
    uu = a @ x[:, :k].to(d.device)
    vv = b @ z.T[:, :k].to(d.device)
    parity = (vv * vv[mirror] * character[:, None]).sum(0).sign()
    vv = (vv + vv[mirror] * character[:, None] * parity) / 2
    uu = (uu + uu.roll(len(d) // 2, 0) * parity * sign) / 2
    A = v.T @ (wv.sqrt()[:, None] * (b @ ((a.T @ uu) / s[:, None])))
    B = (u.T @ (we.sqrt()[:, None] * (a @ ((b.T @ vv) / s[:, None])))) / norm
    torch.testing.assert_close((u @ A) * we.sqrt()[:, None] / norm, uu, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close((v @ B) * wv.sqrt()[:, None], vv, rtol=1e-6, atol=1e-9)
    return (
        Retained(A, B),
        float(e),
        dict(rank=len(s), sv=sv[:k].tolist(), rho=float(r.norm()), signs=parity.tolist()),
    )


def direction(q, h, mode, rtol):
    if mode == "ipi":
        st = signed_step(q.T @ q, q.T @ h, rtol=rtol)
        return st.target(), dict(
            rank=len(st.spectrum),
            negative=int((st.spectrum < 0).sum()),
            size=float(st.coefficients.norm()),
        )
    if mode not in ("sr", "sr_physical"):
        raise ValueError(mode)
    # Ordinary energy SR, with a one-dimensional variational line search.
    p = q[:, 0] / q[:, 0].norm()
    energy = (p @ h[:, 0]) / q[:, 0].norm()
    D = q[:, 1:] - p[:, None] * (p @ q[:, 1:])
    force = D.T @ (h[:, 0] - energy * q[:, 0])
    g = D.T @ D
    shift = rtol * g.diagonal().max()
    z = -torch.linalg.solve(g + shift * torch.eye(len(g), device=g.device, dtype=g.dtype), force)
    coeff = torch.cat((-(p @ q[:, 1:] @ z / q[:, 0].norm()).view(1), z))
    norm = (q @ coeff).norm() / q[:, 0].norm()
    if not norm > 0:
        raise ArithmeticError("unresolved energy direction")
    dt = torch.arange(17, device=q.device, dtype=q.dtype)
    steps = 0.15 * torch.pow(0.5, dt)
    c = coeff[:, None] * steps / norm
    c[0] += 1
    vals = ((q @ c) * (h @ c)).sum(0) / (q @ c).square().sum(0)
    if mode == "sr_physical":
        # The two off-diagonal estimates agree at infinite sampling.
        # Use the same action on the state as the force on both sides.
        cd = c.clone()
        cd[0] -= 1
        dq, dh = q @ cd, h @ cd
        grad = (h[:, 0] - energy * q[:, 0]) @ dq
        curve = (dq * (dh - energy * dq)).sum(0)
        vals = energy + (2 * grad + curve) / (q @ c).square().sum(0)
    idx = int(vals.argmin())
    if vals[idx] >= energy:
        raise ArithmeticError("no resolved energy descent")
    return c[:, idx], dict(size=float(steps[idx]), energy_gain=float(energy - vals[idx]))


def update(op, m, p, tau, mode, seeds, sign, rtol, n=2048):
    t = clock()
    record: dict[str, Any]
    b, e, record = generate(op, m, p, tau, seeds[0], sign, n=n)
    record.update(seeds=seeds, energy=e, generate=clock() - t)

    def draw(key):
        g, info = moment(op, m, b, p, n, key, tau, e)
        record.setdefault("panels", []).append(info)
        return compressed(g)

    q, h = draw(seeds[1])
    k = b.coef.shape[1]
    ids, scores = residual_order(q[:, 0], h[:, 0], q[:, 1 : 1 + k], h[:, 1 : 1 + k], min(k, 8))
    if not ids:
        raise ArithmeticError("no resolved columns")
    record.update(order=ids, gains=scores)
    cols = [0, *[1 + i for i in ids]]
    q, h = draw(seeds[2])
    target, info = direction(q[:, cols], h[:, cols], mode, rtol)
    record.update(solve=info)
    cols.extend(1 + k + i for i in ids)
    fit, test = draw(seeds[3])[0], draw(seeds[4])[0]
    vec = torch.nn.functional.pad(target, (0, len(ids)))
    theta, loss, err = realize(fit[:, cols], test[:, cols], vec)
    if not max(loss, err) <= 0.1:
        raise ArithmeticError("fit")
    layer = FactorMix(b.coef[:, ids], b.vib[:, ids])
    layer.theta.copy_(theta)
    m.layers.append(layer)
    record.update(train=loss, test=err, seconds=clock() - t)
    return record


@torch.no_grad()
def main(case, mode):
    t = clock()
    op, model, p, meta, idx = restore(case, 2)
    m = Mixed(model)
    sign = -1 if model.profiles.new.feats.frame.optical else 1
    offset = 10000 * int(case == "opt")

    def check(key):
        stream = ProductPanels(p.electronic, p.vibration, 4096, key + offset)
        return observe(op, m, meta["tau"], stream, core=m.profiles.new.y)

    data: dict[str, Any] = dict(**meta, arm=mode, run=os.environ["SLURM_JOB_ID"], records=[])
    for j in range(5):
        keys = [
            base + offset + j * 100
            for base in [733300000, 734300000, 735300000, 736300000, 736300002]
        ]
        row = update(op, m, p, meta["tau"], mode, keys, sign, meta["rtol"])
        row["screen"] = check(737300000 + 100 * j)
        row["approve"] = check(737310000 + 100 * j)
        row["elapsed"] = clock() - t
        data["records"].append(row)
        path = Path(f"out/step{j}.pt")
        torch.save(m.layers.state_dict(), path)
        row["sha"] = digest(path)
        data.update(peak=torch.cuda.max_memory_allocated(), elapsed=clock() - t)
        Path("out/log.json").write_text(json.dumps(data, allow_nan=False))
        print(j, row["screen"], row["approve"], row["elapsed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
