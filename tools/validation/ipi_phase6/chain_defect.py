"""Offline six-site tangent audit with independent operator and blocked normal moments."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from nqs_torch.optimizer._projected_correction import signed_step

from ..ipi_phase4.common import dump
from .ppp_judge import Oracle
from .surface_judge import replay


@torch.no_grad()
def moments(oracle, model, theta, tau):
    occ = torch.tensor([[int(i in c) for i in range(6)] for c in combinations(range(6), 3)])
    d = torch.cat((occ.repeat_interleave(len(occ), 0), occ.repeat(len(occ), 1)), 1)
    y = torch.tensor(np.indices((3,) * 6).reshape(6, -1).T.copy())
    model.theta.copy_(theta)
    chart = model.chart()
    left, right = chart.left(d).numpy(), chart.right(y).numpy()
    mix = chart.mix.numpy()

    # Only local factor banks exist. No 291600-by-m array is needed.
    def expand(coef):
        return (left * (mix @ coef)) @ right.T

    def project(x):
        return mix.T @ np.sum(left * (x @ right), 0)

    gram = mix.T @ ((left.T @ left) * (right.T @ right)) @ mix
    k = np.zeros_like(gram)
    k2 = np.zeros_like(gram)
    # <HQ_i,HQ_j> from separable one-hop factors. No H² evaluation.
    diagonal = oracle.hop + tau * (oracle.he - oracle.hop)
    hu = diagonal @ left
    hv = oracle.osc[:, None] * right
    hv += tau * (oracle.hp @ right - hv)
    terms = [(hu, right), (left, hv)]
    for a, b in zip(oracle.ops, oracle.vib, strict=True):
        terms.append((tau * (a @ left), b @ right))
    for u, v in terms:
        k += mix.T @ ((left.T @ u) * (right.T @ v)) @ mix
        for a, b in terms:
            k2 += mix.T @ ((a.T @ u) * (b.T @ v)) @ mix
    ref = oracle.action(expand(np.eye(len(gram))[0]), tau)
    np.testing.assert_allclose(project(ref), k[:, 0], atol=5e-12)
    return gram, k, k2, expand


def audit(folder):
    cfg, summary, seal, model, times, params = replay(folder)
    target = cfg["target"]
    oracle = Oracle(1 if target == "gs" else -1)
    out = []
    for name, tau, theta in [
        ("initial", 1 / 32, params[0]),
        ("retained", times[-1], params[-1]),
        ("next", times[-1] + 1 / 32768, params[-1]),
    ]:
        g, k, k2, expand = moments(oracle, model, theta, tau)
        step = signed_step(torch.from_numpy(g), torch.from_numpy(k), damping=0.0)
        e = float(step.energy)
        b = step.base.numpy()
        z = step.basis.numpy()
        r = expand(b)
        res = oracle.action(r, tau) - e * r
        w = k2 - e * (k + k.T) + e**2 * g
        # Least residual in the entire resolved horizontal tangent, unconstrained.
        d = np.linalg.lstsq(z.T @ w @ z, -z.T @ w @ b, rcond=1e-10)[0]
        ns = np.indices((3,) * 6).reshape(6, -1).sum(0)

        def components(mat):
            return [1000 * np.linalg.norm(mat[:, np.minimum(ns, 3) == j]) for j in range(4)]

        corrected = expand(b + z @ d)
        best = oracle.action(corrected, tau) - e * corrected
        linear = expand(step.target().numpy())
        linear /= np.linalg.norm(linear)
        applied = oracle.action(linear, tau)
        item = dict(
            target=target,
            seal=seal,
            job=summary["job"],
            point=name,
            tau=tau,
            rank=z.shape[1],
            rho_meV=1000 * np.linalg.norm(res),
            by_phonons=components(res),
            signed_meV=1000 * np.linalg.norm(applied - (linear * applied).sum() * linear),
            projected_best_meV=1000 * np.linalg.norm(best),
            best_by_phonons=components(best),
            correction_norm=np.linalg.norm(d),
        )
        print(
            target,
            name,
            *(
                round(float(item[x]), 6)
                for x in ("tau", "rho_meV", "signed_meV", "projected_best_meV", "correction_norm")
            ),
            flush=True,
        )
        out.append(item)
    return out


if __name__ == "__main__":
    dump(Path(sys.argv[1]), [item for p in sys.argv[2:] for item in audit(Path(p))])
