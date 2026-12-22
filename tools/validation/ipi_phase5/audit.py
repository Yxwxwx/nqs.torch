"""Development audit of the one-state chart against the uncompressed determinant basis."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from .model import Vibronic
from .path import TARGETS, Panel, Path
from .step import lift


@torch.no_grad()
def audit(target, nmax, device, variant):
    t = perf_counter()
    path = Path(target, nmax=nmax)
    net = Vibronic(path, 12031, variant).to(device)
    panel = Panel.exact(path, device).connect(0.125)
    p = net.parameters_flat()
    rng = np.random.default_rng(1773)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    value, j, basis = net.evaluate(panel.union, True)
    assert j is not None and basis is not None
    hv = panel.action(value)
    hj = panel.action(j)
    w = panel.weight
    x = value[panel.index]
    jac = j[panel.index]
    g = jac.T @ (w * x)
    jac -= x[:, None] * g
    hj -= hv[:, None] * g
    energy = x @ (w * hv)
    r = hv - energy * x
    hj -= energy * jac
    d = torch.as_tensor(rng.normal(size=jac.size(1)), device=device)
    dp = lift(basis, d)

    def diff(a):
        net.install(p + a * dp)
        z = net.evaluate(panel.union)[0]
        return z / (w @ z[panel.index].square()).sqrt()

    fd = (diff(1e-6) - diff(-1e-6)) / 2e-6
    err = (jac @ d - fd[panel.index]).norm() / (jac @ d).norm()
    berr = (hj @ d - panel.action(fd) + energy * fd[panel.index]).norm() / (hj @ d).norm()
    net.install(p)
    exact = path.sector
    q = exact.start(path.k)
    hx = path.Z @ exact.action(q, 0.125).reshape(exact.shape)
    hdiff = (torch.as_tensor(hx.ravel()[panel.ids], device=device) - hv).norm()
    # Weighted signed operator tested explicitly against a matrix-free product.
    projected = jac.T @ (w[:, None] * hj)
    vj = panel.action(j @ d) - hv * (g @ d) - energy * (jac @ d)
    explicit = projected @ d
    dual = jac.T @ (w * vj)
    adjoint = (dual - explicit).norm() / dual.norm()
    skew = (projected - projected.T).norm() / projected.norm()
    wc = float((w @ x.square() - 1).abs())
    stats = dict(
        target=target,
        device=device,
        variant=variant,
        nmax=nmax,
        parameters=len(p),
        cols=len(d),
        rho=float((w @ r.square()).sqrt()),
        norm=wc,
        jvp=float(err),
        hj=float(berr),
        matvec=float(adjoint),
        skew=float(skew),
        h0=float(hdiff),
        time=perf_counter() - t,
        peak=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        **panel.stats,
    )
    print(json.dumps(stats), flush=True)
    assert max(wc, float(adjoint), float(skew), float(hdiff)) < 1e-9
    assert max(float(err), float(berr)) < 1e-6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    parser.add_argument("nmax", type=int)
    parser.add_argument("--variant", default="mixed")
    parser.add_argument("--target", default="all")
    args = parser.parse_args()
    for tag in TARGETS if args.target == "all" else [args.target]:
        audit(tag, args.nmax, args.device, args.variant)
