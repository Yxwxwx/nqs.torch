"""Numerical controls for the physical-sector training scripts, distinct from judges."""

import itertools

import torch

from nqs_torch.estimator._product_forms import row_action

from .banks import prepare
from .physical import SurfaceHeads, build, chain_forms, nes_system, surface_forms


def determinant(x):
    # Polynomial, including at determinant nodes.
    k = x.shape[-1]
    y = x.new_zeros(len(x))
    for cols in itertools.permutations(range(k)):
        inv = sum(i > j for i, j in itertools.combinations(cols, 2))
        y = y + (-1) ** inv * x[:, range(k), list(cols)].prod(1)
    return y


def check_tuples(k):
    n, m = 6, 3
    y = torch.randn(n, k, dtype=torch.float64)
    y[0] = 0
    deriv = torch.randn(n, k, m, dtype=torch.float64)
    # Do not require a symmetric discrete estimator on a finite panel.
    hy = torch.randn_like(y)
    ids = torch.tensor(list(itertools.product(range(n), repeat=k)))
    f = y[ids]
    value = determinant(f)
    hv = torch.zeros_like(value)
    for i in range(k):
        z = f.clone()
        z[:, i] = hy[ids[:, i]]
        hv += determinant(z)

    def fn(t):
        return determinant((y + (deriv * t).sum(2))[ids])

    jac = torch.func.jacfwd(fn)(y.new_zeros(k, m)).flatten(1)
    norm = value @ value
    jac -= value[:, None] * (value @ jac / norm)
    energy = value @ hv / norm
    basis = torch.cat((y, deriv.flatten(1)), 1)
    metric, force, roots, _ = nes_system(basis.T @ basis, basis.T @ hy, k)
    for x, z in [
        (roots.sum(), energy),
        (force, 2 * jac.T @ hv / norm),
        (metric, jac.T @ jac / norm),
    ]:
        torch.testing.assert_close(x, z, atol=1.0e-11, rtol=1.0e-11)
        print(k, x.shape, float((x - z).abs().max()))


@torch.no_grad()
def check_surface(family, n, levels, target, roots):
    seed = 104109
    cfg = dict(
        family=family,
        n=n,
        levels=levels,
        target=target,
        seed=seed,
        capacity=144,
        count=256,
        device="cpu",
    )
    op, model, panels = build(cfg)
    assert isinstance(model, SurfaceHeads)
    model.theta.normal_(std=0.02)
    x, p = panels.joint()
    g, a, _, _ = surface_forms(op, model, (x, p))
    q, jac = model._evaluate(x, derivative=True)
    assert jac is not None
    for i, label in roots:
        single, _, _ = prepare(op, label, cfg["capacity"], seed, response=True)
        single.theta.copy_(model.theta[i])
        reference = single.chart()(x)
        torch.testing.assert_close(reference[:, 0], q[:, i])
        torch.testing.assert_close(reference[:, 1:], jac[:, i])
    _, hq = row_action(op, x, model.values, 1.0)
    z = torch.cat((q, jac.flatten(1)), 1)
    torch.testing.assert_close(g, (z.T * (-p).exp()) @ z / len(p))
    torch.testing.assert_close(a, (z.T * (-p).exp()) @ hq / len(p))
    print(target, model.labels, flush=True)


@torch.no_grad()
def check_chain():
    cfg = dict(
        family="ppp", n=6, levels=3, target="opt0", seed=104109, capacity=48, count=16, device="cpu"
    )
    op, model, panels = build(cfg)
    assert not isinstance(model, SurfaceHeads)
    model.theta.normal_(std=0.02)
    el, ph = panels.pools()
    g, a, _, _ = chain_forms(op, model, (el, ph))
    x = torch.cat((el[0].repeat_interleave(len(ph[0]), 0), ph[0].repeat(len(el[0]), 1)), 1)
    w = (-el[1][:, None] - ph[1]).exp().flatten() / len(x)
    z, hz = row_action(op, x, model.chart(), 1.0)
    torch.testing.assert_close(g, (z.T * w) @ z, atol=1.0e-10, rtol=1.0e-10)
    torch.testing.assert_close(a, (z.T * w) @ hz, atol=1.0e-10, rtol=1.0e-10)
    print("PPP contractions", len(x), float(((z.T * w) @ hz - a).abs().max()))


if __name__ == "__main__":
    torch.manual_seed(104109)
    for size in (1, 2, 3):
        check_tuples(size)
    check_surface("bedt", 2, 24, "plus0", [(0, "gs")])
    check_surface("bedt", 2, 24, "minus0to16", [(16, "16")])
    check_surface("pyra", 4, 17, "plus0to18", [(i, str(i)) for i in [0, 6, 9, 18]])
    check_surface("pyra", 8, 16, "plus0to12", [(0, "plus0"), (12, "nu1")])
    check_chain()
