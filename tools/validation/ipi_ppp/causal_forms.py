"""Common quadrature for bare and full-carrier charge readouts in real FP64."""

from typing import Any

import torch

from nqs_torch.estimator._product_forms import _merge_occupations


def charge_jet(m, indices):
    chart = m.source.chart(indices)

    def el(d):
        return chart.left(d) * (m.features(d) @ m.weight).exp()[:, None]

    return el, chart.right, chart.mix


def moments(op, m, indices, pools, *, core=None, feature=None) -> dict[str, Any]:
    """Contract the base Gram and sampled force, adding J columns without duplicating channels."""
    (d, ld), (y, ly) = pools
    we = (-ld).exp() / len(d)
    wv = (-ly).exp() / len(y)
    if core is not None:
        take = y.sum(1) > 2
        y = torch.cat((core, y[take]))
        wv = torch.cat((wv.new_ones(len(core)), wv[take]))
    y, wv = _merge_occupations(y, wv)
    el, vib, c = charge_jet(m, indices)
    u, v = el(d), vib(y)
    j = m.features(d) if feature is None else feature(d)
    lhs = u.T * we
    rhs = v.T * wv
    b = rhs @ v
    a = lhs @ u
    s = c.T @ (a * b) @ c
    # Conditional overlaps with the state, one scalar per electronic row and column.
    x = (u * ((u * c[:, 0]) @ b.T)) @ c
    cross = x.T @ (j * we[:, None])
    sj = j.T @ ((we * x[:, 0])[:, None] * j)
    gram = torch.cat((torch.cat((s, cross), 1), torch.cat((cross.T, sj), 1)))
    z = torch.zeros_like(u)
    k = torch.zeros_like(s)
    for coeff, eu, vv in op.factor_actions(d, y, u, v, el, vib, 1.0):
        b = rhs @ vv
        k += coeff * (c.T @ ((lhs @ eu) * b) @ c)
        z.addmm_(eu * c[:, 0], b.T, alpha=coeff)
    h = (u * z) @ c
    force = h.T @ we
    torch.testing.assert_close(force, k[:, 0], atol=1.0e-9, rtol=1.0e-9)
    norm = we * x[:, 0]
    energy = k[0, 0] / s[0, 0]
    one = we * (h[:, 0] - energy * x[:, 0])
    concentration = one.abs().max() / one.abs().sum()
    return dict(
        gram=gram,
        h=torch.cat((force, j.T @ (we * h[:, 0]))),
        k=k,
        ess=norm.sum() ** 2 / norm.square().sum(),
        largest=concentration,
        rows=d,
        weights=norm,
        values=we * h[:, 0],
        features=j,
    )


def centered(gram, h):
    n = gram[0, 0]
    mu = gram[1:, 0] / n
    s = gram[1:, 1:] / n - mu.outer(mu)
    return (s + s.T) * 0.5, 2 * (h[1:] - h[0] * mu) / n, h[0] / n


def whiten(s):
    eig, u = torch.linalg.eigh(s)
    keep = eig > 1e-6 * eig[-1]
    return u[:, keep] * eig[keep].rsqrt(), eig
