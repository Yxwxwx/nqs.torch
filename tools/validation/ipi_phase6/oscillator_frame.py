"""Pilot-conditioned oscillator channels for a single nonlinear readout."""

import torch
from torch import nn

from nqs_torch.models.vibronic import low_products, product_values
from nqs_torch.sampler.vibronic import stencil_guide


@torch.no_grad()
def neighbors(op, target, count):
    """Local probes around freely generated, energetically adjacent products.

    No coupled spectrum enters the construction. Every opposite-surface
    filter is separated by a strictly positive gap from its source product.
    """
    h = op.local_matrices().cpu()
    e, u = torch.linalg.eigh(h)
    flips = op.parity.cpu()
    active = flips.nonzero().flatten().tolist()
    modes = torch.arange(len(flips))
    offsets = op.offset.cpu()
    roots = low_products(e, offsets, flips, target + count + 1)
    ref = roots[target][0]
    for energy, label in sorted(roots, key=lambda z: abs(z[0] - ref))[:count]:
        if op.total is not None and sum(label) > op.total:
            continue
        side = 1 - sum(label[i] for i in active) % 2
        other = 1 - side
        source = u[side, modes, :, list(label)]
        yield source
        if offsets[other] + e[other, :, 0].sum() <= energy:
            continue
        v = u[other]
        coeff = (v.mT @ source.unsqueeze(-1)).squeeze(-1)
        for t in (0.0, 0.75, 2.5, 6.0):
            damp = torch.exp(-t * (e[other] - e[other, :, :1]))
            resp = (v @ (coeff * damp).unsqueeze(-1)).squeeze(-1)
            resp /= resp.norm(dim=1, keepdim=True)
            resp[active] = source[active]
            for j in active:
                for step in (-1, 1):
                    occ = label[j] + step
                    if not 0 <= occ < op.levels or (
                        op.total is not None and sum(label) + step > op.total
                    ):
                        continue
                    z = resp.clone()
                    z[j] = u[other, j, :, occ]
                    yield z
                    if t == 0:
                        continue
                    for change in (0, 2 * step):
                        back = label[j] + change
                        if not 0 <= back < op.levels or (
                            op.total is not None and sum(label) + change > op.total
                        ):
                            continue
                        w = z.clone()
                        w[j] = u[side, j, :, back]
                        yield w


class OscillatorFrame(nn.Module):
    """Condition the fixed product dictionary before applying nonlinear features."""

    products: torch.Tensor
    transform: torch.Tensor

    def __init__(self, features, products, transform):
        super().__init__()
        self.features = features
        self.register_buffer("products", products)
        self.register_buffer("transform", transform)

    def forward(self, y):
        values = product_values(y, self.products)
        return torch.cat((values[:, :1], values @ self.transform), dim=1), self.features(y.double())


@torch.no_grad()
def frame(products, guide, width, count, seed):
    """Estimate the metric on disjoint IID pilot rows and fix the channel gauge.

    The first product is never changed. The remaining profiles are made
    orthogonal to this anchor in the pilot measure. Truncate only here.
    Use the same linear combinations at new centers and neighbors.
    """
    gen = torch.Generator(device=products.device).manual_seed(seed)
    g = products.new_zeros(len(products), len(products))
    rows = guide.draw(count, gen)
    for x in rows.split(512):
        w = (-0.5 * guide.log_prob(x)).exp()
        y = product_values(x, products) * w[:, None]
        g.addmm_(y.T, y, alpha=1 / count)
    if not g.isfinite().all() or not g[0, 0] > 0:
        raise ArithmeticError("unresolved oscillator anchor")
    a = g[0, 1:] / g[0, 0]
    gram = g[1:, 1:] - g[1:, :1] * a
    e, q = torch.linalg.eigh((gram + gram.T) / 2)
    rank = min(width, int((e > e[-1] * 1e-8).sum()))
    if rank < 1:
        raise ArithmeticError("empty resolved dictionary")
    rotation = q[:, -rank:] * e[-rank:].rsqrt()
    t = products.new_zeros(len(products), width)
    t[0, :rank] = -a @ rotation
    t[1:, :rank] = rotation
    return t


@torch.no_grad()
def condition(model, op, index, count, seed, nearby):
    if model.n_electronic or model.vibration.reflect:
        raise ValueError("expected a parity-reduced surface")
    bank = model.vibration
    products = bank.products
    if nearby:
        probes = torch.stack(list(neighbors(op, index, nearby))).to(products)
        products = torch.cat((products, probes))
    guide = stencil_guide(products, total=op.total)
    mix = frame(products, guide, len(model.theta), count, seed)
    model.vibration = OscillatorFrame(bank.features, products, mix)
    return guide
