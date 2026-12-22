"""Second-order oscillator and linked orbital probes for open-chain vacuum anchors."""

import torch
from torch import nn

from nqs_torch.models.vibronic import orbital_frame


def fields(op, optical):
    """First-order displacement D and neighbouring pair creation W, before scaling by τ."""
    n = op.n
    u = orbital_frame(n, device=op.omega.device)
    occ = u.new_full((u.shape[1],), 2)
    occ[-1] = 0
    if optical:
        occ[-2:] = 1
    order = 2 * ((u * occ) @ u.T).diagonal(1)
    force = torch.nn.functional.pad(order, (0, 1)) - torch.nn.functional.pad(order, (1, 0))
    force = (force - force.flip(0)) / 2
    f = op.t * op.g * force
    f[0] -= op.force
    f[-1] += op.force
    return force, -f / (2 * op.omega), op.spring / (4 * (op.omega[1:] + op.omega[:-1]))


def creations(y, d, w):
    """Vacuum coefficients of a_i†D, a_i†W and W² on the requested rows only.

    For a removed site i, one remaining quantum has index sum(y*j)-i.
    Two quanta from W must occupy adjacent sites. Their index sum fixes
    the lower site and both occupancies must still be positive after removal.
    """
    n = y.shape[1]
    sites = torch.arange(n, device=y.device)
    count = y.sum(1, keepdim=True)
    moment = (y * sites).sum(1, keepdim=True)
    other = moment - sites
    root = y.to(d.dtype).sqrt()
    single = torch.where(count == 2, root * d[other.clamp(0, n - 1)], 0.0)
    j = ((other - 1) // 2).clamp(0, n - 2)
    adjacent = (
        (count == 3)
        & (y.gather(1, j) > (j == sites).long())
        & (y.gather(1, j + 1) > (j + 1 == sites).long())
    )
    pair = torch.where(adjacent, root * w[j], 0.0)
    # W² admits only a sorted pair of adjacent pairs on a line. Two
    # distinct bonds have two orderings, a repeated bond has a 2! factor.
    positions = torch.searchsorted(
        y.cumsum(1), torch.arange(1, 5, device=y.device).expand(len(y), -1).contiguous()
    )
    a, b, c, e = positions.unbind(1)
    keep = (count[:, 0] == 4) & (b == a + 1) & (e == c + 1)
    repeated = (count[:, 0] == 4) & (a == b) & (c == e) & (c == a + 1)
    # Shared inner site of different bonds contributes sqrt(2!).
    square = torch.where(keep, 2 * w[a.clamp_max(n - 2)] * w[c.clamp_max(n - 2)], 0.0)
    square = torch.where(repeated, 2 * w[a.clamp_max(n - 2)].square(), square)
    square = torch.where(b == c, square * 2**0.5, square)
    return single, pair, square


class LinkedVibrations(nn.Module):
    """Keep proposal tables separate from signed creation amplitudes."""

    slots: torch.Tensor
    products: torch.Tensor
    characters: torch.Tensor
    d: torch.Tensor
    w: torch.Tensor

    def __init__(self, base, slots, d, w):
        super().__init__()
        self.base = base
        self.reflect = True
        self.register_buffer("slots", slots)
        self.register_buffer("d", d)
        self.register_buffer("w", w)
        n = len(d)
        product = base.products.clone()
        signs = base.characters.clone()
        signs[slots] = 1
        signs[slots[n // 2 : n]] = -1
        # One obligatory quantum and a dispersed extra site. The stencil
        # also proposes an adjacent pair and a uniform defensive component.
        cloud = torch.zeros_like(product[0])
        cloud[:, 0] = 1
        cloud[:, 1] = (d.square() + w.square().sum() / n).sqrt()
        cloud[:, 1] /= cloud[:, 1].norm()
        laws = cloud.expand(n + 3, -1, -1).clone()
        row = torch.arange(n + 3, device=slots.device)
        site = row % (n // 2)
        laws[row, site] = 0
        laws[row, site, 1] = 1
        product[slots] = laws
        self.register_buffer("products", product)
        self.register_buffer("characters", signs)

    def forward(self, y):
        data, hidden = self.base(y)
        single, pair, square = creations(y, self.d, self.w)
        c = single + pair
        half = len(self.d) // 2
        even = 0.5 * (c - c.flip(1))[:, :half]
        odd = 0.5 * (c + c.flip(1))[:, :half]
        pure = torch.stack((single @ self.d, pair @ self.d, square), 1)
        data = data.clone()
        data[:, self.slots] = torch.cat((even, odd, pure), 1)
        return data, hidden


class LinkedElectrons(nn.Module):
    slots: torch.Tensor
    take: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, base, slots, take, mean, scale):
        super().__init__()
        self.base = base
        self.register_buffer("slots", slots)
        self.register_buffer("take", take)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)

    def forward(self, x):
        data, hidden = self.base(x)
        anchor = data[:, :1]
        ep = (data[:, self.take] - anchor * self.mean) * self.scale
        data = data.clone()
        data[:, self.slots] = torch.cat((ep, anchor.expand(-1, 3)), 1)
        return data, hidden


@torch.no_grad()
def add_linked(model, op):
    """Replace surplus channels only. Preserve the original first-order tangent."""
    bank = model.electronic
    base = getattr(bank, "bank", bank)
    n = op.n
    if op.levels < 2 or base.response is None or (model.vibration.products[0, :, 0] != 1).any():
        raise ValueError("linked probes require a vacuum anchor and orbital responses")
    ids = torch.arange(n // 2, device=op.omega.device)
    take = []
    for kind in (6, 7):
        q = (base.kind == kind).nonzero().flatten()
        if len(q) < len(ids) or not torch.equal(base.index[q[: len(ids)]], ids):
            raise ValueError("incomplete first-order orbital bank")
        take.append(q[: len(ids)] + 1)
    columns = torch.cat(take)
    # The first seven channels per reflected site are reserved for the
    # conditioned bank. Exclude the two-body correction when present.
    candidates = torch.arange(len(model.theta), device=ids.device)
    candidates = candidates[(candidates >= 7 * n // 2) & (candidates != getattr(bank, "slot", -1))]
    if len(candidates) < n + 3:
        raise ValueError("insufficient surplus channels for linked probes")
    slots = candidates[-(n + 3) :] + 1
    force, d, w = fields(op, base.bonds.optical)
    mean = torch.cat((force[ids], torch.zeros_like(force[ids])))
    scale = -op.t * op.g / op.omega[ids].repeat(2)
    model.electronic = LinkedElectrons(bank, slots, columns, mean, scale)
    model.vibration = LinkedVibrations(model.vibration, slots, d, w)
