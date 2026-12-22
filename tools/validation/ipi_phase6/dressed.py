"""Charge fluctuations multiplying centered single-phonon orbital responses."""

import torch
from torch import nn

from nqs_torch.models.vibronic import orbital_frame

from .linked import fields


def centered_interaction(op, optical):
    """Return the density kernel and half its free-state trace against charge covariance."""
    u = orbital_frame(op.n, device=op.omega.device)
    p = u[:, :-1] @ u[:, :-1].T
    a = p
    interference = 0.0
    if optical:
        occupied, virtual = u[:, -2:].T
        a = p - occupied.outer(occupied) + virtual.outer(virtual)
        # Both coherent single promotions contribute to the singlet density.
        interference = 2 * (occupied * virtual).outer(occupied * virtual)
    density = (a + p).diagonal()
    mean = density - 1
    second = mean.outer(mean) + density.diag() - a.square() - p.square() + interference
    v = op.repulsion.clone().fill_diagonal_(op.u)
    return v, 0.5 * (second * v).sum()


class DressedElectrons(nn.Module):
    v: torch.Tensor
    average: torch.Tensor
    slots: torch.Tensor
    take: torch.Tensor
    means: torch.Tensor

    def __init__(self, base, op, optical, slots, take):
        super().__init__()
        self.base = base
        v, average = centered_interaction(op, optical)
        force, _, _ = fields(op, optical)
        self.register_buffer("v", v)
        self.register_buffer("average", average)
        self.register_buffer("slots", slots)
        self.register_buffer("take", take)
        self.register_buffer("means", torch.cat((force[: op.n // 2], force.new_zeros(op.n // 2))))

    def forward(self, d):
        data, hidden = self.base(d)
        up, down = d.double().chunk(2, 1)
        q = up + down - 1
        fluctuation = 0.5 * ((q @ self.v) * q).sum(1, keepdim=True) - self.average
        anchor = data[:, :1]
        corr = data[:, self.take] - anchor * self.means
        data = data.clone()
        data[:, self.slots] = fluctuation * torch.cat(
            (corr, anchor.expand(-1, len(self.v) // 2)), 1
        )
        return data, hidden


@torch.no_grad()
def add_dressing(model, op):
    from .linked import LinkedElectrons

    n = op.n
    e = model.electronic
    linked = isinstance(e, LinkedElectrons)
    base = e.base if linked else e
    single = getattr(base, "bank", base)
    v = model.vibration
    if op.levels < 2 or single.response is None or (v.products[0, :, 0] != 1).any():
        raise ValueError("need the vacuum and full single-phonon response bank")
    free = torch.arange(len(model.theta), device=op.omega.device)
    available = (free >= 7 * n // 2) & (free != getattr(base, "slot", -1))
    if linked:
        available[e.slots - 1] = False
    need = 3 * n // 2
    slots = free[available][-need:] + 1
    if len(slots) != need:
        raise ValueError("not enough surplus channels for charge dressing")
    parts = []
    for kind in (6, 7, 5):
        ids = (single.kind == kind).nonzero().flatten()[: n // 2]
        if not torch.equal(single.index[ids], free[: n // 2]):
            raise ValueError("missing single-phonon profile")
        parts.append(ids + 1)
    source = torch.cat(parts)
    vib = v.base if linked else v
    vib.products[slots] = vib.products[source]
    vib.characters[slots] = vib.characters[source]
    if linked:
        v.products[slots] = vib.products[slots]
        v.characters[slots] = vib.characters[slots]
    model.electronic = DressedElectrons(e, op, single.bonds.optical, slots, source[:n])
