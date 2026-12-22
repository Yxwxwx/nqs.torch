"""Sampled electron-phonon response columns about a free-chain anchor.

Write u and t_i for the Coulomb and centered one-phonon first derivatives.
Fit the connected second-order source -(V-<V>) t_i - (G_i-<G_i>) u
against (H_hop-E_free+omega_i) on an independent determinant pilot.
Reflection splits the columns into two sectors. Freeze the fitted features
before drawing the samples for the signed IPI solve.
"""

import torch
from torch import nn

from .coulomb import CoulombResponse
from .dressed import centered_interaction
from .linked import fields


def dictionary(bank, d):
    # Complement the reflection-even squared charge features with odd ones.
    # Both remain even under particle-hole exchange.
    data, hidden = bank(d)
    up, down = d.chunk(2, 1)
    odd = core(bank).features((up + down - 1).double()).square() - hidden
    return torch.cat((data, data[:, 1:] * hidden, data[:, 1:] * odd), 1), hidden


class Mixed(nn.Module):
    """Reuse a fixed number of readouts, retaining the nodal electronic amplitudes."""

    slot: torch.Tensor
    transform: torch.Tensor

    def __init__(self, bank, slot, transform):
        super().__init__()
        self.base = bank
        self.register_buffer("slot", slot)
        self.register_buffer("transform", transform)

    def forward(self, d):
        features, hidden = dictionary(self.base, d)
        new = features @ self.transform
        data = features[:, : hidden.shape[1] + 1].clone()
        data[:, self.slot] = new
        return data, hidden


def core(e):
    while hasattr(e, "base"):
        e = e.base
    return getattr(e, "bank", e)


def first(op, e, d):
    bank = core(e)
    optical = bank.bonds.optical
    f, _, _ = fields(op, optical)
    a = bank.bonds(d)[0]
    response = bank.response(d, bank.bonds)
    t = -op.t * op.g / (2 * op.omega) * (response[:, : op.n] + response[:, op.n :] - a[:, None] * f)
    return t


def mixed_actions(op, e, d):
    """Return the electronic dictionary, shifted hopping action and mixed source.

    In PeierlsChain.factor_actions the first n-1 factors are individual
    bond hoppings even at zero coupling. The penultimate one is H_hop.
    An empty vibrational batch avoids constructing spectator strings.
    """
    n = op.n
    optical = core(e).bonds.optical
    coul = CoulombResponse(op, optical)

    def evaluate(rows):
        return torch.cat((dictionary(e, rows)[0], -coul(rows)[:, None]), 1)

    u = evaluate(d)
    v = u[:0, :1]
    y = d[:0, :n]
    forces = []
    iterator = op.factor_actions(d, y, u, v, evaluate, lambda r: v, 0.0)
    for _ in range(n - 1):
        forces.append(next(iterator)[1][:, -1])
    hop = next(iterator)[1]
    j = torch.arange(1, n // 2 + 1, device=d.device, dtype=u.dtype)
    eps = -2 * op.t * (torch.pi * j / (n + 1)).cos()
    energy = 2 * eps.sum() - (2 * eps[-1] if optical else 0.0)
    free = hop - energy * u
    f, _, _ = fields(op, optical)
    charge, ave = centered_interaction(op, optical)
    z = d[:, :n].double() + d[:, n:] - 1
    dv = 0.5 * (z * (z @ charge)).sum(1) - ave
    # Subtract the free electronic expectation of each force. The mean
    # displacement times the Coulomb correction is already in CrossState.
    force = torch.nn.functional.pad(torch.stack(forces, 1), (1, 1)).diff(dim=1)
    connected = 0.5 * op.t * op.g * (force - u[:, -1:] * f)
    rhs = -dv[:, None] * first(op, e, d) - connected
    return u[:, :-1], free[:, :-1], rhs


@torch.no_grad()
def fit(op, model, guide, count, seed):
    n = op.n
    if count < 1:
        raise ValueError("a positive electronic pilot size is required")
    if not model.anchor_tangent or model.linear or not hasattr(model.electronic, "slots"):
        raise ValueError("require the conditioned nonlinear vacuum bank with dressed columns")
    par = model.vibration.characters
    chars = torch.cat((par, par[1:], -par[1:]))
    dev = op.omega.device
    d = guide.draw(count, torch.Generator(device=dev).manual_seed(seed))
    w = (-0.5 * guide.log_prob(d)).exp()[:, None] / count**0.5
    pieces = [mixed_actions(op, model.electronic, b) for b in d.split(1024)]
    a, h, r = (torch.cat(part) * w for part in zip(*pieces, strict=True))
    del pieces
    # Remove the pure electronic anchor. Its coefficient is free in each single mode.
    g = a[:, :1]
    norm = g.T @ g
    if not (norm > 0 and norm.isfinite()):
        raise ArithmeticError("unresolved electronic anchor on pilot draws")
    mean = (g.T @ a) / norm

    # Direct QR-based gesvd avoids a failed Jacobi sweep on redundant profiles.
    mat = a.new_zeros((a.shape[1], n))
    scale = []
    for side, sign in enumerate((1, -1)):
        ids = torch.where(chars == sign)[0]
        target = (r - sign * r.flip(1))[:, : n // 2] * 0.5
        if sign == 1:
            target = target - g @ ((g.T @ target) / norm)
        for freq in op.omega[: n // 2].unique():
            cols = torch.where(op.omega[: n // 2] == freq)[0]
            x = h[:, ids] + freq * a[:, ids]
            if sign == 1:
                x = x - (h[:, :1] + freq * g) @ mean[:, ids]
            left, s, right = torch.linalg.svd(
                x, full_matrices=False, driver="gesvd" if x.is_cuda else None
            )
            keep = s > s[0] * 1e-6
            c = right[keep].T @ ((left[:, keep].T @ target[:, cols]) / s[keep, None])
            err = (x @ c - target[:, cols]).norm() / target[:, cols].norm().clamp_min(1e-16)
            scale.append([sign, float(freq), int(keep.sum()), float(err)])
            k = cols + side * (n // 2)
            mat[ids[:, None], k] = c
            if sign == 1:
                mat[0, k] -= (mean[:, ids] @ c).flatten()
    if not mat.isfinite().all():
        raise ArithmeticError("nonfinite response coefficients")
    return mat, scale


@torch.no_grad()
def attach(model, op, mat):
    n = op.n
    if mat.shape != (3 * len(model.theta) + 1, n) or not mat.isfinite().all():
        raise ValueError("invalid electronic response transform")
    bank = model.electronic
    el = core(bank)
    slots = torch.arange(len(model.theta), device=mat.device)
    slots = slots[slots >= 7 * n // 2]
    e = bank
    while hasattr(e, "base"):
        if hasattr(e, "slots"):
            slots = slots[~torch.isin(slots, e.slots - 1)]
        e = e.base
    slots = slots[slots != getattr(e, "slot", -1)][-n:] + 1
    if len(slots) != n:
        raise ValueError("need more surplus columns")
    src = torch.cat([(el.kind == k).nonzero().flatten()[: n // 2] for k in (6, 7)]) + 1
    v = model.vibration
    for b in [v] + ([v.base] if hasattr(v, "base") else []):
        b.products[slots] = b.products[src]
        b.characters[slots] = b.characters[src]
    model.electronic = Mixed(bank, slots, mat)
    return slots
