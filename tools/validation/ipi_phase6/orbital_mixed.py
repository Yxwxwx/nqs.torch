"""Connected phonon and Coulomb responses via a free-orbital commutator.

Let A solve [T,A]+omega A=-F for a centered force, S q be the first
electronic correction and V the centered interaction. The mixed source
-F S q - V A q equals (T-E+omega) A S q + [A,V] q. The commutator
is at most two-body. Only this dictionary construction divides by free
orbital energy differences. The physical Hamiltonian remains unmodified.
"""

from math import sqrt

import torch
from torch import nn

from .coulomb import CoulombResponse
from .linked import fields


def _kernels(op, base):
    """Normal-ordered spin-free kernels indexed by annihilator, creator."""
    n = op.n
    u = base.orbitals
    k = n // 2 + int(base.optical)
    eps = (
        -2
        * op.t
        * (torch.pi * torch.arange(1, n + 1, device=u.device, dtype=u.dtype) / (n + 1)).cos()
    )
    gap = eps[None, :] - eps[:, None]
    tol = 256 * torch.finfo(u.dtype).eps * op.t
    bond = u[:-1, :, None] * u[1:, None, :]
    bond = bond + bond.mT
    force = torch.nn.functional.pad(bond, (0, 0, 0, 0, 1, 1)).diff(dim=0)
    g = 0.5 * op.t * op.g

    def solve(x, d):
        return torch.where(d.abs() > tol, x / d, 0.0)

    a = solve(-g * force, gap.T + op.omega[:, None, None])
    shift = g * fields(op, base.optical)[0] / op.omega
    v = op.repulsion.clone().fill_diagonal_(op.u)
    h = u.T @ ((0.5 * v.diagonal() - v.sum(1))[:, None] * u)
    one = solve((a @ h - h @ a)[:, :, :k].mT, gap[:k] + op.omega[:, None, None])
    prod = (u[:, :, None] * u[:, None, :]).flatten(1)
    pair = (0.5 * prod.T @ v @ prod).reshape(n, n, n, n)
    comm = torch.einsum("pac,icjb->piajb", a, pair[:k, :, :k, :])
    comm -= torch.einsum("pci,cajb->piajb", a[:, :, :k], pair[:, :, :k, :])
    comm = comm + comm.permute(0, 3, 4, 1, 2)
    den = gap[:k, :, None, None] + gap[None, None, :k, :]
    two = solve(comm, den + op.omega[:, None, None, None, None])
    return a, shift, one.flatten(1), two.flatten(1)


class MixedOrbitals(nn.Module):
    """Evaluate all phonon sources without two-hop determinant neighborhoods."""

    a: torch.Tensor
    shift: torch.Tensor
    linear: torch.Tensor
    pair: torch.Tensor
    constant: torch.Tensor

    def __init__(self, op, optical):
        super().__init__()
        self.coul = CoulombResponse(op, optical)
        a, shift, one, two = _kernels(op, self.coul)
        n = op.n
        m = n // 2
        k = m + int(optical)
        self.register_buffer("a", a.flatten(1).contiguous())
        self.register_buffer("shift", shift)
        # For the unrotated closed shell K=P+X, X is occupied-to-virtual.
        # A HOMO-LUMO derivative adds a single row and a single column.
        # Combine the same-spin exchange into spin sum/difference channels
        # and contract the identity P once before evaluating configurations.
        g = two.reshape(n, k, n, k, n)
        exchange = g.transpose(1, 3).flatten(3, 4).flatten(1, 2)
        direct = g.reshape_as(exchange)
        charge = direct - 0.5 * exchange
        p = 2 * torch.eye(k, n, dtype=a.dtype, device=a.device)
        if optical:
            p[m, m] = 0
        v = charge @ p.flatten()
        self.register_buffer("linear", one + 2 * v)
        self.register_buffer("constant", (one + v) @ p.flatten())
        j = n - k

        def restrict(t):
            t = t.reshape(n, k, n, k, n)[:, :m, m:, :, j:]
            return t.flatten(3).flatten(1, 2).transpose(0, 1).flatten(1)

        self.register_buffer("pair", torch.stack((restrict(charge), restrict(-0.5 * exchange))))

    def _wick(self, k, slope=None):
        """Closed-shell Wick polynomial and the optical singlet differential."""
        b, _, r, n = k.shape
        m = n // 2
        j = n - r
        base = self.coul
        x = k.flatten(2)
        rho = x.sum(1)
        direct = rho @ base.direct
        exchange = x @ base.exchange
        c = ((direct + base.one) * rho).sum(1) - (exchange * x).sum((1, 2))
        # Bra rotation by A differentiates K as K A (I-K).
        grad = (base.one + 2 * direct[:, None] - 2 * exchange).reshape_as(k)

        def pad(v):
            return torch.nn.functional.pad(v, (0, n - r))

        g = k.mT @ grad
        derivative = g - pad(g @ k.mT)
        force = self.a.view(n, n, n)[:, :, :r].mT.flatten(1)
        mean = rho @ force.T + self.shift
        product = -c[:, None] * mean - derivative.sum(1).flatten(1) @ self.a.T

        def spins(v):
            u, d = v.unbind(1)
            return torch.stack((u + d, u - d))

        excitations = spins(k[:, :, :m, m:]).flatten(2)
        fields = (excitations @ self.pair).reshape(2, b, n, r, r)
        pair = (fields[:, :, :, :m, m - j :] * excitations.reshape(2, b, 1, m, m)).sum((0, 3, 4))
        # K is exactly P on the closed-shell columns. Only X enters
        # the remaining linear term, including its coupling to P.
        linear = self.linear.reshape(n, r, n)[:, :m, m:].flatten(1)
        value = product + self.constant + excitations[0] @ linear.T + pair
        if slope is None:
            return value
        dx = slope.flatten(2)
        drho = dx.sum(1)
        dc = (grad * slope).sum((1, 2, 3))
        dg = (2 * (drho @ base.direct)[:, None] - 2 * (dx @ base.exchange)).reshape_as(k)
        p = slope.mT @ grad + k.mT @ dg
        dv = p - pad(p @ k.mT + g @ slope.mT)
        delta = (
            -dc[:, None] * mean - c[:, None] * (drho @ force.T) - dv.sum(1).flatten(1) @ self.a.T
        )
        delta += drho @ self.linear.T + 2 * (fields * spins(slope[:, :, :, j:])[:, :, None]).sum(
            (0, 3, 4)
        )
        weight = k[..., m - 1, m].sum(1)
        return (value * weight[:, None] + delta) / sqrt(2)

    def _batch(self, d):
        f = self.coul.frame
        u = self.coul.orbitals
        n = len(u)
        m = n // 2
        z = d.reshape(len(d), 2, n).double()
        p = f.sine + z @ f.pairs
        amp = ((z * (f.sine + p)).sum((1, 2)) * 0.5 + f.log_scale).exp()
        move = z.unsqueeze(3).bool() & ~z.unsqueeze(2).bool()
        parity = 1 - 2 * ((z.cumsum(-1).unsqueeze(2) - z.cumsum(-1).unsqueeze(3)) % 2)
        parity = parity * torch.where(f.cos[:, None] < f.cos[None, :], -1.0, 1.0)
        trans = torch.where(
            move, (p.unsqueeze(2) - p.unsqueeze(3) - f.pairs).exp() * parity, 0.0
        ) + torch.diag_embed(z)
        k = (u[:, :m].T @ trans.mT) @ u
        if not self.coul.optical:
            return amp[:, None] * self._wick(k)
        hole = k[..., m - 1 : m, :]
        slope = (
            torch.cat((-k[..., m : m + 1], torch.ones_like(k[..., 0:1, m : m + 1])), dim=-2) * hole
        )
        k = torch.cat((k, torch.zeros_like(hole)), dim=-2)
        return amp[:, None] * self._wick(k, slope)

    def forward(self, d):
        if not len(d):
            return self.a.new_empty((0, len(self.a)))
        size = max(
            1, 8_000_000 // (2 * len(self.a) * (len(self.a) // 2 + int(self.coul.optical)) ** 2)
        )
        return torch.cat([self._batch(x) for x in d.split(size)])


class OrbitalFeatures(nn.Module):
    """Resolve opposite displacements into relative reflection sectors."""

    slots: torch.Tensor

    def __init__(self, base, op, slots):
        super().__init__()
        self.base = base
        self.response = MixedOrbitals(op, base.base.bank.bonds.optical)
        self.register_buffer("slots", slots)

    def forward(self, d):
        data, hidden = self.base(d)
        f = self.response(d)
        left, right = f.chunk(2, 1)
        right = right.flip(1)
        result = data.clone()
        result[:, self.slots] = 0.5 * torch.cat((left - right, left + right), 1)
        return result, hidden


@torch.no_grad()
def attach(model, op):
    """Keep all first-order and compact vacuum channels in the same model."""
    from .compact_charge import CompactCharge

    e = model.electronic
    if not isinstance(e, CompactCharge):
        raise ValueError("require a compact charge bank")
    n = op.n
    el = e.base.bank
    x = torch.arange(7 * n // 2, len(model.theta), device=e.slots.device)
    x = x[(x != e.base.slot) & ~torch.isin(x + 1, e.slots)]
    if len(x) < n:
        raise ValueError("need one spare channel per mode")
    slots = x[-n:] + 1
    src = torch.cat([(el.kind == kind).nonzero().flatten()[: n // 2] for kind in (6, 7)]) + 1
    v = model.vibration
    if len(src) != n or (v.products[0, :, 0] != 1).any():
        raise ValueError("need a vacuum anchor with first-order phonon channels")
    response = OrbitalFeatures(e, op, slots)
    v.products[slots] = v.products[src]
    v.characters[slots] = v.characters[src]
    model.electronic = response
    return slots
