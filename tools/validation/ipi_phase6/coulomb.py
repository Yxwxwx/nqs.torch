"""Free-chain commutator response to the spin-independent density interaction."""

from math import sqrt

import torch
from torch import nn

from nqs_torch.models._vibronic_response import OpenShellBonds


class CoulombResponse(nn.Module):
    r"""Apply the nonresonant two-body probe on arbitrary determinant rows.

    Divide the normal-ordered interaction by free orbital energy differences
    in the sine basis. This only defines a direction in the neural dictionary.
    For K[p,q] = <d|a_q† a_p|g>/<d|g>, Wick contraction gives the direct
    and exchanged products. The optical singlet is the first derivative of
    both occupied frames under a common HOMO to LUMO rotation.
    """

    orbitals: torch.Tensor
    direct: torch.Tensor
    exchange: torch.Tensor
    one: torch.Tensor

    def __init__(self, op, optical):
        super().__init__()
        n = op.n
        k = n // 2 + int(optical)
        self.optical = optical
        self.frame = OpenShellBonds(n, False, device=op.omega.device)
        j = torch.arange(1, n + 1, dtype=torch.float64, device=op.omega.device)
        u = (torch.pi / (n + 1) * j[:, None] * j).sin() * sqrt(2 / (n + 1))
        eps = -2 * op.t * (torch.pi * j / (n + 1)).cos()
        gaps = eps[None, :] - eps[:k, None]
        tol = 256 * torch.finfo(eps.dtype).eps * op.t

        def divide(z, den):
            return torch.where(den.abs() > tol, z / den, 0.0)

        # Include on-site U in 1/2 (n-1) V (n-1), dropping only a constant.
        v = op.repulsion.clone().fill_diagonal_(op.u)
        f = (u[:, :k, None] * u[:, None, :]).flatten(1)
        hp = 0.5 * v.diagonal() - v.sum(1)
        one = divide(hp @ f, gaps.flatten())
        pair = divide(0.5 * f.T @ v @ f, gaps.flatten()[:, None] + gaps.flatten())
        self.register_buffer("orbitals", u)
        self.register_buffer("one", one)
        self.register_buffer("direct", pair)
        self.register_buffer(
            "exchange", pair.view(k, n, k, n).transpose(0, 2).reshape(k * n, k * n)
        )

    def forward(self, d):
        n = len(self.orbitals)
        m = n // 2
        # Determinant ratios for all occupied-to-empty replacements from
        # the sine Vandermonde factors. This avoids batched matrix inverses.
        frame = self.frame
        z = d.reshape(len(d), 2, n).double()
        p = frame.sine + z @ frame.pairs
        amp = ((z * (frame.sine + p)).sum((1, 2)) * 0.5 + frame.log_scale).exp()
        move = z.unsqueeze(3).bool() & ~z.unsqueeze(2).bool()
        parity = 1 - 2 * ((z.cumsum(-1).unsqueeze(2) - z.cumsum(-1).unsqueeze(3)) % 2)
        parity = parity * torch.where(frame.cos[:, None] < frame.cos[None, :], -1.0, 1.0)
        ratios = (p.unsqueeze(2) - p.unsqueeze(3) - frame.pairs).exp()
        trans = torch.where(move, ratios * parity, 0.0) + torch.diag_embed(z)
        k = (self.orbitals[:, :m].T @ trans.mT) @ self.orbitals
        derivative = None
        if self.optical:
            weight = k[..., m - 1, m].sum(1)
            hole = k[..., m - 1 : m, :]
            slope = (
                torch.cat((-k[..., m : m + 1], torch.ones_like(k[..., 0:1, m : m + 1])), dim=-2)
                * hole
            )
            derivative = (weight, slope.flatten(2))
            k = torch.cat((k, torch.zeros_like(hole)), dim=-2)
        k = k.flatten(2)
        density = k.sum(1)
        j = density @ self.direct
        x = k @ self.exchange
        value = ((j + self.one) * density).sum(1) - (x * k).sum((1, 2))
        if derivative is not None:
            weight, ds = derivative
            delta = ((2 * j + self.one)[:, None] - 2 * x) * ds
            value = (weight * value + delta.sum((1, 2))) / sqrt(2)
        return amp * value


class ResponseFeatures(nn.Module):
    """Use one of the existing vacuum charge channels for a two-body response."""

    def __init__(self, bank, op, slot):
        super().__init__()
        self.bank = bank
        self.probe = CoulombResponse(op, bank.bonds.optical)
        self.slot = slot

    def forward(self, d):
        data, hidden = self.bank(d)
        col = self.probe(d)
        data = data.clone()
        data[:, self.slot + 1] = col
        return data, hidden


def with_coulomb(model, op):
    el = model.electronic
    options = (el.kind == 0).nonzero().flatten()
    if not len(options):
        raise ValueError("no eligible charge profile")
    # The charge response has even relative reflection and must be paired
    # with precisely the initial oscillator product, including an end mode.
    slot = int(options[-1])
    v = model.vibration
    if v.characters[slot + 1] != 1 or not torch.equal(v.products[0], v.products[slot + 1]):
        raise ValueError("incompatible vibrational partner")
    model.electronic = ResponseFeatures(el, op, slot)


class ChargeProducts(nn.Module):
    """Pair the first electronic correction with spin-scalar density correlations.

    No ratio to the optical anchor is taken, including on its cancellation nodes.
    Each feature is even under charge conjugation and spatial reflection.
    """

    kernel: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor
    slots: torch.Tensor

    def __init__(self, base, op, slots):
        super().__init__()
        from .dressed import centered_interaction

        self.base = base
        kernel, mean = centered_interaction(op, base.bank.bonds.optical)
        self.register_buffer("kernel", kernel)
        self.register_buffer("mean", mean)
        self.register_buffer("slots", slots)
        self.register_buffer(
            "scale", torch.arange(op.n, 0, -1, device=kernel.device, dtype=kernel.dtype).rsqrt()
        )

    def forward(self, d):
        data, hidden = self.base(d)
        up, down = d.chunk(2, 1)
        z = (up + down - 1).double()
        n = z.shape[1]
        # Lag l = sum_i z_i z_(i+l). Zero padding keeps the open ends.
        shifted = torch.nn.functional.pad(z, (0, n - 1)).unfold(1, n, 1)
        pairs = (shifted * z[:, None, :]).sum(2) * self.scale
        dv = 0.5 * ((z @ self.kernel) * z).sum(1, keepdim=True) - self.mean
        c = data[:, self.base.slot + 1, None]
        vq = dv * data[:, :1]
        out = data.clone()
        out[:, self.slots] = torch.cat((c * pairs, c * dv, vq, dv * vq), 1)
        return out, hidden


@torch.no_grad()
def add_charge_products(model, op):
    """Retain all first-order profiles and reuse only surplus channels."""
    base = model.electronic
    vibration = model.vibration
    if (
        not isinstance(base, ResponseFeatures)
        or base.bank.response is None
        or (vibration.products[0, :, 0] != 1).any()
    ):
        raise ValueError("charge products require a conditioned Coulomb vacuum bank")
    n = op.n
    slots = torch.arange(7 * n // 2, len(model.theta), device=model.theta.device)
    slots = slots[slots != base.slot][: n + 3] + 1
    if len(slots) != n + 3:
        raise ValueError("insufficient surplus channels for charge products")
    vibration.products[slots] = vibration.products[0].clone()
    vibration.characters[slots] = 1
    model.electronic = ChargeProducts(base, op, slots)
