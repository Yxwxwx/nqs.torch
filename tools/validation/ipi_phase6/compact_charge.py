"""Compress the electronic second-order response into one vacuum channel.

In the free basis, let q be the normalized anchor and C the positive
CoulombResponse, (T-E0) C = (V-<V>) q. The first change in q is -C.
The second-order electronic coefficient solves the projected equation
(T-E0) b = P_perp (V-<V>) C. A separate determinant pilot approximates
this single RHS in the density-product basis. No displacement or physical
energy is estimated from this pilot during transport.
"""

import torch
from torch import nn

from .coulomb import ResponseFeatures
from .dressed import centered_interaction


def columns(base, kernel, mean, d, data):
    """Vacuum observables on an open chain, including optical anchor nodes."""
    up, down = d.chunk(2, 1)
    z = (up + down - 1).double()
    n = z.shape[1]
    shifted = torch.nn.functional.pad(z, (0, n - 1)).unfold(1, n, 1)
    scale = torch.arange(n, 0, -1, dtype=z.dtype, device=z.device).rsqrt()
    lag = (shifted * z[:, None]).sum(2) * scale
    dv = 0.5 * ((z @ kernel) * z).sum(1, keepdim=True) - mean
    q = data[:, :1]
    c = data[:, base.slot + 1, None]
    return torch.cat((q, c, dv * c, dv * q, dv.square() * q, c * lag, q * lag), 1)


def actions(op, base, rows):
    """Unweighted electronic columns, shifted actions and second-order source."""
    n = op.n
    optical = base.bank.bonds.optical
    kernel, mean = centered_interaction(op, optical)

    def evaluate(d):
        return columns(base, kernel, mean, d, base(d)[0])

    f = evaluate(rows)
    empty = f[:0, :1]
    blocks = op.factor_actions(rows, rows[:0, :n], f, empty, evaluate, lambda _: empty, 0.0)
    for _ in range(n - 1):
        next(blocks)
    h = next(blocks)[1]
    j = torch.arange(1, n // 2 + 1, device=f.device, dtype=f.dtype)
    eps = -2 * op.t * (torch.pi * j / (n + 1)).cos()
    energy = 2 * (eps.sum() - (eps[-1] if optical else 0.0))
    return f, h - energy * f


def project(f, h):
    """Fit after applying sqrt(weight) to both arrays. Remove the anchor twice.

    Project the RHS off the pilot anchor and constrain the returned
    wavefunction to be orthogonal to that anchor on the same pilot.
    """
    q = f[:, 0]
    norm = q @ q
    if not (norm > 0 and norm.isfinite()):
        raise ArithmeticError("unresolved charge pilot anchor")
    center = (q @ f[:, 1:]) / norm
    source = f[:, 2] - q * center[1]
    x = h[:, 1:] - h[:, :1] * center
    left, s, right = torch.linalg.svd(x, full_matrices=False, driver="gesvd" if x.is_cuda else None)
    keep = s > s[0] * 1e-6
    if not (keep.any() and source.norm() > 0):
        raise ArithmeticError("unresolved charge response")
    beta = right[keep].T @ ((left[:, keep].T @ source) / s[keep])
    coeff = torch.cat((-(center @ beta).reshape(1), beta))
    err = (h @ coeff - source).norm() / source.norm()
    if not (coeff.isfinite().all() and err.isfinite()):
        raise ArithmeticError("nonfinite charge response")
    return coeff, dict(rank=int(keep.sum()), defect=float(err), source_center=float(center[1]))


@torch.no_grad()
def fit(op, model, guide, count, seed):
    if not isinstance(model.electronic, ResponseFeatures) or count <= 0:
        raise ValueError("require first-order electronic response and a positive pilot size")
    d = guide.draw(count, torch.Generator(device=op.omega.device).manual_seed(seed))
    w = (-0.5 * guide.log_prob(d)).exp()[:, None] / count**0.5
    pieces = [actions(op, model.electronic, r) for r in d.split(1024)]
    return project(*(torch.cat(xs) * w for xs in zip(*pieces, strict=True)))


class CompactCharge(nn.Module):
    """Apply the frozen electronic response without building the pilot dictionary."""

    slots: torch.Tensor
    coefficients: torch.Tensor
    kernel: torch.Tensor
    mean: torch.Tensor
    lag_kernel: torch.Tensor

    def __init__(self, base, op, slots, coefficients):
        super().__init__()
        self.base = base
        kernel, mean = centered_interaction(op, base.bank.bonds.optical)
        self.register_buffer("kernel", kernel)
        self.register_buffer("mean", mean)
        self.register_buffer("slots", slots)
        self.register_buffer("coefficients", coefficients)
        i = torch.arange(op.n, device=kernel.device)
        lag = i[:, None] - i
        scaled = coefficients[5:].reshape(2, op.n) * (op.n - i).double().rsqrt()
        self.register_buffer("lag_kernel", scaled[:, lag.abs()] * (lag >= 0))

    def forward(self, d):
        data, hidden = self.base(d)
        up, down = d.chunk(2, 1)
        z = (up + down - 1).double()
        lag = (z.unsqueeze(0) @ self.lag_kernel * z.unsqueeze(0)).sum(2)
        dv = 0.5 * ((z @ self.kernel) * z).sum(1) - self.mean
        w = self.coefficients
        q = data[:, 0]
        c = data[:, self.base.slot + 1]
        b = q * (w[0] + dv * (w[3] + w[4] * dv) + lag[1]) + c * (w[1] + dv * w[2] + lag[0])
        result = data.clone()
        result[:, self.slots] = b[:, None]
        return result, hidden


@torch.no_grad()
def attach(model, op, coefficients):
    base = model.electronic
    if not isinstance(base, ResponseFeatures) or base.bank.response is None:
        raise ValueError("require conditioned first-order response")
    if coefficients.shape != (2 * op.n + 5,) or not coefficients.isfinite().all():
        raise ValueError("invalid charge coefficients")
    free = torch.arange(7 * op.n // 2, len(model.theta), device=model.theta.device)
    slots = free[free != base.slot][:1] + 1
    v = model.vibration
    if not len(slots) or (v.products[0, :, 0] != 1).any():
        raise ValueError("one spare channel and the phonon vacuum are required")
    v.products[slots] = v.products[0].clone()
    v.characters[slots] = 1
    model.electronic = CompactCharge(base, op, slots, coefficients)
    return slots
