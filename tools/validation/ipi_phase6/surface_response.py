"""Separable opposite-surface response probes on finite local oscillator grids.

Use the *same* unitary at each site on both surfaces. Only the lower local
operator is diagonal in this frame. Upper propagation is a positive-gap
proposal, never the inverse of the full coupled Hamiltonian.
"""

import numpy as np
import torch

from nqs_torch.models.vibronic import product_values


def _local_action(rows, products, images, active):
    """Return product values and the sum of all single-site replacements."""
    value = products.new_ones(len(rows), len(products))
    action = torch.zeros_like(value)
    for j in range(rows.shape[1]):
        if j == active:
            continue
        local = products[:, j].T[rows[:, j]]
        action = action * local + value * images[:, j].T[rows[:, j]]
        value = value * local
    return value, action


class SurfaceResponse:
    """One anchored response and its return to the starting surface.

    Coordinates x are occupation labels of local lower-surface eigenvectors.
    The active oscillator stays in its number basis. All finite levels of
    every passive oscillator enter the rotation and the reverse action.
    """

    def __init__(self, op, label, *, order=48, center=None):
        if (
            op.total is not None
            or op.slope.any()
            or int(op.parity.sum()) != 1
            or (op.omega <= 0).any()
        ):
            raise ValueError("expected independent local cutoffs and one flipping oscillator")
        self.active = a = int(op.parity.nonzero().item())
        m, levels = op.modes, op.levels
        if (
            order < 1
            or len(label) != m
            or min(label) < 0
            or max(label) >= levels
            or label[a] % 2 != 1
        ):
            raise ValueError("need a valid lower-surface source and positive quadrature order")
        local = op.local_matrices()
        self.label = torch.as_tensor(label, device=local.device, dtype=torch.long)
        values, rotation = torch.linalg.eigh(local)
        self.rotation = rotation[0].clone()
        self.rotation[a] = torch.eye(levels, device=local.device, dtype=local.dtype)
        self.diagonal = values[0]
        self.offset = op.offset
        self.energy = self.diag(self.label[None])[0]
        self.center = self.energy if center is None else self.energy.new_tensor(float(center))
        sep = op.offset[1] + values[1, :, 0].sum() - self.center
        if not (torch.isfinite(sep) and sep > 0):
            raise ValueError("the opposite-surface spectrum must lie strictly above the source")
        q = torch.diag(
            op.flip[a]
            * (torch.arange(1, levels, device=local.device, dtype=local.dtype) / 2).sqrt(),
            1,
        )
        self.flip = q + q.T
        # Gaussian integration in log(time), with both tails truncated.
        x, w = np.polynomial.legendre.leggauss(order)
        start = local.new_tensor(1.0e-9).log()
        stop = (28 / sep).log()
        time = (start + (stop - start) * (1 + local.new_tensor(x)) / 2).exp()
        weight = local.new_tensor(w) * time * (stop - start) / 2 * torch.exp(-time * sep)
        u = self.rotation.mT @ rotation[1]
        source = local.new_zeros((m, levels))
        source.scatter_(1, self.label[:, None], 1.0)
        source[a] = self.flip[:, self.label[a]]
        coeff = (u.mT @ source.unsqueeze(-1)).squeeze(-1)
        decay = torch.exp(-time[:, None, None] * (values[1] - values[1, :, :1]))
        propagated = (u @ (decay * coeff).unsqueeze(-1)).squeeze(-1)
        scales = propagated.norm(dim=-1)
        if not (scales > 0).all():
            raise ArithmeticError("unresolved local propagation")
        self.products = propagated / scales[:, :, None]
        self.mass = weight * scales.prod(dim=1)
        upper = self.rotation.mT @ local[1] @ self.rotation
        self.images = (upper @ self.products.unsqueeze(-1)).squeeze(-1)
        self.back = self.products.clone()
        self.back[:, a] = self.products[:, a] @ self.flip.T
        self.tol = (
            torch.finfo(local.dtype).eps
            * (m + 1)
            * (self.diagonal.abs().amax(1).sum() + self.offset.abs().max() + self.center.abs())
        )

    def diag(self, x):
        return self.offset[0] + self.diagonal.gather(1, x.T).sum(0)

    def _return(self, x, drive, protected):
        delta = self.diag(x) - self.center
        # Nearly coincident free products belong in the explicit signed solve.
        pole = (x == self.label).all(1) | (delta.abs() <= self.tol)
        if protected is not None:
            pole |= (x[:, None] == protected).all(2).any(1)
        return drive / torch.where(pole, torch.inf, delta)

    def returned(self, x, *, protected=None):
        """Project out protected sources and numerical poles before division."""
        return self._return(x, product_values(x, self.back) @ self.mass, protected)

    def columns(self, x, *, protected=None):
        """Source, positive-gap filter and signed return, plus H0 and V columns."""
        b, h0, down, up = self.split_action(x, protected=protected)
        return b, h0, down + up

    def split_action(self, x, *, protected=None):
        """Separate both ladder images to permit active-mode-dependent readouts."""
        a = self.active
        active = x[:, a]
        # The two ladder images have identical spectator occupations. Compute
        # that product only once, without division even when a factor vanishes.
        value, h = _local_action(x, self.products, self.images, a)
        value *= self.mass
        level = self.products[:, a].T[active]
        upper = (value * level).sum(1)
        hu = (self.offset[1] + self.diagonal[a, active]) * upper + ((h * self.mass) * level).sum(1)
        source = (x == self.label).all(1).to(value)
        back = (value * self.back[:, a].T[active]).sum(1)
        low = self._return(x, back, protected)
        b = torch.stack([source, upper, low], 1)
        h0 = torch.stack([self.energy * source, hu, self.diag(x) * low], 1)
        mask = x == self.label
        mask[:, a] = True
        images = []
        for shift in (-1, 1):
            y = x.clone()
            j = (active + shift).clamp(0, len(self.flip) - 1)
            y[:, a] = j
            drive = (value * self.back[:, a].T[j]).sum(1)
            # Clamped off-grid actions have zero diagonal ladder coefficient.
            vlow = self._return(y, drive, protected)
            hi = (value * self.products[:, a].T[j]).sum(1)
            src = mask.all(1) & (j == self.label[a])
            images.append(self.flip[active, j, None] * torch.stack([src, hi, vlow], 1))
        return b, h0, images[0], images[1]
