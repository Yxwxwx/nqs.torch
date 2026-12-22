"""Development test of a nonlinear cross term between two relaxed factors.

No Cartesian product is materialized. One electronic projection pilot is
frozen before training. The vibrational anchor projection uses local factors.
"""

import torch

from nqs_torch.models.vibronic import ProductChart, ProductVibronicNQS


class CrossState(ProductVibronicNQS):
    """Add one linked product with zero initial value and zero initial differential."""

    vib: torch.Tensor
    elec: torch.Tensor
    model_mask: torch.Tensor

    @torch.no_grad()
    def __init__(self, source, guide, count, seed):
        if source.linear or not source.anchor_tangent or not source.vibration.reflect:
            raise ValueError("need the nonlinear, inversion-projected product chart")
        device = source.theta.device
        super().__init__(
            source.electronic,
            source.vibration,
            source.n_electronic,
            len(source.theta) + 1,
            device=device,
            anchor_tangent=True,
        )
        self.theta.copy_(source.theta)
        bank = self.vibration.products
        characters = self.vibration.characters
        # For symmetry-adapted phonon products, <v0,Pv> = <Pv0,v>.
        # Use only the reflection-even electronic sectors. Inversion-odd
        # products have a zero anchor overlap independent of pilot noise.
        sign = 1 - 2 * (torch.arange(bank.shape[-1], device=device) % 2)
        v0 = bank[0]
        overlap = 0.5 * ((v0 * bank).sum(-1).prod(1) + (v0.flip(0) * sign * bank).sum(-1).prod(1))
        if not (overlap[0] > 0 and characters[0] == 1):
            raise ValueError("empty or incompatible anchor")
        rows = guide.draw(count, torch.Generator(device=device).manual_seed(seed))
        u = self.electronic(rows)[0]
        projection = (u[:, 0] * (-guide.log_prob(rows)).exp()) @ u
        if not (projection[0] > 0 and projection.isfinite().all()):
            raise ArithmeticError("invalid electronic anchor projection")
        self.register_buffer("vib", (overlap[1:] / overlap[0]) * (characters[1:] == 1))
        self.register_buffer("elec", (projection[1:] / projection[0]) * (characters[1:] == 1))
        self.register_buffer("model_mask", self.vib != 0)

    def _factors(self, rows, left, theta):
        f, d = super()._factors(rows, left, theta)
        if left:
            # L = sum_i theta_i <v0|v_i> (u_i - <u0|u_i> u0)
            centered = f[:, 1:] - f[:, :1] * self.elec
            col = centered @ (theta * self.vib)
            deriv = (centered + theta * d) * self.vib
        else:
            # R uses only profiles orthogonal to v0. L and R therefore
            # depend on disjoint coordinates, with one extra term per JVP.
            coeff = self.elec * (~self.model_mask)
            col = f[:, 1:] @ coeff
            deriv = d * coeff
        return torch.cat((f, col[:, None]), 1), torch.cat((d, deriv), 1)

    def chart(self, indices=None):
        if indices is None:
            indices = torch.arange(len(self.theta), device=self.theta.device)
        return CrossChart(self, self.theta.detach().clone(), indices)


class CrossChart(ProductChart):
    def __init__(self, model, theta, indices):
        super().__init__(model, theta, indices)
        self.mix = torch.cat(
            [self.mix, torch.eye(len(indices) + 1, device=theta.device, dtype=theta.dtype)], dim=0
        )

    def factor(self, x, left):
        v, d = self.model._factors(x, left, self.theta)
        a, b = v[:, self.indices + 1], d[:, self.indices]
        extra = torch.where(
            self.model.model_mask[self.indices] == left,
            d[:, len(self.theta) + self.indices],
            v[:, -1:],
        )
        aa, bb = (a, b) if left else (b, a)
        return torch.cat((v[:, :-1], aa, bb, v[:, -1:], extra), dim=1)
