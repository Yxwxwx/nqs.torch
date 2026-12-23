"""Optional nonlinear layer on a fixed separable support."""

import torch
from torch import nn


class FactorMix(nn.Module):
    """Replace electronic coefficients while preserving the vibration span.

    Each column pair maps factors to one horizontal candidate. The other
    factor bank is untouched. The scalar hidden feature must be invariant
    under any requested symmetry. Zero initialization preserves exact nodes.
    """

    def __init__(self, left, right):
        super().__init__()
        if (
            left.ndim != 2
            or left.shape != right.shape
            or left.dtype != right.dtype
            or left.device != right.device
            or not torch.isfinite(left).all()
            or not torch.isfinite(right).all()
        ):
            raise ValueError("inconsistent factor maps")
        self.register_buffer("left", left.detach().clone())
        self.register_buffer("right", right.detach().clone())
        self.theta = nn.Parameter(left.real.new_zeros(left.shape[1]))

    def forward(self, values, hidden):
        if hidden.shape != (len(values), 1):
            raise ValueError("expected one invariant feature per row")
        c = self.theta * (1 + 0.1 * hidden * self.theta.tanh())
        return values + ((values @ self.left) * c) @ self.right.T
