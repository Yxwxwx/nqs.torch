"""Ordinary external modules for precision policy checks."""

import torch
from torch import nn

from nqs_torch.precision import PrecisionPolicy


def fp32_policy():
    return PrecisionPolicy.mixed(forward_dtype=torch.float32, on_unsupported="error")


class External(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, 3, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(3, 3, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(3, 1, dtype=torch.float64),
        )
        self.layers[2].weight = self.layers[0].weight
        self.layers[0].bias.requires_grad_(False)

    def forward(self, x):
        return self.layers(2 * x.to(torch.float64) - 1).squeeze(-1)
