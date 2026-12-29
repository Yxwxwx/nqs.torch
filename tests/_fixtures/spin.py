"""Shared spin sectors and a small custom spatial backbone."""

import torch
from torch import nn

from nqs_torch.hilbert import Q, Space


def _sz(sites, electrons, ms2):
    return Space(
        [(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * sites,
        target=Q(electrons, ms2, 0),
    )


def _sector(space):
    return space.index.unrank(torch.arange(space.index.dimension))


class _Spatial(nn.Module):
    def __init__(self, sites, columns, complex_output=False):
        super().__init__()
        self.real = nn.Parameter(torch.randn(sites, columns, dtype=torch.float64))
        self.imag = nn.Parameter(torch.randn_like(self.real)) if complex_output else None

    def forward(self, x):
        values = self.real if self.imag is None else torch.complex(self.real, self.imag)
        return values * (1 + 0.1 * x[..., None])
