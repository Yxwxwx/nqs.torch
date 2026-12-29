"""Small autoregressive and determinant model fixtures."""

import torch
from torch import nn

from nqs_torch.hamiltonian import HamiltonianDriver
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import SpinAdaptedTransformer


def spin_space(n):
    return Space([(Q(), Q())] * n)


class Table(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.logits = nn.Parameter(
            torch.arange((dim + 1) * dim, dtype=torch.float64).reshape(dim + 1, dim).sin()
        )

    def forward(self, tokens):
        return self.logits[tokens]


class Phase(nn.Module):
    def forward(self, x):
        return 0.31 * x.double().sum(1)


def _sgf(sites, electrons):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    q = driver.Q
    return Space([(q(0), q(1))] * sites, target=q(electrons))


def orbitals(length, n, m, *, pg=None):
    sites = [(Q(), Q(1, 1, i % 2), Q(1, -1, i % 2), Q(2, 0, 0)) for i in range(length)]
    sector = {0: n, 1: m}
    if pg is not None:
        sector[2] = pg
    return Space(sites, sector)


def spin_model(space, spin=0, **kwargs):
    return SpinAdaptedTransformer(space, two_s=spin, d_model=8, n_layers=1, tail_hidden=8, **kwargs)
