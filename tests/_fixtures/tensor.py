"""Finite spin spaces, orbital actions and projected wavefunctions."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver


class _TableWavefunction(nn.Module):
    """Exact table-backed wavefunction supporting complex/real amplitudes and autograd."""

    def __init__(self, space, values: torch.Tensor) -> None:
        super().__init__()
        self.space = space
        self.values = nn.Parameter(values.clone())

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        rk = self.space.index.rank(x)
        ls = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return self.values[rk] * torch.exp(-ls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude(x)
        mag = amp.abs()
        nz = mag > 0
        la = torch.where(
            nz, torch.where(nz, mag, torch.ones_like(mag)).log(), torch.full_like(mag, -torch.inf)
        )
        if amp.is_complex():
            ph = torch.where(nz, amp.angle(), torch.zeros_like(mag))
        else:
            ph = torch.where(nz & (amp < 0), torch.full_like(mag, torch.pi), torch.zeros_like(mag))
        return torch.complex(la, ph)


def _build_sgf_space(n_sites: int, n_elec: int):
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi")
    Q = drv.Q
    drv.initialize_system(n_sites=n_sites, target=Q(n_elec))
    basis = [(Q(0), 1), (Q(1), 1)]
    c = np.array([[0.0, 0.0], [1.0, 0.0]])
    ops = {"": np.eye(2), "c": c, "d": c.T, "n": np.diag([0.0, 1.0])}
    drv.ghamil = drv.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)
    bonds = np.array([[i, (i + 1) % n_sites] for i in range(n_sites)], dtype=np.int64)
    directed = np.concatenate((bonds, bonds[:, ::-1]))
    terms = drv.expr_builder()
    terms.add_term("cd", directed, -1.0)
    H = drv.get_hamiltonian(terms.finalize(fermionic_ops="cd"))
    return H, H.space


def _c4_perms():
    s = torch.arange(4, dtype=torch.int64)
    return (s[:, None] + s[None, :]) % 4
