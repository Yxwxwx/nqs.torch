"""Shared multi-state test Hamiltonian, wavefunctions and failure injection."""

from __future__ import annotations

from collections.abc import Callable
from typing import overload

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver


def _make_hubbard_3orb():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    h1 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    g2 = np.zeros((3,) * 4)
    i = np.arange(3)
    g2[i, i, i, i] = 2.0
    return driver.get_qc_hamiltonian(h1e=h1, g2e=g2)


class _SharedMultiHead(nn.Module):
    """Ordinary PyTorch module with a shared trunk and K complex heads."""

    def __init__(self, space, n_states, hidden=12, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.space = space
        self.n_states = n_states
        n_sites = len(space.dims)
        d_loc = max(space.dims)
        self.d_loc = d_loc
        self.trunk = nn.Sequential(
            nn.Linear(n_sites * d_loc, hidden, dtype=torch.float64),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden, 2 * n_states, dtype=torch.float64)

    def forward(self, x):
        feat = torch.nn.functional.one_hot(x, self.d_loc).to(torch.float64).flatten(1)
        out = self.head(self.trunk(feat)).reshape(len(x), self.n_states, 2)
        return torch.complex(out[..., 0], out[..., 1])


class _PlainCorrelator(nn.Module):
    """Ordinary nn.Module correlator returning complex log amplitudes [B]."""

    def __init__(self, n_sites=3, d_loc=4, hidden=8, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.d_loc = d_loc
        self.net = nn.Sequential(
            nn.Linear(n_sites * d_loc, hidden, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(hidden, 2, dtype=torch.float64),
        )

    def forward(self, x):
        feat = torch.nn.functional.one_hot(x, self.d_loc).to(torch.float64).flatten(1)
        la, ph = self.net(feat).unbind(-1)
        return torch.complex(la, ph)


class _FaultOptimizer(torch.optim.Optimizer):
    """Partially mutate a parameter and optimizer state to test atomic rollback."""

    def __init__(self, params, *, mode="raise", fail=True):
        super().__init__(params, defaults={})
        self.mode = mode
        self.fail = fail
        self.calls = 0

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None if closure is None else closure()
        self.calls += 1
        with torch.no_grad():
            p = self.param_groups[0]["params"][0]
            self.state[p]["probe"] = torch.ones_like(p)
            p.add_(1.0)
            if self.fail and self.mode == "raise":
                raise RuntimeError("injected failure after partial update")
            if self.fail and self.mode == "nonfinite":
                p.fill_(float("inf"))
        return loss
