"""Shared multi-state test Hamiltonian, wavefunctions and failure injection."""

from __future__ import annotations

from collections.abc import Callable
from typing import overload

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import SpinAdaptedTransformer, StateCollection


def _make_hubbard_3orb(*, hopping=-1.0, ecore=0.0):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    h1 = np.diag(np.full(2, hopping), 1)
    h1 += h1.T.copy()
    g2 = np.zeros((3,) * 4)
    i = np.arange(3)
    g2[i, i, i, i] = 2.0
    return driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)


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
            if self.fail and self.mode == "history":
                self.state[p]["history"] = [(torch.ones_like(p), p.new_tensor(float("nan")))]
        return loss


def ar_system(device="cpu"):
    torch.manual_seed(7)
    H = _make_hubbard_3orb(hopping=1.0, ecore=0.25)
    family = StateCollection(
        [
            SpinAdaptedTransformer(H.space, two_s=0, d_model=4, n_layers=1, tail_hidden=4)
            for _ in range(2)
        ]
    ).to(device)
    x = H.space.index.unrank(torch.arange(9, device=device))
    return H, family, x


class Head(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.table = nn.Parameter(torch.view_as_real(v).clone())

    def amplitude(self, x, *, log_scale=0.0):
        return (
            torch.view_as_complex(self.table)[x[:, 0]]
            * torch.as_tensor(-log_scale, device=x.device).exp()
        )

    def forward(self, x):
        return self.amplitude(x).log()


class Dense:
    def __init__(self, space, h):
        self.space, self.h, self.dtype = space, h, h.dtype

    def connections(self, x, *, execution="auto"):
        i = x[:, 0]
        ids = torch.arange(len(self.h), device=x.device)
        j = ids.expand(len(i), -1)[ids != i[:, None]].reshape(len(i), len(ids) - 1)
        return Connections(
            self.h[i, i],
            torch.arange(len(i) + 1, device=x.device) * (len(ids) - 1),
            j.reshape(-1, 1),
            self.h[i[:, None], j].flatten(),
        )


def fixture(device):
    space = Space([[Q(groups=())] * 4])
    gen = torch.Generator().manual_seed(4321)
    a = torch.randn(4, 4, generator=gen, dtype=torch.complex128).to(device)
    f = torch.randn(4, 2, generator=gen, dtype=torch.complex128).to(device)
    return space, a + a.mH, f
