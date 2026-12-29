"""Observables on a finite list of configurations in the occupation basis."""

from collections.abc import Iterable
from operator import index
from typing import SupportsIndex

import torch

from nqs_torch.hilbert import Space


class ConfigurationDistribution:
    """A normalized pure state on distinct configurations, zero elsewhere.

    Use a complete vector, including all ranks. Entropies use natural logs.
    Bipartitions refer to tensor factors in the supplied site basis.
    """

    def __init__(
        self,
        space: Space,
        configurations: torch.Tensor,
        amplitudes: torch.Tensor,
        *,
        memory_budget_bytes: SupportsIndex = 1 << 28,
    ) -> None:
        self.budget: int = index(memory_budget_bytes)
        x = space.check(configurations)
        if not len(x) or amplitudes.shape != (len(x),):
            raise ValueError("expected a nonempty amplitude vector matching the rows")
        self.workspace: int = self.budget - len(x) * (64 * x.size(1) + 192)
        if self.workspace < 0:
            raise MemoryError("configuration table exceeds memory budget")
        if len(torch.unique(x, dim=0)) != len(x):
            raise ValueError("configuration rows must be distinct")
        f = amplitudes.detach().to(device=x.device, dtype=torch.complex128)
        scale = f.abs().max()
        if not torch.isfinite(scale) or not scale:
            raise ValueError("amplitudes must have finite nonzero norm")
        self.space: Space = space
        self.rows: torch.Tensor = x.clone()
        self.amplitudes: torch.Tensor = f / scale
        self.amplitudes /= self.amplitudes.norm()
        self.probabilities: torch.Tensor = self.amplitudes.abs().square()

    @property
    def ipr(self) -> torch.Tensor:
        """Inverse participation ratio in the supplied basis."""
        return self.probabilities.square().sum()

    @property
    def entropy(self) -> torch.Tensor:
        """Shannon entropy, with zero probability contributing zero."""
        return torch.special.entr(self.probabilities).sum()

    def occupations(self) -> torch.Tensor:
        """Mean occupation per mode, alpha then beta within each spatial orbital."""
        bits, _, _ = self.space.fermion_layout
        if bits not in (1, 2):
            raise ValueError("occupations require a canonical fermion layout")
        x = self.rows if bits == 1 else torch.stack((self.rows & 1, self.rows >> 1), -1).flatten(1)
        return self.probabilities @ x.double()

    def renyi2(self, sites: Iterable[SupportsIndex]) -> torch.Tensor:
        """Second Rényi entropy from the smaller reduced density matrix."""
        ids = tuple(map(index, sites))
        n = self.rows.size(1)
        if len(set(ids)) != len(ids) or any(i < 0 or i >= n for i in ids):
            raise ValueError("expected distinct site indices in range")
        if not ids or len(ids) == n:
            return self.probabilities.new_zeros(())
        other = [i for i in range(n) if i not in ids]
        a, i = torch.unique(self.rows[:, ids], dim=0, return_inverse=True)
        b, j = torch.unique(self.rows[:, other], dim=0, return_inverse=True)
        if len(a) > len(b):
            a, b, i, j = b, a, j, i
        if 16 * len(a) * (len(b) + 2 * len(a)) > self.workspace:
            raise MemoryError("Rényi coefficient matrix exceeds memory budget")
        matrix = self.amplitudes.new_zeros((len(a), len(b)))
        matrix[i, j] = self.amplitudes
        rho = matrix @ matrix.mH
        return -torch.linalg.vector_norm(rho).square().log()
