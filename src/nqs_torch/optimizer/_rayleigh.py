"""Dense real Rayleigh optimization from wavefunction and tangent actions."""

from dataclasses import dataclass
from math import inf
from operator import index
from typing import Self

import torch

from nqs_torch.distributed import SampleParallel

from ._qgt import diagonal_shift


@dataclass(frozen=True)
class RayleighMatrices:
    """Projected Hamiltonian and metric with the state in column zero."""

    hamiltonian: torch.Tensor
    metric: torch.Tensor

    @classmethod
    @torch.no_grad()
    def from_actions(
        cls,
        basis: torch.Tensor,
        applied: torch.Tensor,
        *,
        parallel: SampleParallel = SampleParallel(),
        memory_budget_bytes: int = 1 << 28,
    ) -> Self:
        """Pass [psi, dpsi] and H applied columnwise, with identical row scaling.

        For Born samples use sqrt(weight) times [1,O] and [E_loc, H dpsi / psi].
        All ranks must use the same number of columns, dtype, scale and budget.
        The cap covers dense projection workspace, excluding inputs and solver.
        """
        n = basis.shape[1] if basis.ndim == 2 else 0
        invalid = (
            n < 2
            or basis.shape != applied.shape
            or basis.device != applied.device
            or basis.dtype != torch.float64
            or applied.dtype != basis.dtype
        )
        over = 8 * (4 * n * n + 2 * n) > index(memory_budget_bytes)
        hi, lo, bad, excess = parallel.max_(
            basis.new_tensor([n, -n, invalid, over], dtype=torch.int64)
        ).tolist()
        if bad or hi != -lo:
            raise ValueError("expected matching FP64 matrices with state and tangent columns")
        if excess:
            raise MemoryError("dense Rayleigh projection exceeds memory budget")
        s = parallel.sum_(basis.T @ basis)
        h = parallel.sum_(basis.T @ applied)
        if not ((s[0, 0] > 0) & s.isfinite().all() & h.isfinite().all()):
            raise ValueError("expected finite projections and a nonzero global norm")
        norm = s[0, 0].clone()
        s.div_(norm)
        h.div_(norm)
        # Project tangents off the state after globally reducing the moments.
        mean = s[0, 1:].clone()
        for mat in (s, h):
            mat[:, 1:].addr_(mat[:, 0].clone(), mean, alpha=-1)
            mat[1:].addr_(mean, mat[0].clone(), alpha=-1)
        return cls(h, s)

    def rgn(
        self, *, epsilon: float = 1.0, delta: float = 0.0, damping: float = 1e-4
    ) -> torch.Tensor:
        """Return a Rayleigh–Gauss–Newton direction for a subtractive update."""
        if epsilon != inf:
            diagonal_shift(epsilon)
        diagonal_shift(delta, allow_zero=True)
        diagonal_shift(damping)
        h = self.hamiltonian
        a = h[1:, 1:] + (1 / epsilon - h[0, 0]) * self.metric[1:, 1:]
        a.diagonal().add_(delta + (damping if epsilon == inf else damping / epsilon))
        direction = torch.linalg.solve(a, h[1:, 0])
        if not direction.isfinite().all():
            raise ArithmeticError("nonfinite RGN direction")
        return direction

    def linear_method(
        self, *, delta: float = 0.1, damping: float = 1e-8, xi: float = 0.5, roots: int = 10
    ) -> torch.Tensor:
        """Return a subtractive linear-method direction with Toulouse rescaling."""
        diagonal_shift(delta, allow_zero=True)
        diagonal_shift(damping)
        if not 0 <= xi <= 1 or index(roots) < 1:
            raise ValueError("expected xi in [0,1] and positive roots")
        h = self.hamiltonian.clone()
        h.diagonal()[1:].add_(delta)
        s = self.metric.clone()
        s.diagonal().add_(damping)
        c = torch.linalg.cholesky(s)
        a = torch.linalg.solve_triangular(c, h, upper=False)
        a = torch.linalg.solve_triangular(c.T, a, upper=True, left=False)
        # A finite MC sample need not yield a symmetric projected Hamiltonian.
        values, vectors = torch.linalg.eig(a)
        order = values.real.argsort()[:roots]
        coeff = torch.linalg.solve_triangular(c.T.to(vectors), vectors[:, order], upper=True)
        magnitude, best = coeff[0].abs().max(0)
        j = int(best) if magnitude > 0.9 else 0
        if coeff[0, j].abs() <= 1e-12:
            raise ArithmeticError("linear-method root has no reference component")
        v = (coeff[:, j] / coeff[0, j]).real
        residual = (h - values[order[j]].real * s) @ v
        if not (residual.norm() < 1e-4):
            raise ArithmeticError("linear-method root failed real residual check")
        q = v @ self.metric @ v
        return -v[1:] / (1 + (1 - xi) * q / (1 - xi + xi * (1 + q).sqrt()))
