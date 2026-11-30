"""The weighted real-parameter quantum geometric tensor."""

from math import isfinite

import torch

from nqs_torch.distributed import SampleParallel

from .solver import SolveResult, positive_definite, relative_residual


def diagonal_shift(value):
    if not isfinite(value) or value <= 0:
        raise ValueError("diag_shift must be finite and positive")
    return value


class QGT:
    """Factored QGT from local log derivatives [B,P] and globally normalized weights."""

    def __init__(self, jacobian, weights, *, parallel=SampleParallel()):
        if (
            jacobian.ndim != 2
            or weights.shape != (len(jacobian),)
            or weights.dtype != torch.float64
            or weights.device != jacobian.device
        ):
            raise ValueError("QGT expects [B,P] derivatives and FP64 weights [B] on one device")
        if jacobian.dtype not in (torch.float64, torch.complex128):
            raise ValueError("QGT expects FP64 or complex128 log derivatives")
        self.parallel = parallel
        self.weights = weights
        self.n_parameters = jacobian.shape[1]
        mean = parallel.sum_((weights[:, None] * jacobian).sum(0))
        centered = (jacobian - mean) * weights.sqrt()[:, None]
        if centered.is_complex():
            self.design = torch.cat((centered.real, centered.imag))
            self.complex = True
        else:
            self.design = centered
            self.complex = False

    def matvec(self, vector, *, diag_shift=0.0):
        """Apply the global real covariance matrix and an optional diagonal shift."""
        X = self.design
        return self.parallel.sum_(X.T @ (X @ vector)) + diag_shift * vector

    def dense(self, *, memory_budget_bytes=1 << 28):
        """Materialize the symmetric P-by-P matrix within the requested budget."""
        if self.n_parameters**2 * 8 > memory_budget_bytes:
            raise MemoryError("dense QGT exceeds the parameter-space memory budget")
        return self.parallel.sum_(self.design.T @ self.design)

    def solve(self, gradient, *, diag_shift=1e-3, memory_budget_bytes=1 << 28):
        """Solve (S + λ I)d = gradient with a checked Cholesky factorization."""
        diag_shift = diagonal_shift(diag_shift)
        matrix = self.dense(memory_budget_bytes=memory_budget_bytes // 3)
        matrix.diagonal().add_(diag_shift)
        solution = positive_definite(matrix, gradient)
        return SolveResult(solution, relative_residual(lambda p: matrix @ p, solution, gradient), 1)

    def force(self, centered_energy):
        """Return the real parameter-space energy gradient for frozen local energies."""
        epsilon = self._epsilon(centered_energy)
        return self.parallel.sum_(self.design.T @ epsilon)

    def _epsilon(self, centered_energy):
        residual = 2 * self.weights.sqrt() * centered_energy
        if self.complex:
            imaginary = residual.imag if residual.is_complex() else torch.zeros_like(residual)
            return torch.cat((residual.real, imaginary))
        return residual.real
