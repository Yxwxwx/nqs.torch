"""Linear solvers with explicit true residual checks."""

from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import NumericalSolverError


@dataclass(frozen=True)
class SolveResult:
    """Flat real direction and the measured relative linear-system residual."""

    direction: torch.Tensor
    residual: float
    iterations: int


def relative_residual(apply, x, rhs):
    norm = rhs.norm()
    return ((apply(x) - rhs).norm() / norm).item() if norm else 0.0


def positive_definite(matrix, rhs):
    """Solve a regularized FP64 real system using PyTorch Cholesky."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    if info != 0:
        raise NumericalSolverError(f"QGT factorization failed at pivot {info.item()}")
    return torch.cholesky_solve(rhs[:, None], factor)[:, 0]


def conjugate_gradient(apply, rhs, *, tolerance=1e-6, max_steps=100):
    """Solve a real SPD operator using linear storage in the parameter count."""
    if not 0 < tolerance < 1 or max_steps < 1:
        raise ValueError("CG tolerance must be in (0,1) and max_steps positive")
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    search = residual.clone()
    square = residual.dot(residual)
    if square == 0:
        return SolveResult(x, 0.0, 0)
    limit = square * tolerance**2
    for i in range(1, max_steps + 1):
        value = apply(search)
        curvature = search.dot(value)
        if not torch.isfinite(curvature) or curvature <= 0:
            raise NumericalSolverError("QGT is non-finite or not positive definite")
        step = square / curvature
        x.add_(step * search)
        residual.sub_(step * value)
        updated = residual.dot(residual)
        if updated <= limit:
            true = relative_residual(apply, x, rhs)
            if true <= tolerance:
                return SolveResult(x, true, i)
            residual = rhs - apply(x)
            search = residual.clone()
            square = residual.dot(residual)
        else:
            search = residual + (updated / square) * search
            square = updated
    true = relative_residual(apply, x, rhs)
    if true <= tolerance:
        return SolveResult(x, true, max_steps)
    raise NumericalSolverError(
        f"CG did not converge after {max_steps} iterations (residual {true:.3e})"
    )
