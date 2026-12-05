"""Linear solvers with explicit true residual checks."""

from dataclasses import dataclass
from math import isfinite

import torch

from nqs_torch._precision.failure import NumericalSolverError


@dataclass(frozen=True)
class SolveResult:
    """Flat real direction and the measured relative linear-system residual."""

    direction: torch.Tensor
    residual: float
    iterations: int
    dual_residual: float | None = None


def relative_residual(apply, x, rhs):
    norm = rhs.norm()
    return ((apply(x) - rhs).norm() / torch.where(norm == 0, 1, norm)).item()


def positive_definite(matrix, rhs):
    """Solve a regularized FP64 real system using PyTorch Cholesky."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    if info != 0:
        raise NumericalSolverError(f"QGT factorization failed at pivot {info.item()}")
    return torch.cholesky_solve(rhs[:, None], factor)[:, 0]


def conjugate_gradient(
    apply,
    rhs,
    *,
    tolerance=1e-6,
    max_steps=100,
    precondition=None,
    accept_residual=None,
    reuse_workspace=False,
):
    """Solve a real SPD operator using linear storage in the parameter count."""
    if not 0 < tolerance < 1 or max_steps < 1:
        raise ValueError("CG tolerance must be in (0,1) and max_steps positive")
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    square = residual.dot(residual)
    if square == 0:
        return SolveResult(x, 0.0, 0)
    norm = square.sqrt()
    limit = square * tolerance**2
    search = residual.clone() if precondition is None else precondition(residual)
    if reuse_workspace and precondition is not None:
        search = search.clone()
    product = square if precondition is None else residual.dot(search)
    for i in range(1, max_steps + 1):
        value = apply(search)
        curvature = search.dot(value)
        curvature_value = curvature.item()
        if not isfinite(curvature_value) or curvature_value <= 0:
            raise NumericalSolverError("QGT is non-finite or not positive definite")
        step = product / curvature
        if reuse_workspace:
            x.addcmul_(search, step)
            residual.addcmul_(value, -step)
        else:
            x.add_(step * search)
            residual.sub_(step * value)
        updated = residual.dot(residual)
        if updated <= limit:
            actual = rhs - apply(x)
            true = (actual.norm() / norm).item()
            if true <= tolerance:
                if accept_residual is None or accept_residual(actual):
                    return SolveResult(x, true, i)
            else:
                residual = actual
                search = residual.clone() if precondition is None else precondition(residual)
                if reuse_workspace and precondition is not None:
                    search = search.clone()
                product = residual.dot(search)
                continue
        preconditioned = residual if precondition is None else precondition(residual)
        next_product = updated if precondition is None else residual.dot(preconditioned)
        if reuse_workspace:
            search.mul_(next_product / product).add_(preconditioned)
        else:
            search = preconditioned + (next_product / product) * search
        product = next_product
    actual = rhs - apply(x)
    true = (actual.norm() / norm).item()
    if true <= tolerance and (accept_residual is None or accept_residual(actual)):
        return SolveResult(x, true, max_steps)
    raise NumericalSolverError(
        f"CG did not converge after {max_steps} iterations (residual {true:.3e})"
    )
