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
    effective_rank: int | None = None
    condition_number: float | None = None
    eigenvalues: torch.Tensor | None = None
    eigenvectors: torch.Tensor | None = None
    retained_fraction: float | None = None


def relative_residual_tensor(apply, x, rhs):
    """Compute relative linear residual as a 0-D tensor without host synchronization."""
    norm = rhs.norm()
    return (apply(x) - rhs).norm() / torch.where(norm == 0, 1, norm)


def relative_residual(apply, x, rhs):
    return float(relative_residual_tensor(apply, x, rhs).item())


def positive_definite(matrix, rhs):
    """Solve a regularized FP64 real system using PyTorch Cholesky."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    if info != 0:
        raise NumericalSolverError(f"QGT factorization failed at pivot {info.item()}")
    return torch.cholesky_solve(rhs[:, None], factor)[:, 0]


def spectral_solve(
    matrix,
    rhs,
    *,
    hard_cutoff=0.0,
    smooth_cutoff=0.0,
    snr_filter=None,
    psd_tolerance=1e-8,
    return_spectrum=False,
):
    """Rank-aware symmetric eigensolve with hard/smooth 6th-order and optional SNR filtering.

    ``hard_cutoff`` and ``smooth_cutoff`` act relative to the largest eigenvalue
    ``mu_max`` of the symmetric positive semidefinite matrix:
    ``f_k = 1 / (1 + (smooth_cutoff * mu_max / mu_k)**6)`` for ``mu_k > hard_cutoff * mu_max``.
    """
    if not (isfinite(hard_cutoff) and hard_cutoff >= 0):
        raise ValueError("hard_cutoff must be finite and nonnegative")
    if not (isfinite(smooth_cutoff) and smooth_cutoff >= 0):
        raise ValueError("smooth_cutoff must be finite and nonnegative")
    symmetric = 0.5 * (matrix + matrix.T)
    if not torch.isfinite(symmetric).all() or not torch.isfinite(rhs).all():
        raise NumericalSolverError("metric or RHS contains nonfinite values")
    if len(rhs) == 0:
        return SolveResult(rhs.clone(), 0.0, 1, effective_rank=0, condition_number=1.0)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    mu_max = float(eigenvalues[-1].item())
    mu_min = float(eigenvalues[0].item())
    scale = max(1.0, abs(mu_max))
    if mu_min < -psd_tolerance * scale:
        raise NumericalSolverError(
            f"metric is significantly non-PSD (min eigenvalue {mu_min:.3e}, max {mu_max:.3e})"
        )
    if mu_max <= 0.0:
        direction = torch.zeros_like(rhs)
        res = relative_residual(symmetric.mv, direction, rhs)
        return SolveResult(
            direction,
            res,
            1,
            effective_rank=0,
            condition_number=float("inf"),
            eigenvalues=eigenvalues if return_spectrum else None,
            eigenvectors=eigenvectors if return_spectrum else None,
            retained_fraction=0.0,
        )
    threshold = max(hard_cutoff * mu_max, 0.0)
    active = eigenvalues > threshold
    projected = eigenvectors.T @ rhs
    weights = torch.zeros_like(eigenvalues)
    if active.any():
        mu_active = eigenvalues[active]
        mode_filter = torch.ones_like(mu_active)
        if smooth_cutoff > 0.0:
            ratio = (smooth_cutoff * mu_max) / mu_active
            mode_filter = 1.0 / (1.0 + ratio.pow(6))
        if snr_filter is not None:
            snr_weights = snr_filter(eigenvectors, eigenvalues, active)
            mode_filter = mode_filter * snr_weights[active]
        weights[active] = mode_filter / mu_active
        effective_rank = int(active.sum().item())
        retained_fraction = float(mode_filter.sum().item()) / float(len(eigenvalues))
        mu_low = float(mu_active[0].item())
        condition_number = mu_max / mu_low if mu_low > 0 else float("inf")
    else:
        effective_rank = 0
        retained_fraction = 0.0
        condition_number = float("inf")
    direction = eigenvectors @ (weights * projected)
    if not torch.isfinite(direction).all():
        raise NumericalSolverError("spectral solve produced nonfinite direction")
    res = relative_residual(symmetric.mv, direction, rhs)
    return SolveResult(
        direction,
        res,
        1,
        effective_rank=effective_rank,
        condition_number=condition_number,
        eigenvalues=eigenvalues if return_spectrum else None,
        eigenvectors=eigenvectors if return_spectrum else None,
        retained_fraction=retained_fraction,
    )


def conjugate_gradient(
    apply,
    rhs,
    *,
    tolerance=1e-6,
    max_steps=100,
    precondition=None,
    accept_residual=None,
    reuse_workspace=False,
    initial_guess=None,
):
    """Solve a real SPD operator using linear storage in the parameter count."""
    if not 0 < tolerance < 1 or max_steps < 1:
        raise ValueError("CG tolerance must be in (0,1) and max_steps positive")
    rhs_square = rhs.dot(rhs)
    if rhs_square == 0:
        return SolveResult(torch.zeros_like(rhs), 0.0, 0)
    norm = rhs_square.sqrt()
    limit = rhs_square * tolerance**2

    use_guess = (
        initial_guess is not None
        and isinstance(initial_guess, torch.Tensor)
        and initial_guess.shape == rhs.shape
        and initial_guess.device == rhs.device
        and initial_guess.dtype == rhs.dtype
        and bool(torch.isfinite(initial_guess).all())
    )
    if use_guess:
        x = initial_guess.detach().clone()
        residual = rhs - apply(x)
        square = residual.dot(residual)
        if not bool(torch.isfinite(square)) or square > rhs_square:
            x.zero_()
            residual = rhs.clone()
            square = rhs_square
        elif square <= limit:
            true = (residual.norm() / norm).item()
            if true <= tolerance and (accept_residual is None or accept_residual(residual)):
                return SolveResult(x, true, 0)
    else:
        x = torch.zeros_like(rhs)
        residual = rhs.clone()
        square = rhs_square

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
