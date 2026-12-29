"""Linear solvers with explicit true residual checks."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from nqs_torch._dispatch import use_triangular_solve
from nqs_torch._precision.failure import NumericalSolverError

type _Matvec = Callable[[Tensor], Tensor]
type _SNRFilter = Callable[[Tensor, Tensor, Tensor], Tensor]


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
    estimated_primal_residual: float | None = None
    independently_recomputed_residual: float | None = None
    residual_check_reason: str | None = None


def relative_residual_tensor(apply: _Matvec, x: Tensor, rhs: Tensor) -> Tensor:
    """Compute relative linear residual as a 0-D tensor without host synchronization."""
    return relative_norm(apply(x) - rhs, rhs)


def relative_norm(error: Tensor, rhs: Tensor) -> Tensor:
    """Divide before squaring to preserve tiny nonzero forces."""
    if not rhs.numel():
        return error.norm()
    peak = rhs.abs().amax()
    scale = torch.where(peak == 0, 1, peak)
    norm = (rhs / scale).norm()
    return (error / scale).norm() / torch.where(peak == 0, 1, norm)


def relative_residual(apply: _Matvec, x: Tensor, rhs: Tensor) -> float:
    """Return the measured relative residual as a host scalar."""
    return float(relative_residual_tensor(apply, x, rhs).item())


def positive_definite(matrix: Tensor, rhs: Tensor) -> Tensor:
    """Solve a regularized FP64 real system using PyTorch Cholesky."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    if info != 0:
        peak = matrix.diagonal().detach().abs().amax().cpu()
        detail = "nonfinite Gram diagonal"
        if peak.isfinite():
            spacing = torch.nextafter(peak, torch.full_like(peak, torch.inf)) - peak
            detail = f"largest diagonal magnitude {peak.item():.3e}, spacing {spacing.item():.3e}"
        raise NumericalSolverError(f"QGT factorization failed at pivot {info.item()} ({detail})")
    return _solve_factor(factor, rhs)


def _solve_factor(factor, rhs):
    if use_triangular_solve(factor, rhs):
        y = torch.linalg.solve_triangular(factor, rhs[:, None], upper=False)
        return torch.linalg.solve_triangular(factor.T, y, upper=True)[:, 0]
    return torch.cholesky_solve(rhs[:, None], factor)[:, 0]


def spectral_solve(
    matrix: Tensor,
    rhs: Tensor,
    *,
    hard_cutoff: float = 0.0,
    smooth_cutoff: float = 0.0,
    snr_filter: _SNRFilter | None = None,
    psd_tolerance: float = 1e-8,
    return_spectrum: bool = False,
) -> SolveResult:
    """Rank-aware symmetric eigensolve with hard/smooth 6th-order and optional SNR filtering.

    ``hard_cutoff`` and ``smooth_cutoff`` act relative to the largest eigenvalue
    ``mu_max`` of the symmetric positive semidefinite matrix:
    ``f_k = 1 / (1 + (smooth_cutoff * mu_max / mu_k)**6)`` for ``mu_k > hard_cutoff * mu_max``.
    """
    if not (isfinite(hard_cutoff) and hard_cutoff >= 0):
        raise ValueError("hard_cutoff must be finite and nonnegative")
    if not (isfinite(smooth_cutoff) and smooth_cutoff >= 0):
        raise ValueError("smooth_cutoff must be finite and nonnegative")
    if not (isfinite(psd_tolerance) and psd_tolerance >= 0):
        raise ValueError("psd_tolerance must be finite and nonnegative")
    if rhs.ndim != 1 or matrix.shape != (len(rhs), len(rhs)):
        raise ValueError("spectral solve requires a square matrix and one RHS vector")
    symmetric = matrix * 0.5 + matrix.T * 0.5
    if not torch.isfinite(symmetric).all() or not torch.isfinite(rhs).all():
        raise NumericalSolverError("metric or RHS contains nonfinite values")
    if len(rhs) == 0:
        return SolveResult(rhs.clone(), 0.0, 1, effective_rank=0, condition_number=1.0)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    mu_min, mu_max = torch.stack((eigenvalues[0], eigenvalues[-1])).tolist()
    scale = max(abs(mu_min), abs(mu_max))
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
    coefficients = torch.zeros_like(eigenvalues)
    if active.any():
        mu_active = eigenvalues[active]
        mode_filter = torch.ones_like(mu_active)
        if smooth_cutoff > 0.0:
            ratio = (smooth_cutoff * mu_max) / mu_active
            mode_filter = 1.0 / (1.0 + ratio.pow(6))
        if snr_filter is not None:
            snr_weights = snr_filter(eigenvectors, eigenvalues, active)
            mode_filter = mode_filter * snr_weights[active]
        # Keep the representable quotient even when 1 / mu would overflow.
        coefficients[active] = (mode_filter * projected[active]) / mu_active
        effective_rank = int(active.sum().item())
        retained_fraction = float(mode_filter.sum().item()) / float(len(eigenvalues))
        mu_low = float(mu_active[0].item())
        condition_number = mu_max / mu_low if mu_low > 0 else float("inf")
    else:
        effective_rank = 0
        retained_fraction = 0.0
        condition_number = float("inf")
    direction = eigenvectors @ coefficients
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


def _extreme_square(value, dtype):
    limits = torch.finfo(dtype)
    return not limits.tiny**0.5 <= value <= limits.max**0.5


def _rescaled_cg(
    solve, apply, rhs, *, tolerance, accept_residual, initial_guess, dot=torch.dot, **kwargs
):
    """Normalize only extreme RHS vectors, including the units of solver callbacks."""
    peak = rhs.abs().amax() if rhs.numel() else rhs.new_zeros(())
    if dot is not torch.dot:
        # With only a sum reduction available, the sum of local peaks gives
        # every shard the same scale, including ranks with no local entries.
        one = rhs.new_ones(1)
        peak = dot(peak.reshape(1), one)
    if not peak.isfinite():
        raise NumericalSolverError("CG right-hand side scale must be finite")
    if peak == 0:
        return SolveResult(torch.zeros_like(rhs), 0.0, 0)
    if isinstance(initial_guess, torch.Tensor) and initial_guess.device == rhs.device:
        initial_guess = initial_guess / peak
    normalized = rhs / peak
    scaled = solve(
        apply,
        normalized,
        tolerance=tolerance,
        accept_residual=None if accept_residual is None else lambda r: accept_residual(r * peak),
        initial_guess=initial_guess,
        **kwargs,
    )
    result = scaled.direction * peak
    error = rhs - apply(result)
    relative = error / peak
    actual = float((dot(relative, relative) / dot(normalized, normalized)).sqrt())
    if not actual <= tolerance or (accept_residual is not None and not accept_residual(error)):
        raise NumericalSolverError(f"CG failed after rescaling (residual {actual:.3e})")
    return SolveResult(result, actual, scaled.iterations)


def conjugate_gradient(
    apply: _Matvec,
    rhs: Tensor,
    *,
    tolerance: float = 1e-6,
    max_steps: int = 100,
    precondition: _Matvec | None = None,
    precondition_out: Callable[[Tensor, Tensor], Tensor] | None = None,
    accept_residual: Callable[[Tensor], bool | Tensor] | None = None,
    reuse_workspace: bool = False,
    check_every: int = 1,
    initial_guess: Tensor | None = None,
) -> SolveResult:
    """Solve a real SPD operator using linear storage in the parameter count."""
    if not 0 < tolerance < 1 or max_steps < 1:
        raise ValueError("CG tolerance must be in (0,1) and max_steps positive")
    if check_every < 1:
        raise ValueError("check_every must be positive")
    rhs_square = rhs.dot(rhs)
    if _extreme_square(float(rhs_square), rhs.dtype):
        return _rescaled_cg(
            conjugate_gradient,
            apply,
            rhs,
            tolerance=tolerance,
            max_steps=max_steps,
            precondition=precondition,
            precondition_out=precondition_out,
            accept_residual=accept_residual,
            reuse_workspace=reuse_workspace,
            check_every=check_every,
            initial_guess=initial_guess,
        )
    norm = rhs_square.sqrt()
    limit = rhs_square * tolerance**2

    if (
        isinstance(initial_guess, torch.Tensor)
        and initial_guess.shape == rhs.shape
        and initial_guess.device == rhs.device
        and initial_guess.dtype == rhs.dtype
        and bool(torch.isfinite(initial_guess).all())
    ):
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

    has_precond = precondition_out is not None or precondition is not None
    precond_buf = (
        torch.empty_like(rhs)
        if precondition_out is not None or (has_precond and (reuse_workspace or check_every > 1))
        else None
    )

    def _precond(r_vec):
        if precondition_out is not None:
            assert precond_buf is not None
            return precondition_out(r_vec, precond_buf)
        if precondition is not None:
            out = precondition(r_vec)
            if precond_buf is not None:
                precond_buf.copy_(out)
                return precond_buf
            return out
        return r_vec

    if not has_precond:
        search = residual.clone()
        product = square
    else:
        search = _precond(residual).clone()
        product = residual.dot(search)

    if check_every == 1:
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
                    if not has_precond:
                        search = residual.clone()
                        product = residual.dot(search)
                    else:
                        search = _precond(residual).clone()
                        product = residual.dot(search)
                    continue
            preconditioned = _precond(residual)
            next_product = updated if not has_precond else residual.dot(preconditioned)
            if reuse_workspace:
                search.mul_(next_product / product).add_(preconditioned)
            else:
                search = preconditioned + (next_product / product) * search
            product = next_product
    else:
        # Clean unmasked GPU-resident block-checked recurrence: avoids per-iteration host
        # syncs and scalar-mask kernel overhead while preserving full CG conjugacy across
        # accept_residual checks. A lightweight x/r/p/product checkpoint protects against
        # exact-zero mid-block division on tiny or singular-RHS problems.
        x_snap = torch.empty_like(x)
        r_snap = torch.empty_like(residual)
        p_snap = torch.empty_like(search)
        step_idx = 0
        while step_idx < max_steps:
            block = min(check_every, max_steps - step_idx)
            x_snap.copy_(x)
            r_snap.copy_(residual)
            p_snap.copy_(search)
            prod_snap = product
            min_curv = None
            for _ in range(block):
                step_idx += 1
                value = apply(search)
                curvature = search.dot(value)
                min_curv = curvature if min_curv is None else torch.minimum(min_curv, curvature)
                step = product / curvature
                x.addcmul_(search, step)
                residual.addcmul_(value, -step)
                preconditioned = _precond(residual)
                next_product = (
                    residual.dot(residual) if not has_precond else residual.dot(preconditioned)
                )
                search.mul_(next_product / product).add_(preconditioned)
                product = next_product

            assert min_curv is not None
            updated = residual.dot(residual)
            mc_val, upd_val, prod_val, lim_val = torch.stack(
                (min_curv, updated, product, limit)
            ).tolist()
            if not (isfinite(mc_val) and mc_val > 0.0 and isfinite(upd_val) and isfinite(prod_val)):
                # Replay the current block one step at a time to distinguish exact-zero
                # convergence from genuine non-PD breakdown.
                x.copy_(x_snap)
                residual.copy_(r_snap)
                search.copy_(p_snap)
                product = prod_snap
                step_idx -= block
                for _ in range(block):
                    step_idx += 1
                    value = apply(search)
                    curvature = search.dot(value)
                    cv = curvature.item()
                    if not isfinite(cv) or cv <= 0.0:
                        raise NumericalSolverError("QGT is non-finite or not positive definite")
                    step = product / curvature
                    x.addcmul_(search, step)
                    residual.addcmul_(value, -step)
                    upd = residual.dot(residual)
                    if upd <= limit:
                        actual = rhs - apply(x)
                        true = (actual.norm() / norm).item()
                        if isfinite(true) and true <= tolerance:
                            if accept_residual is None or accept_residual(actual):
                                return SolveResult(x, true, step_idx)
                        else:
                            residual.copy_(actual)
                            if not has_precond:
                                search.copy_(residual)
                                product = residual.dot(residual)
                            else:
                                search.copy_(_precond(residual))
                                product = residual.dot(search)
                            continue
                    preconditioned = _precond(residual)
                    next_product = upd if not has_precond else residual.dot(preconditioned)
                    search.mul_(next_product / product).add_(preconditioned)
                    product = next_product
                continue

            if upd_val <= lim_val:
                actual = rhs - apply(x)
                true = (actual.norm() / norm).item()
                if isfinite(true) and true <= tolerance:
                    if accept_residual is None or accept_residual(actual):
                        return SolveResult(x, true, step_idx)
                    # Dual tolerance met, primal check requests more steps: keep conjugacy!
                else:
                    # True residual drifted: replace residual and restart search direction.
                    residual.copy_(actual)
                    if not has_precond:
                        search.copy_(residual)
                        product = residual.dot(residual)
                    else:
                        search.copy_(_precond(residual))
                        product = residual.dot(search)

    actual = rhs - apply(x)
    true = (actual.norm() / norm).item()
    if (
        isfinite(true)
        and true <= tolerance
        and (accept_residual is None or accept_residual(actual))
    ):
        return SolveResult(x, true, max_steps)
    raise NumericalSolverError(
        f"CG did not converge after {max_steps} iterations (residual {true:.3e})"
    )


from ._lsmr import lsmr  # noqa: E402, F401
from ._pipelined import pipelined_conjugate_gradient  # noqa: E402, F401
