"""LSMR using a row-sharded sample operator and a replicated ridge block."""

from math import isfinite, sqrt

import torch

from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.distributed import SampleParallel

from . import SolveResult, relative_norm


@torch.no_grad()
def lsmr(
    forward,
    adjoint,
    target,
    *,
    diag_shift,
    tolerance=1e-8,
    max_steps=100,
    initial_guess=None,
    parallel=SampleParallel(),
):
    """Fit X d ≈ y with a zero-centered penalty diag_shift * ||d||².

    forward(d) returns this rank's FP64 sample shard. adjoint(u) includes the
    global sum and returns a replicated FP64 vector. The regularization rows
    are represented once, independently of the number of ranks.
    """
    if not 0 < tolerance < 1 or max_steps < 1 or not isfinite(diag_shift) or diag_shift <= 0:
        raise ValueError("LSMR requires positive shift and max_steps, tolerance in (0,1)")
    if target.ndim != 1 or target.dtype != torch.float64:
        raise ValueError("LSMR requires a realified FP64 target vector")
    rhs = adjoint(target)
    if rhs.ndim != 1 or rhs.dtype != torch.float64:
        raise ValueError("LSMR requires an FP64 adjoint vector")
    if initial_guess is not None and (
        initial_guess.shape != rhs.shape
        or initial_guess.dtype != rhs.dtype
        or initial_guess.device != rhs.device
    ):
        raise ValueError("LSMR initial_guess must match the adjoint vector")
    if not rhs.any():
        return SolveResult(torch.zeros_like(rhs), 0.0, 0)
    ridge = sqrt(diag_shift)

    def normalize(rows, penalty):
        norm = (parallel.sum_(rows.dot(rows)) + penalty.dot(penalty)).sqrt()
        denom = torch.where(norm == 0, 1.0, norm)
        return rows / denom, penalty / denom, norm

    x = torch.zeros_like(rhs) if initial_guess is None else initial_guess.clone()
    # B=[X; sqrt(lambda) I]. Starting at x0 requires BOTH residual blocks.
    samples = target if initial_guess is None else target - forward(x)
    penalty = -ridge * x
    normal = rhs if initial_guess is None else adjoint(samples) + ridge * penalty
    if initial_guess is not None:
        start = float(relative_norm(normal, rhs))
        if start <= tolerance:
            return SolveResult(x, start, 0)
    u, r, beta = normalize(samples, penalty)
    v = normal / beta
    alpha = v.norm()
    v = v / alpha
    h = v.clone()
    auxiliary = torch.zeros_like(v)
    alpha_bar = alpha
    zeta_bar = alpha * beta
    rho = rho_bar = cosine = alpha.new_ones(())
    sine = alpha.new_zeros(())
    threshold = rhs.norm() * tolerance
    step, residual = 0, float("inf")
    for step in range(1, max_steps + 1):
        # Golub-Kahan bidiagonalization of B, with its identity block implicit.
        u, r, beta = normalize(forward(v) - alpha * u, ridge * v - alpha * r)
        v = adjoint(u) + ridge * r - beta * v
        alpha = v.norm()
        v = v / torch.where(alpha == 0, 1.0, alpha)
        # Triangularize the bidiagonal and then its transposed factor.
        previous = rho * rho_bar
        rho = torch.hypot(alpha_bar, beta)
        theta = beta * alpha / rho
        alpha_bar = alpha_bar * alpha / rho
        coupling = sine * rho
        diagonal = cosine * rho
        rho_bar = torch.hypot(diagonal, theta)
        cosine, sine = diagonal / rho_bar, theta / rho_bar
        zeta = cosine * zeta_bar
        zeta_bar = -sine * zeta_bar
        auxiliary = h - (coupling * rho / previous) * auxiliary
        x.add_(auxiliary * (zeta / (rho * rho_bar)))
        h = v - (theta / rho) * h
        # Never accept the recurrence estimate without testing the actual system.
        if step == max_steps or bool(zeta_bar.abs() <= threshold):
            error = adjoint(forward(x) - target) + diag_shift * x
            residual = float(relative_norm(error, rhs))
            if residual <= tolerance:
                return SolveResult(x, residual, step)
            if not isfinite(residual):
                break
    raise NumericalSolverError(f"LSMR failed after {step} iterations (residual {residual:.3e})")
