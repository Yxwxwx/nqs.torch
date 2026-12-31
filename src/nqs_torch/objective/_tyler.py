"""Opt-in conditioning diagnostics on the tangent space of Tyler shapes."""

from math import isfinite

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.stats._sampling import _configuration_masses


def row_statistics(x, mass, parallel) -> dict[str, int | float | str | None]:
    # Every complete tuple contains K distinct rows. Its weight contributes
    # once to each inclusion rate, without any leverage reweighting.
    inclusion = _configuration_masses(x, mass, parallel)
    return dict(
        marginal_unique_rows=len(inclusion),
        marginal_max_inclusion=float(inclusion.max()),
        marginal_effective_rows=float(inclusion.sum().square() / inclusion.square().sum()),
    )


def _limits(spectrum, method):
    low, high = float(spectrum[0]), float(spectrum[-1])
    condition = high / low if low > 0 else None
    return dict(
        marginal_tyler_curvature=low,
        marginal_tyler_condition=condition if condition and isfinite(condition) else None,
        marginal_tyler_method=method,
    )


def newton_statistics(h, k):
    """Eigenvalues of the unregularized Hessian, dropping its scalar null mode."""
    if k == 1:
        return dict(
            marginal_tyler_curvature=None,
            marginal_tyler_condition=None,
            marginal_tyler_method="scalar",
        )
    if not h.is_complex():
        # Symmetric directions only. The skew subspace would inflate lambda_max.
        i, j = torch.tril_indices(k, k, device=h.device)
        unit = torch.eye(k * k, device=h.device, dtype=h.dtype)
        basis = unit[i * k + j] + unit[j * k + i]
        basis = basis / basis.norm(dim=1, keepdim=True)
        h = basis @ h @ basis.T
    # The complexification of Hermitian directions has the full k**2 spectrum.
    return _limits(torch.linalg.eigvalsh((h + h.mH) * 0.5)[1:], "eigh")


def fitted_statistics(f, mass, weight, parallel):
    """Measure the accepted real shape without changing the estimator's arithmetic."""
    k = f.shape[1]
    gram = parallel.sum_(before_collective(lambda: f.T @ (weight[:, None] * f)))

    def moment():
        z = torch.linalg.solve_triangular(torch.linalg.cholesky(gram), f.T, upper=False).T
        z = z / z.norm(dim=1, keepdim=True)
        rows = (z[:, :, None] * z[:, None, :]).flatten(1)
        return rows.T @ (mass[:, None] * rows)

    c = parallel.sum_(before_collective(moment))
    eye = torch.eye(k, device=f.device, dtype=f.dtype)
    t = (c @ eye.flatten()).reshape(k, k)
    h = (torch.kron(t, eye) + torch.kron(eye, t.T.contiguous())) * 0.5 - c
    return before_collective(newton_statistics, h, k)


def iterative_statistics(f, mass, gram, parallel):
    """Estimate curvature for large K without a fourth-order tensor.

    At a fitted isotropic moment H(X) = X - sum w A tr(A X). Project
    roundoff out of the trace direction at every Krylov step.
    """
    k = f.shape[1]
    eye = torch.eye(k, dtype=f.dtype, device=f.device)

    def project(x):
        x = (x + x.mH) * 0.5
        return x - eye * (x.trace().real / k)

    def start():
        chol = torch.linalg.cholesky(gram)
        z = torch.linalg.solve_triangular(chol, f.mH, upper=False).mH
        z = z / z.norm(dim=1, keepdim=True)
        rng = torch.Generator(device=f.device).manual_seed(20261230)
        x = project(torch.randn(gram.shape, dtype=f.dtype, device=f.device, generator=rng))
        return z, x / x.norm()

    z, x = before_collective(start)
    vectors = []
    projected = f.real.new_zeros(24, 24)
    for i in range(len(projected)):

        def action():
            score = ((z @ x) * z.conj()).sum(1).real
            return z.mH @ ((mass * score)[:, None] * z)

        y = project(x - parallel.sum_(before_collective(action)))
        vectors.append(x)
        basis = torch.stack(vectors).flatten(1)
        coeff = (basis.conj() @ y.flatten()).real
        projected[i, : i + 1] = coeff
        projected[: i + 1, i] = coeff
        y = y - (coeff.to(basis.dtype) @ basis).reshape_as(y)
        y = project(y)
        norm = y.norm()
        if norm < 1e-12:
            break
        x = y / norm
    return _limits(
        torch.linalg.eigvalsh(projected[: len(vectors), : len(vectors)]), "krylov_estimate"
    )
