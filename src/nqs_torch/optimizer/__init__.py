"""Natural-gradient directions independent of the parameter-update optimizer."""

from dataclasses import dataclass

import torch

from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten

from ._ntk import factored_minsr
from ._qgt import QGT, diagonal_shift
from .solver import SolveResult, conjugate_gradient, positive_definite, relative_residual

__all__ = ["MatrixFreeSR", "MinSR", "QGT", "SR"]


def _derivatives(model, estimate, chunk_size):
    return LogDerivatives(model, estimate.samples.configurations, chunk_size=chunk_size)


def _require_workspace(work, budget, device, parallel):
    maximum = parallel.max_(torch.tensor(work, device=device, dtype=torch.int64)).item()
    if maximum > budget:
        raise MemoryError(
            f"dense log derivatives and solve require about {maximum} bytes; limit {budget}"
        )


@dataclass(frozen=True)
class SR:
    """Build a dense global parameter metric and solve using a diagonal shift."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int = 1 << 28

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        derivatives = _derivatives(model, estimate, chunk_size)
        p, b = derivatives.n_parameters, len(derivatives.x)
        _require_workspace(
            64 * b * p + 24 * p * p, self.memory_budget_bytes, derivatives.x.device, parallel
        )
        qgt = QGT(derivatives.jacobian(), estimate.weights, parallel=parallel)
        return qgt.solve(
            flatten(gradient),
            diag_shift=self.diag_shift,
            memory_budget_bytes=self.memory_budget_bytes,
        )


@dataclass(frozen=True)
class MinSR:
    """Dense sample-space SR, transposing row shards to columns across ranks."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int = 1 << 28

    def solve(self, qgt, centered_energy, *, counts=None):
        """Solve the realified sample-space system and check the primal residual."""
        shift = diagonal_shift(self.diag_shift)
        rows, parallel = qgt.design, qgt.parallel
        if counts is None:
            counts = parallel.row_counts(len(rows), rows.device)
        global_rows = sum(counts)
        width = parallel.partition(qgt.n_parameters)[1]
        work = (2 * rows.numel() + global_rows * width) * 8 + 24 * global_rows**2
        _require_workspace(work, self.memory_budget_bytes, rows.device, parallel)
        epsilon = parallel.gather_vector(qgt._epsilon(centered_energy), counts)
        column_shard = parallel.shard_columns(rows, counts)
        gram = parallel.sum_(column_shard @ column_shard.T)
        gram.diagonal().add_(shift)
        coefficients = positive_definite(gram, epsilon)
        offset = sum(counts[: parallel.rank])
        vector = parallel.sum_(rows.T @ coefficients[offset : offset + len(rows)])
        target = qgt.force(centered_energy)
        residual = relative_residual(lambda p: qgt.matvec(p, diag_shift=shift), vector, target)
        return SolveResult(vector, residual, 1)

    def _factored(self, derivatives, estimate, gradient, parallel):
        model = derivatives.model
        widths = getattr(model, "ntk_factor_widths", lambda: None)()
        if widths is None:
            return None
        return factored_minsr(
            derivatives,
            widths,
            estimate,
            gradient,
            self.diag_shift,
            self.memory_budget_bytes,
            parallel,
            components=getattr(model, "ntk_factor_components", lambda: 1)(),
        )

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        """Use one factorization of the log derivatives for the force and MinSR."""
        if getattr(self.direction, "__func__", None) is not MinSR.direction:
            return None
        return self._factored(_derivatives(model, estimate, chunk_size), estimate, None, parallel)

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        derivatives = _derivatives(model, estimate, chunk_size)
        result = self._factored(derivatives, estimate, gradient, parallel)
        if result is not None:
            return result
        p, b = derivatives.n_parameters, len(derivatives.x)
        counts = parallel.row_counts(2 * b, derivatives.x.device)
        n = sum(counts)
        width = parallel.partition(p)[1]
        work = 96 * b * p + 8 * n * width + 24 * n**2
        _require_workspace(work, self.memory_budget_bytes, derivatives.x.device, parallel)
        qgt = QGT(derivatives.jacobian(), estimate.weights, parallel=parallel)
        return self.solve(qgt, estimate.centered_values, counts=counts)


@dataclass(frozen=True)
class MatrixFreeSR:
    """Chunked JVP/VJP SR with no B×P or P×P buffer, including across ranks."""

    diag_shift: float = 1e-3
    tolerance: float = 1e-6
    max_steps: int = 100
    linearization_budget_bytes: int = 128 << 20

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        shift = diagonal_shift(self.diag_shift)
        derivatives = _derivatives(model, estimate, chunk_size)
        derivatives.prepare(self.linearization_budget_bytes)
        weights = estimate.weights

        def matvec(vector):
            projected = derivatives.jvp(vector)
            mean = parallel.sum_((weights * projected).sum())
            target = weights * (projected - mean)
            result = derivatives.adjoint(target)
            return parallel.sum_(flatten(result)) + shift * vector

        return conjugate_gradient(
            matvec, flatten(gradient), tolerance=self.tolerance, max_steps=self.max_steps
        )
