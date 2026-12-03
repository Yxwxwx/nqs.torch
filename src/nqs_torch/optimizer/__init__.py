"""Natural-gradient directions independent of the parameter-update optimizer."""

from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.wavefunction import log_derivative_factors

from ._ntk import factored_minsr
from ._qgt import QGT, diagonal_shift
from .solver import SolveResult, conjugate_gradient, positive_definite, relative_residual

__all__ = ["MatrixFreeSR", "MinSR", "QGT", "SR"]


def _derivatives(model, estimate, chunk_size):
    return LogDerivatives(model, estimate.samples.configurations, chunk_size=chunk_size)


def _require_workspace(work, budget, device, parallel):
    total = work + compute_operand_bytes()
    maximum = parallel.max_(torch.tensor(total, device=device, dtype=torch.int64)).item()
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
        qgt = QGT(before_collective(derivatives.jacobian), estimate.weights, parallel=parallel)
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
        return self._solve_with_force(qgt, centered_energy, counts)[0]

    def _solve_with_force(self, qgt, centered_energy, counts):
        shift = diagonal_shift(self.diag_shift)
        rows, parallel = qgt.design, qgt.parallel
        if counts is None:
            counts = parallel.row_counts(len(rows), rows.device)
        global_rows = sum(counts)
        width = parallel.partition(qgt.n_parameters)[1]
        work = (2 * rows.numel() + global_rows * width) * 8 + 24 * global_rows**2
        _require_workspace(work, self.memory_budget_bytes, rows.device, parallel)
        local_epsilon = qgt._epsilon(centered_energy)
        epsilon = parallel.gather_vector(local_epsilon, counts)
        column_shard = parallel.shard_columns(rows, counts)
        gram = parallel.sum_(column_shard @ column_shard.T)
        gram.diagonal().add_(shift)
        coefficients = before_collective(positive_definite, gram, epsilon)
        offset = sum(counts[: parallel.rank])
        vector = parallel.sum_(rows.T @ coefficients[offset : offset + len(rows)])
        target = parallel.sum_(rows.T @ local_epsilon)
        residual = relative_residual(lambda p: qgt.matvec(p, diag_shift=shift), vector, target)
        return SolveResult(vector, residual, 1), target

    def _factored(self, derivatives, estimate, gradient, parallel):
        layout = before_collective(log_derivative_factors, derivatives.model)
        if parallel.group is None and layout is None:
            return None
        # Share a rank's refusal with the row counts already needed for the Gram.
        counts = parallel.row_counts(
            len(derivatives.x) if layout is not None else -1, derivatives.x.device
        )
        if -1 in counts:
            return None
        return factored_minsr(
            derivatives,
            layout,
            counts,
            estimate,
            gradient,
            self.diag_shift,
            self.memory_budget_bytes,
            parallel,
        )

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        """Reuse the log derivatives for both the force and the MinSR direction."""
        if getattr(self.direction, "__func__", None) is not MinSR.direction:
            return None
        derivatives = _derivatives(model, estimate, chunk_size)
        result = self._factored(derivatives, estimate, None, parallel)
        if result is not None or getattr(self.solve, "__func__", None) is not MinSR.solve:
            return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self._solve_with_force(qgt, estimate.centered_values, counts)

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        derivatives = _derivatives(model, estimate, chunk_size)
        result = self._factored(derivatives, estimate, gradient, parallel)
        if result is not None:
            return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self.solve(qgt, estimate.centered_values, counts=counts)

    def _dense_qgt(self, derivatives, estimate, parallel):
        p, b = derivatives.n_parameters, len(derivatives.x)
        counts = parallel.row_counts(2 * b, derivatives.x.device)
        n = sum(counts)
        width = parallel.partition(p)[1]
        work = 96 * b * p + 8 * n * width + 24 * n**2
        _require_workspace(work, self.memory_budget_bytes, derivatives.x.device, parallel)
        return QGT(
            before_collective(derivatives.jacobian), estimate.weights, parallel=parallel
        ), counts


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
        budget = self.linearization_budget_bytes - compute_operand_bytes()
        before_collective(derivatives.prepare, budget)
        weights = estimate.weights

        def matvec(vector):
            projected = before_collective(derivatives.jvp, vector)
            mean = parallel.sum_((weights * projected).sum())
            target = weights * (projected - mean)
            result = before_collective(derivatives.adjoint, target)
            return parallel.sum_(flatten(result)) + shift * vector

        return conjugate_gradient(
            matvec, flatten(gradient), tolerance=self.tolerance, max_steps=self.max_steps
        )
