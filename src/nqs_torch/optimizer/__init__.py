"""Natural-gradient directions independent of the parameter-update optimizer."""

from dataclasses import dataclass, field
from operator import index
from typing import Literal

import torch

from nqs_torch._precision.failure import (
    NumericalSolverError,
    before_collective,
    coordinated,
    coordination_scope,
    optional_collective,
)
from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.wavefunction import log_derivative_factors

from ._gram import GramLayout
from ._ntk import factored_minsr
from ._qgt import QGT, diagonal_shift
from .solver import SolveResult, conjugate_gradient, positive_definite, relative_residual

__all__ = ["MatrixFreeSR", "MinSR", "QGT", "SR"]


def _derivatives(model, estimate, chunk_size):
    return LogDerivatives(model, estimate.samples.configurations, chunk_size=chunk_size)


def _require_workspace(work, budget, device, parallel):
    if budget == "auto":
        raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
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
    memory_budget_bytes: int | Literal["auto"] = 1 << 28
    gram_storage: Literal["replicated", "sharded", "auto"] = field(
        default="replicated", kw_only=True
    )
    solver: Literal["cholesky", "cg", "auto"] = field(default="cholesky", kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=200, kw_only=True)

    def __post_init__(self):
        if self.gram_storage not in ("replicated", "sharded", "auto"):
            raise ValueError("gram_storage must be 'replicated', 'sharded', or 'auto'")
        if self.solver not in ("cholesky", "cg", "auto"):
            raise ValueError("solver must be 'cholesky', 'cg', or 'auto'")
        if self.gram_storage == "sharded" and self.solver == "cholesky":
            raise ValueError("a sharded Gram needs solver='cg' or 'auto'")
        if not 0 < self.tolerance < 1 or index(self.max_steps) < 1:
            raise ValueError("MinSR requires 0 < tolerance < 1 and positive max_steps")

    @property
    def _legacy_solver(self):
        return self.gram_storage == "replicated" and self.solver == "cholesky"

    def _layout(self, counts, parallel, replicated_bytes, budget):
        sharded = self.gram_storage == "sharded"
        if sharded and parallel.size == 1:
            raise ValueError("a sharded MinSR Gram requires at least two ranks")
        sharded |= (
            self.gram_storage == "auto"
            and self.solver != "cholesky"
            and parallel.size > 1
            and replicated_bytes > budget
        )
        if sharded:
            rows, extra = divmod(sum(counts), parallel.size)
            counts = tuple(rows + (rank < extra) for rank in range(parallel.size))
        return GramLayout(counts, parallel, sharded)

    def _solve_gram(self, layout, matrix, rhs, shift, lift, force):
        solver = "cg" if layout.sharded or self.solver == "cg" else "cholesky"
        force_norm = force.norm()
        scale = torch.where(force_norm == 0, 1, force_norm)
        threshold = 0.9 * min(self.tolerance, 1e-6) * scale

        def accepted(sample_residual):
            # Jᵀ times the sample residual equals the parameter-space
            # residual. Continue CG when its dual check alone is insufficient.
            return lift(sample_residual).norm() <= threshold

        return layout.solve(
            matrix,
            rhs,
            shift,
            solver,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            accept_residual=accepted,
        )

    def _check_primal(self, residual):
        if not self._legacy_solver and not residual <= min(self.tolerance, 1e-6):
            raise NumericalSolverError(f"MinSR failed the primal residual check ({residual:.3e})")

    def solve(self, qgt, centered_energy, *, counts=None):
        """Solve the realified sample-space system and check the primal residual."""
        return self._solve_with_force(qgt, centered_energy, counts)[0]

    def _solve_with_force(self, qgt, centered_energy, counts):
        if not self._legacy_solver and qgt.parallel.group is not None and not coordinated():
            with coordination_scope(qgt.parallel, qgt.design.device):
                return self._solve_with_force(qgt, centered_energy, counts)
        shift = diagonal_shift(self.diag_shift)
        rows, parallel = qgt.design, qgt.parallel
        if counts is None:
            counts = parallel.row_counts(len(rows), rows.device)
        global_rows = sum(counts)
        width = parallel.partition(qgt.n_parameters)[1]
        operand_bytes = rows.element_size() * (2 * rows.numel() + global_rows * width)
        replicated = operand_bytes + 24 * global_rows**2
        if self.memory_budget_bytes == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
        # Use the worst input-rank allocation in the shared storage decision.
        if not self._legacy_solver and parallel.group is not None:
            replicated = parallel.max_(rows.new_tensor(replicated, dtype=torch.int64)).item()
        layout = self._layout(counts, parallel, replicated, self.memory_budget_bytes)
        tile = global_rows
        if layout.sharded:
            retained = operand_bytes + rows.element_size() * global_rows * (max(layout.counts) + 10)
            maximum = parallel.max_(rows.new_tensor(retained, dtype=torch.int64)).item()
            tile = min(
                max(layout.counts), (self.memory_budget_bytes - maximum) // (8 * global_rows)
            )
            _require_workspace(
                retained + 8 * global_rows * max(tile, 1),
                self.memory_budget_bytes,
                rows.device,
                parallel,
            )
        else:
            _require_workspace(replicated, self.memory_budget_bytes, rows.device, parallel)
        local_epsilon = qgt._epsilon(centered_energy)
        epsilon = parallel.gather_vector(local_epsilon, counts)
        column_shard = parallel.shard_columns(rows, counts)
        if layout.sharded:
            gram = before_collective(rows.new_zeros, layout.shape)
            for owner, offset, first, stop in layout.tiles(tile):
                update = before_collective(torch.mm, column_shard[first:stop], column_shard.T)
                layout.add(gram, update, owner, offset)
        else:
            gram = parallel.sum_(before_collective(torch.mm, column_shard, column_shard.T))
        offset = sum(counts[: parallel.rank])

        def lift(vector):
            local = vector[offset : offset + len(rows)]
            return parallel.sum_(before_collective(torch.mv, rows.T, local))

        target = parallel.sum_(rows.T @ local_epsilon)
        if self._legacy_solver:
            gram.diagonal().add_(shift)
            coefficients = before_collective(positive_definite, gram, epsilon)
            iterations, dual = 1, None
        else:
            coefficients, iterations, dual = self._solve_gram(
                layout, gram, epsilon, shift, lift, target
            )
        del gram, column_shard
        vector = parallel.sum_(rows.T @ coefficients[offset : offset + len(rows)])
        residual = relative_residual(lambda p: qgt.matvec(p, diag_shift=shift), vector, target)
        self._check_primal(residual)
        return SolveResult(vector, residual, iterations, dual), target

    def _factored(self, derivatives, estimate, gradient, parallel):
        if self.memory_budget_bytes == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
        layout, metadata = optional_collective(
            log_derivative_factors,
            parallel,
            derivatives.x.device,
            derivatives.model,
            metadata=(len(derivatives.x), compute_operand_bytes()),
        )
        if layout is None:
            return None
        return factored_minsr(
            derivatives,
            layout,
            metadata,
            estimate,
            gradient,
            self.diag_shift,
            self.memory_budget_bytes,
            parallel,
            policy=self,
        )

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        """Reuse the log derivatives for both the force and the MinSR direction."""
        if (
            getattr(self.direction, "__func__", None) is not MinSR.direction
            or getattr(self.solve, "__func__", None) is not MinSR.solve
        ):
            return None
        if not self._legacy_solver and parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self._direction_with_force(
                    model, estimate, chunk_size=chunk_size, parallel=parallel
                )
        derivatives = _derivatives(model, estimate, chunk_size)
        result = self._factored(derivatives, estimate, None, parallel)
        if result is not None:
            return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self._solve_with_force(qgt, estimate.centered_values, counts)

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        if not self._legacy_solver and parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self.direction(
                    model, estimate, gradient, chunk_size=chunk_size, parallel=parallel
                )
        derivatives = _derivatives(model, estimate, chunk_size)
        if getattr(self.solve, "__func__", None) is MinSR.solve:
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
        if self.memory_budget_bytes == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
        operand_bytes = 96 * max(counts) // 2 * p + 8 * n * width
        layout = self._layout(counts, parallel, operand_bytes + 24 * n**2, self.memory_budget_bytes)
        gram_bytes = 8 * n * (max(layout.counts) + 11) if layout.sharded else 24 * n**2
        work = 96 * b * p + 8 * n * width + gram_bytes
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
