"""Sample-space stochastic reconfiguration with bounded dense and implicit solves."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn

from nqs_torch._precision.failure import (
    NumericalSolverError,
    before_collective,
    coordinated,
    coordination_scope,
    optional_collective,
)
from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch.distributed import SampleParallel
from nqs_torch.wavefunction import log_derivative_factors, real_log_derivatives

from ..linalg import _symmetric_gram as symmetric_gram
from ._gram import (
    GramLayout,
    implicit_dual_solve,
    sharded_dense_gram,
)
from ._gram_solve import solve_shifted
from ._ntk import factor_metadata, factored_minsr
from ._qgt import QGT, _Diagonal, diagonal_shift
from ._sr_common import _derivatives, _EnergyRows, _EnergySR, _require_workspace, _WeightedRows
from .solver import (
    SolveResult,
    relative_norm,
    relative_residual,
)


@dataclass(frozen=True)
class MinSR(_EnergySR):
    """Dense sample-space SR, transposing row shards to columns across ranks."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int | Literal["auto"] | None = None
    gram_storage: Literal["replicated", "sharded", "auto"] = field(
        default="replicated", kw_only=True
    )
    solver: Literal["cholesky", "cg", "auto", "refine32"] = field(default="cholesky", kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=200, kw_only=True)
    verify_blocked_residual: bool = field(default=False, kw_only=True)
    preconditioner: Literal["auto", "none", "jacobi", "nystrom"] = field(
        default="auto", kw_only=True
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.gram_storage not in ("replicated", "sharded", "auto"):
            raise ValueError("gram_storage must be 'replicated', 'sharded', or 'auto'")
        if self.solver not in ("cholesky", "cg", "auto", "refine32"):
            raise ValueError("solver must be 'cholesky', 'cg', 'auto', or 'refine32'")
        if self.solver == "refine32" and (
            self.gram_storage != "replicated" or self.preconditioner != "auto"
        ):
            raise ValueError(
                "refine32 requires gram_storage='replicated' and preconditioner='auto'"
            )
        if self.gram_storage == "sharded" and self.solver == "cholesky":
            raise ValueError("a sharded Gram needs solver='cg' or 'auto'")
        if self.preconditioner not in ("auto", "none", "jacobi", "nystrom"):
            raise ValueError("preconditioner must be 'auto', 'none', 'jacobi', or 'nystrom'")
        if not isinstance(self.verify_blocked_residual, bool):
            raise TypeError("verify_blocked_residual must be a boolean")

    @property
    def _replicated_cholesky(self):
        return self.gram_storage == "replicated" and self.solver in ("cholesky", "refine32")

    @property
    def _replicated_tangent(self):
        return self._replicated_cholesky or (
            self.gram_storage == "replicated" and self.solver == self.preconditioner == "auto"
        )

    def tangent_workspace(
        self, sizes: Sequence[int], rows: int, samples: int, ranks: int
    ) -> tuple[str, int]:
        """Allow a blocked or implicit solve when the planned design exceeds the budget."""
        if self.gram_storage == "sharded":
            return "bounded", 24 * rows**2 * ranks
        if self.gram_storage == "replicated" or self.solver == "cholesky":
            return "bounded", 24 * (rows * ranks) ** 2
        return "bounded", 0

    def _layout(self, counts, parallel, replicated_bytes, budget, *, device=None, components=1):
        sharded = self.gram_storage == "sharded"
        if sharded and parallel.size == 1:
            raise ValueError("a sharded MinSR Gram requires at least two ranks")
        global_rows = sum(counts)
        auto_large_cuda = (
            self.gram_storage == "auto"
            and self.solver == "auto"
            and parallel.size > 1
            and device is not None
            and device.type == "cuda"
            and global_rows * components >= 8192
        )
        sharded |= (
            self.gram_storage == "auto"
            and self.solver != "cholesky"
            and parallel.size > 1
            and (replicated_bytes > budget or auto_large_cuda)
        )
        if sharded:
            rows, extra = divmod(global_rows, parallel.size)
            counts = tuple(rows + (rank < extra) for rank in range(parallel.size))
        return GramLayout(counts, parallel, sharded)

    def _solve_replicated(self, gram, rhs, shift, parallel):
        gram.diagonal().add_(shift)
        with torch.profiler.record_function("vmc::sample_space_solve"):
            return solve_shifted(gram, rhs, parallel, self.solver, self.tolerance, self.max_steps)

    def _solve_gram(self, layout, matrix, rhs, shift, lift, force, *, preconditioner_budget=None):
        solver = self.solver
        if solver == "auto":
            solver = "cg" if layout.sharded else "cholesky"
        threshold = 0.9 * min(self.tolerance, 1e-6)

        def accepted(sample_residual):
            # Jᵀ times the sample residual equals the parameter-space
            # residual. Continue CG when its dual check alone is insufficient.
            return relative_norm(lift(sample_residual), force) <= threshold

        return layout.solve(
            matrix,
            rhs,
            shift,
            solver,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            accept_residual=accepted,
            preconditioner=self.preconditioner,
            preconditioner_budget=preconditioner_budget,
        )

    def _check_primal(self, residual, *, reason="parameter equation"):
        limit = min(self.tolerance, 1e-6)
        if not 0 <= residual <= limit:
            raise NumericalSolverError(
                f"MinSR failed the primal residual check ({residual:.3e}, limit={limit:.3e}, "
                f"diag_shift={self.diag_shift}, check={reason})"
            )

    def solve(
        self, qgt: QGT, centered_energy: Tensor, *, counts: Sequence[int] | None = None
    ) -> SolveResult:
        """Solve the realified sample-space system and check the primal residual."""
        return self._solve_target_with_force(qgt, self._energy_target(centered_energy), counts)[0]

    def solve_target(
        self,
        qgt: QGT,
        target: Tensor,
        *,
        diag_scale: float = 0.0,
        diag_regularization: _Diagonal = None,
        counts: Sequence[int] | None = None,
        euclidean: bool = False,
    ) -> SolveResult:
        """Solve (G + diag(r)) v = rhs via the exact (whitened) dual system."""
        return self._solve_target_with_force(
            qgt,
            target,
            counts,
            diag_scale=diag_scale,
            diag_regularization=diag_regularization,
            euclidean=euclidean,
        )[0]

    def _solve_with_force(self, qgt, centered_energy, counts):
        return self._solve_target_with_force(qgt, self._energy_target(centered_energy), counts)

    def _solve_target_with_force(
        self, qgt, target, counts, *, diag_scale=0.0, diag_regularization=None, euclidean=False
    ):
        if qgt.parallel.group is not None and not coordinated():
            with coordination_scope(qgt.parallel, qgt.design.device):
                return self._solve_target_with_force(
                    qgt,
                    target,
                    counts,
                    diag_scale=diag_scale,
                    diag_regularization=diag_regularization,
                    euclidean=euclidean,
                )
        base_shift = self._shift(qgt)
        general_diag = diag_scale != 0.0 or diag_regularization is not None
        if general_diag:
            reg = qgt.regularization_diagonal(
                diag_shift=base_shift,
                diag_scale=diag_scale,
                diag_regularization=diag_regularization,
            )
            if not bool((reg > 0).all()):
                raise ValueError(
                    "whitened dual MinSR requires strictly positive diagonal regularization"
                )
            shift = 1.0
            inv_sqrt = reg.rsqrt()
        else:
            reg = None
            inv_sqrt = None
            shift = diagonal_shift(base_shift)
        rows, parallel = qgt.design, qgt.parallel
        if counts is None:
            counts = parallel.row_counts(len(rows), rows.device)
        global_rows = sum(counts)
        width = parallel.partition(qgt.n_parameters)[1]
        operand_bytes = rows.element_size() * (
            (3 if general_diag else 2) * rows.numel() + global_rows * width
        )
        compute_bytes = compute_operand_bytes()
        replicated = operand_bytes + 24 * global_rows**2 + compute_bytes
        budget = self._budget()
        # All ranks need the same storage layout and collective tiling.
        if parallel.group is not None:
            replicated, neg_budget = parallel.max_(
                rows.new_tensor([replicated, -budget], dtype=torch.int64)
            ).tolist()
            budget = -neg_budget
        layout = self._layout(counts, parallel, replicated, budget, device=rows.device)
        row_bytes = rows.element_size() * global_rows
        retained = replicated
        if layout.sharded:
            local_retained = operand_bytes + row_bytes * (max(layout.counts) + 10) + compute_bytes
            retained = parallel.max_(rows.new_tensor(local_retained, dtype=torch.int64)).item()
        minimum = retained + (row_bytes if layout.sharded else 0)
        available_gram = budget - retained
        use_implicit_dual = False
        if minimum > budget:
            if self.gram_storage == "auto" and self.solver != "cholesky":
                implicit_bytes = (
                    rows.element_size()
                    * (
                        (3 if general_diag else 2) * rows.numel()
                        + 6 * len(rows)
                        + 4 * qgt.n_parameters
                    )
                    + compute_bytes
                )
                use_implicit_dual = (
                    parallel.max_(rows.new_tensor(implicit_bytes, dtype=torch.int64)).item()
                    <= budget
                )
            if not use_implicit_dual:
                raise MemoryError(
                    f"dense log derivatives and solve require about {minimum} bytes; limit {budget}"
                )

        def _local_rhs():
            whitened_rows = rows if inv_sqrt is None else rows * inv_sqrt
            epsilon = qgt.realify_euclidean(target) if euclidean else qgt.realify(target)
            return whitened_rows, epsilon, torch.mv(rows.T, epsilon)

        whitened, local_epsilon, local_force = before_collective(_local_rhs)
        rhs_force = parallel.sum_(local_force)

        def finish(local_coef, iterations, dual):
            vector = parallel.sum_(before_collective(torch.mv, whitened.T, local_coef))
            if inv_sqrt is not None:
                vector = vector * inv_sqrt

            def matvec(p):
                if reg is None:
                    return qgt.matvec(p, diag_shift=shift)
                return qgt.matvec(p, diag_regularization=reg)

            residual = relative_residual(matvec, vector, rhs_force)
            self._check_primal(residual)
            return SolveResult(vector, residual, iterations, dual), rhs_force

        if use_implicit_dual:
            threshold = 0.9 * min(self.tolerance, 1e-6)

            def accepted_local(sample_residual_local):
                def _local_mv():
                    if len(rows):
                        return torch.mv(rows.T, sample_residual_local)
                    return torch.zeros_like(rhs_force)

                lifted = parallel.sum_(before_collective(_local_mv))
                return relative_norm(lifted, rhs_force) <= threshold

            local_coef, iterations, dual = implicit_dual_solve(
                whitened,
                local_epsilon,
                shift,
                parallel,
                tolerance=self.tolerance,
                max_steps=self.max_steps,
                accept_local_residual=accepted_local,
            )
            return finish(local_coef, iterations, dual)
        epsilon = parallel.gather_vector(local_epsilon, counts, prepare=before_collective)
        column_shard = parallel.shard_columns(whitened, counts, prepare=before_collective)
        if layout.sharded:
            gram = before_collective(rows.new_zeros, layout.shape)
            tile = min(max(layout.counts), available_gram // row_bytes)
            sharded_dense_gram(
                gram,
                layout,
                column_shard,
                tile,
                n_parameters=qgt.n_parameters,
                available_bytes=available_gram,
            )
        else:
            gram = parallel.sum_(before_collective(symmetric_gram, column_shard))
        offset = sum(counts[: parallel.rank])

        def lift_residual(vector):
            local = vector[offset : offset + len(rows)]
            return parallel.sum_(before_collective(torch.mv, rows.T, local))

        if self._replicated_cholesky:
            coefficients, iterations = self._solve_replicated(gram, epsilon, shift, parallel)
            dual = None
        else:
            coefficients, iterations, dual = self._solve_gram(
                layout,
                gram,
                epsilon,
                shift,
                lift_residual,
                rhs_force,
                preconditioner_budget=available_gram,
            )
        del gram, column_shard
        return finish(coefficients[offset : offset + len(rows)], iterations, dual)

    def _factored(self, derivatives, estimate, gradient, parallel, *, target=None, euclidean=False):
        layout, metadata = optional_collective(
            log_derivative_factors,
            parallel,
            derivatives.x.device,
            derivatives.model,
            metadata=factor_metadata(derivatives.x, self._budget(), compute_operand_bytes()),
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
            parallel,
            policy=self,
            target=target,
            euclidean=euclidean,
        )

    def direction_target(
        self,
        model: nn.Module,
        estimate: _WeightedRows,
        target: Tensor,
        *,
        diag_scale: float = 0.0,
        diag_regularization: _Diagonal = None,
        chunk_size: int,
        parallel: SampleParallel,
        euclidean: bool = False,
    ) -> tuple[SolveResult, Tensor]:
        """Solve the sample-space system for an explicit complex or real target."""
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self.direction_target(
                    model,
                    estimate,
                    target,
                    diag_scale=diag_scale,
                    diag_regularization=diag_regularization,
                    chunk_size=chunk_size,
                    parallel=parallel,
                    euclidean=euclidean,
                )
        derivatives = _derivatives(model, estimate, chunk_size)
        if diag_scale == 0.0 and diag_regularization is None:
            result = self._factored(
                derivatives, estimate, None, parallel, target=target, euclidean=euclidean
            )
            if result is not None:
                return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self._solve_target_with_force(
            qgt,
            target,
            counts,
            diag_scale=diag_scale,
            diag_regularization=diag_regularization,
            euclidean=euclidean,
        )

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        """Reuse the log derivatives for both the force and the MinSR direction."""
        if (
            getattr(self.direction, "__func__", None) is not MinSR.direction
            or getattr(self.solve, "__func__", None) is not MinSR.solve
        ):
            return None
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self._direction_with_force(
                    model, estimate, chunk_size=chunk_size, parallel=parallel
                )
        if self.phase_scale != 1.0:
            return self.direction_target(
                model,
                estimate,
                self._energy_target(estimate.centered_values),
                chunk_size=chunk_size,
                parallel=parallel,
            )
        derivatives = _derivatives(model, estimate, chunk_size)
        result = self._factored(derivatives, estimate, None, parallel)
        if result is not None:
            return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self._solve_with_force(qgt, estimate.centered_values, counts)

    def direction(
        self,
        model: nn.Module,
        estimate: _EnergyRows,
        gradient: Sequence[Tensor],
        *,
        chunk_size: int,
        parallel: SampleParallel,
    ) -> SolveResult:
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self.direction(
                    model, estimate, gradient, chunk_size=chunk_size, parallel=parallel
                )
        standard = getattr(self.solve, "__func__", None) is MinSR.solve
        if standard and self.phase_scale != 1.0:
            return self.direction_target(
                model,
                estimate,
                self._energy_target(estimate.centered_values),
                chunk_size=chunk_size,
                parallel=parallel,
            )[0]
        derivatives = _derivatives(model, estimate, chunk_size)
        if standard:
            result = self._factored(derivatives, estimate, gradient, parallel)
            if result is not None:
                return result[0]
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self.solve(qgt, estimate.centered_values, counts=counts)

    def _dense_qgt(self, derivatives, estimate, parallel):
        p, b = derivatives.n_parameters, len(derivatives.x)
        budget = self._budget()
        if (
            parallel.size == 1
            and self._replicated_cholesky
            and b
            and p
            and real_log_derivatives(derivatives.model) is True
        ):
            # Signed amplitudes can have complex logs with identically zero
            # phase tangents. Form one real Jacobian and center it in place.
            available = budget - compute_operand_bytes() - 8 * b * p
            derivatives.chunk_size = min(derivatives.chunk_size, max(1, available // (48 * p)))
            work = max(
                8 * b * p + 48 * min(b, derivatives.chunk_size) * p,
                24 * b * p + 24 * b * b + 16 * p + 8 * b,
            )
            _require_workspace(work, budget, derivatives.x.device, parallel)
            design = derivatives.jacobian(real_only=True)
            weights = estimate.weights
            design.sub_(design.T @ weights).mul_(weights.sqrt()[:, None])
            qgt = QGT.from_design(design, parallel=parallel, complex_rows=False)
            qgt.weights = weights
            return qgt, (b,)
        counts = parallel.row_counts(2 * b, derivatives.x.device)
        n = sum(counts)
        width = parallel.partition(p)[1]
        operand_bytes = 96 * max(counts) // 2 * p + 8 * n * width
        layout = self._layout(
            counts,
            parallel,
            operand_bytes + 24 * n**2,
            budget,
            device=derivatives.x.device,
        )
        gram_bytes = 8 * n * (max(layout.counts) + 11) if layout.sharded else 24 * n**2
        work = 96 * b * p + 8 * n * width + gram_bytes
        if parallel.size == 1 and self._replicated_cholesky and b and p:
            # Only the complex Jacobian survives between derivative chunks.
            # Centering and solving each use at most three B x P complex
            # buffers for the scalar-shift path, after jacrev has returned.
            jacobian_bytes = 16 * b * p
            available = budget - compute_operand_bytes() - jacobian_bytes
            rows = max(1, available // (96 * p))
            derivatives.chunk_size = min(derivatives.chunk_size, rows)
            work = max(
                jacobian_bytes + 96 * min(b, derivatives.chunk_size) * p,
                3 * jacobian_bytes + 16 * p + 8 * b,
                3 * jacobian_bytes + gram_bytes,
            )
        if (
            self.gram_storage == "auto"
            and self.solver != "cholesky"
            and work + compute_operand_bytes() > budget
        ):
            # Implicit dual fallback needs only row-sharded Jacobian/design + O(P) workspace.
            work = 96 * b * p + 64 * p
        _require_workspace(work, budget, derivatives.x.device, parallel)
        jacobian = before_collective(derivatives.jacobian)
        # Signed real amplitudes can have complex logs but zero phase derivatives.
        # Above the tiled Gram threshold a single exact check avoids forming
        # three zero blocks. Keep the collective layout fixed on multiple ranks.
        if (
            parallel.size == 1
            and self._replicated_cholesky
            and b >= 512
            and not torch.count_nonzero(jacobian.imag)
        ):
            jacobian = jacobian.real
            counts = (b,)
        return QGT(jacobian, estimate.weights, parallel=parallel), counts
