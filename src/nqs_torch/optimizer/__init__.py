"""Natural-gradient directions independent of the parameter-update optimizer."""

from dataclasses import dataclass, field
from math import isfinite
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
from nqs_torch.wavefunction import log_derivative_factors, real_log_derivatives

from ._bounded_sgd import BoundedSGD
from ._gram import GramLayout, implicit_dual_solve, sharded_dense_gram, symmetric_gram
from ._ipi_solver import IPISolver
from ._ntk import factored_minsr
from ._qgt import QGT, diagonal_shift
from .solver import (
    SolveResult,
    conjugate_gradient,
    positive_definite,
    relative_norm,
    relative_residual,
)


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
class _EnergySR:
    """Weight the phase velocity of a single-state energy target, leaving the QGT intact."""

    phase_scale: float = field(default=1.0, kw_only=True)

    def __post_init__(self):
        if (
            isinstance(self.phase_scale, bool)
            or not isfinite(self.phase_scale)
            or self.phase_scale <= 0
        ):
            raise ValueError("phase_scale must be finite and positive")

    def _energy_target(self, centered):
        if self.phase_scale == 1.0 or not centered.is_complex():
            return 2 * centered
        return torch.complex(2 * centered.real, (2 * self.phase_scale) * centered.imag)


@dataclass(frozen=True)
class SR(_EnergySR):
    """Build a dense global parameter metric and solve using a diagonal shift."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int = 1 << 28

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        return self._solve(model, estimate, gradient, chunk_size, parallel)[0]

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        if self.phase_scale == 1.0 or type(self) is not SR:
            return None
        return self._solve(model, estimate, None, chunk_size, parallel)

    def _solve(self, model, estimate, gradient, chunk_size, parallel):
        derivatives = _derivatives(model, estimate, chunk_size)
        p, b = derivatives.n_parameters, len(derivatives.x)
        _require_workspace(
            64 * b * p + 24 * p * p, self.memory_budget_bytes, derivatives.x.device, parallel
        )
        qgt = QGT(before_collective(derivatives.jacobian), estimate.weights, parallel=parallel)
        rhs = (
            flatten(gradient)
            if self.phase_scale == 1.0
            else qgt.rhs(self._energy_target(estimate.centered_values))
        )
        return qgt.solve(
            rhs,
            diag_shift=self.diag_shift,
            memory_budget_bytes=self.memory_budget_bytes,
        ), rhs


@dataclass(frozen=True)
class MinSR(_EnergySR):
    """Dense sample-space SR, transposing row shards to columns across ranks."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int | Literal["auto"] = 1 << 28
    gram_storage: Literal["replicated", "sharded", "auto"] = field(
        default="replicated", kw_only=True
    )
    solver: Literal["cholesky", "cg", "auto"] = field(default="cholesky", kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=200, kw_only=True)
    verify_blocked_residual: bool = field(default=False, kw_only=True)
    preconditioner: Literal["auto", "none", "jacobi", "nystrom"] = field(
        default="auto", kw_only=True
    )

    def __post_init__(self):
        super().__post_init__()
        if self.gram_storage not in ("replicated", "sharded", "auto"):
            raise ValueError("gram_storage must be 'replicated', 'sharded', or 'auto'")
        if self.solver not in ("cholesky", "cg", "auto"):
            raise ValueError("solver must be 'cholesky', 'cg', or 'auto'")
        if self.gram_storage == "sharded" and self.solver == "cholesky":
            raise ValueError("a sharded Gram needs solver='cg' or 'auto'")
        if self.preconditioner not in ("auto", "none", "jacobi", "nystrom"):
            raise ValueError("preconditioner must be 'auto', 'none', 'jacobi', or 'nystrom'")
        if not isinstance(self.verify_blocked_residual, bool):
            raise TypeError("verify_blocked_residual must be a boolean")
        if not 0 < self.tolerance < 1 or index(self.max_steps) < 1:
            raise ValueError("MinSR requires 0 < tolerance < 1 and positive max_steps")

    @property
    def _replicated_cholesky(self):
        return self.gram_storage == "replicated" and self.solver == "cholesky"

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

    def _solve_gram(self, layout, matrix, rhs, shift, lift, force, *, preconditioner_budget=None):
        solver = "cg" if layout.sharded or self.solver == "cg" else "cholesky"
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

    def solve(self, qgt, centered_energy, *, counts=None):
        """Solve the realified sample-space system and check the primal residual."""
        return self._solve_target_with_force(qgt, self._energy_target(centered_energy), counts)[0]

    def solve_target(
        self,
        qgt,
        target,
        *,
        diag_scale=0.0,
        diag_regularization=None,
        counts=None,
        euclidean=False,
    ):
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
        if not self._replicated_cholesky and qgt.parallel.group is not None and not coordinated():
            with coordination_scope(qgt.parallel, qgt.design.device):
                return self._solve_target_with_force(
                    qgt,
                    target,
                    counts,
                    diag_scale=diag_scale,
                    diag_regularization=diag_regularization,
                    euclidean=euclidean,
                )
        general_diag = diag_scale != 0.0 or diag_regularization is not None
        if general_diag:
            reg = qgt.regularization_diagonal(
                diag_shift=self.diag_shift,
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
            shift = diagonal_shift(self.diag_shift)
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
        budget = self.memory_budget_bytes
        if budget == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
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
            if inv_sqrt is None:
                vector = parallel.sum_(rows.T @ local_coef)

                def matvec_imp(p):
                    return qgt.matvec(p, diag_shift=shift)
            else:
                vector = parallel.sum_(whitened.T @ local_coef) * inv_sqrt

                def matvec_imp(p):
                    return qgt.matvec(p, diag_regularization=reg)

            residual = relative_residual(matvec_imp, vector, rhs_force)
            self._check_primal(residual)
            return SolveResult(vector, residual, iterations, dual), rhs_force
        epsilon = parallel.gather_vector(local_epsilon, counts)
        column_shard = parallel.shard_columns(whitened, counts)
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
            gram.diagonal().add_(shift)
            coefficients = before_collective(positive_definite, gram, epsilon)
            iterations, dual = 1, None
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
        local_coef = coefficients[offset : offset + len(rows)]
        if inv_sqrt is None:
            vector = parallel.sum_(rows.T @ local_coef)

            def matvec(p):
                return qgt.matvec(p, diag_shift=shift)
        else:
            vector = parallel.sum_(whitened.T @ local_coef) * inv_sqrt

            def matvec(p):
                return qgt.matvec(p, diag_regularization=reg)

        residual = relative_residual(matvec, vector, rhs_force)
        self._check_primal(residual)
        return SolveResult(vector, residual, iterations, dual), rhs_force

    def _factored(self, derivatives, estimate, gradient, parallel, *, target=None, euclidean=False):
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
            target=target,
            euclidean=euclidean,
        )

    def direction_target(
        self,
        model,
        estimate,
        target,
        *,
        diag_scale=0.0,
        diag_regularization=None,
        chunk_size,
        parallel,
        euclidean=False,
    ):
        """Solve the sample-space system for an explicit complex or real target."""
        if not self._replicated_cholesky and parallel.group is not None and not coordinated():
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
        if not self._replicated_cholesky and parallel.group is not None and not coordinated():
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

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        if not self._replicated_cholesky and parallel.group is not None and not coordinated():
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
                return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self.solve(qgt, estimate.centered_values, counts=counts)

    def _dense_qgt(self, derivatives, estimate, parallel):
        p, b = derivatives.n_parameters, len(derivatives.x)
        if (
            parallel.size == 1
            and self._replicated_cholesky
            and b
            and p
            and real_log_derivatives(derivatives.model) is True
        ):
            # Signed amplitudes can have complex logs with identically zero
            # phase tangents. Form one real Jacobian and center it in place.
            budget = self.memory_budget_bytes
            if budget == "auto":
                raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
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
        if self.memory_budget_bytes == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
        operand_bytes = 96 * max(counts) // 2 * p + 8 * n * width
        layout = self._layout(
            counts,
            parallel,
            operand_bytes + 24 * n**2,
            self.memory_budget_bytes,
            device=derivatives.x.device,
        )
        gram_bytes = 8 * n * (max(layout.counts) + 11) if layout.sharded else 24 * n**2
        work = 96 * b * p + 8 * n * width + gram_bytes
        if parallel.size == 1 and self._replicated_cholesky and b and p:
            # Only the complex Jacobian survives between derivative chunks.
            # Centering and solving each use at most three B x P complex
            # buffers for the scalar-shift path, after jacrev has returned.
            jacobian_bytes = 16 * b * p
            available = self.memory_budget_bytes - compute_operand_bytes() - jacobian_bytes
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
            and work + compute_operand_bytes() > self.memory_budget_bytes
        ):
            # Implicit dual fallback needs only row-sharded Jacobian/design + O(P) workspace.
            work = 96 * b * p + 64 * p
        _require_workspace(work, self.memory_budget_bytes, derivatives.x.device, parallel)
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


@dataclass(frozen=True)
class MatrixFreeSR(_EnergySR):
    """Chunked JVP/VJP SR with no B×P or P×P buffer, including across ranks."""

    diag_shift: float = 1e-3
    tolerance: float = 1e-6
    max_steps: int = 100
    linearization_budget_bytes: int = 128 << 20

    def direction_target(
        self,
        model,
        estimate,
        target,
        *,
        diag_regularization=None,
        chunk_size,
        parallel,
        euclidean=False,
    ):
        """Solve (G + diag(r)) v = rhs matrix-free via chunked JVP/VJP."""
        derivatives = _derivatives(model, estimate, chunk_size)
        budget = self.linearization_budget_bytes - compute_operand_bytes()
        before_collective(derivatives.prepare, budget)
        weights = estimate.weights
        device = estimate.samples.configurations.device
        if diag_regularization is not None:
            shift = diagonal_shift(self.diag_shift, allow_zero=True)
            reg = torch.as_tensor(diag_regularization, dtype=torch.float64, device=device)
            if reg.shape != (derivatives.n_parameters,):
                raise ValueError(
                    f"diag_regularization must have shape ({derivatives.n_parameters},)"
                )
            if not torch.isfinite(reg).all() or (reg < 0).any():
                raise ValueError("diag_regularization must be finite and nonnegative")
            total_reg = reg + shift
            if not bool((total_reg > 0).all()):
                raise ValueError("MatrixFreeSR requires strictly positive diagonal regularization")
        else:
            shift = diagonal_shift(self.diag_shift)
            total_reg = None
        target = target.to(torch.complex128 if target.is_complex() else torch.float64)
        if euclidean:
            root_w = weights.sqrt()
            alpha = parallel.sum_((root_w * target).sum())
            cotangent = root_w * target - weights * alpha
        else:
            mean_target = parallel.sum_((weights * target).sum())
            cotangent = weights * (target - mean_target)
        rhs = parallel.sum_(flatten(before_collective(derivatives.adjoint, cotangent)))

        def matvec(vector):
            projected = before_collective(derivatives.jvp, vector)
            mean = parallel.sum_((weights * projected).sum())
            centered = weights * (projected - mean)
            result = before_collective(derivatives.adjoint, centered)
            applied = parallel.sum_(flatten(result))
            return applied + (shift * vector if total_reg is None else total_reg * vector)

        check = 4 if device.type == "cuda" and self.max_steps >= 4 else 1
        return (
            conjugate_gradient(
                matvec,
                rhs,
                tolerance=self.tolerance,
                max_steps=self.max_steps,
                reuse_workspace=device.type == "cuda",
                check_every=check,
            ),
            rhs,
        )

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        if self.phase_scale == 1.0 or type(self) is not MatrixFreeSR:
            return None
        return self.direction_target(
            model,
            estimate,
            self._energy_target(estimate.centered_values),
            chunk_size=chunk_size,
            parallel=parallel,
        )

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        if self.phase_scale != 1.0:
            return self.direction_target(
                model,
                estimate,
                self._energy_target(estimate.centered_values),
                chunk_size=chunk_size,
                parallel=parallel,
            )[0]
        shift = diagonal_shift(self.diag_shift)
        derivatives = _derivatives(model, estimate, chunk_size)
        budget = self.linearization_budget_bytes - compute_operand_bytes()
        before_collective(derivatives.prepare, budget)
        weights = estimate.weights
        device = estimate.samples.configurations.device

        def matvec(vector):
            projected = before_collective(derivatives.jvp, vector)
            mean = parallel.sum_((weights * projected).sum())
            target = weights * (projected - mean)
            result = before_collective(derivatives.adjoint, target)
            return parallel.sum_(flatten(result)) + shift * vector

        check = 4 if device.type == "cuda" and self.max_steps >= 4 else 1
        return conjugate_gradient(
            matvec,
            flatten(gradient),
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            reuse_workspace=device.type == "cuda",
            check_every=check,
        )


from ._excited_solver import solve_natural_gradient  # noqa: E402

__all__ = [
    "BoundedSGD",
    "IPISolver",
    "MatrixFreeSR",
    "MinSR",
    "QGT",
    "SR",
    "solve_natural_gradient",
]
