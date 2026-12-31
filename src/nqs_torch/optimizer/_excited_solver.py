"""Explicit natural-gradient solver adapter reusing SR, MinSR, and MatrixFreeSR without parallel backends."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from operator import index
from typing import NotRequired, Protocol, TypedDict, Unpack, overload

import torch

from nqs_torch._precision.failure import (
    NumericalSolverError,
    before_collective,
    coordinated,
    coordination_scope,
    optional_collective,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import ColumnGram, ReplicatedGram, realify_residual

from ..linalg import _symmetric_gram as symmetric_gram
from ._column_cg import column_cg_operators
from ._gram_solve import panel_operator, pivot_operator, solve_column_gram
from ._matrix_free import MatrixFreeSR
from ._minsr import MinSR
from ._qgt import QGT, diagonal_shift, operator_shift, relative_shift
from ._sr import SR
from .solver import (
    SolveResult,
    conjugate_gradient,
    relative_norm,
    relative_residual,
)


def _design_peak_bytes(tangent, target: torch.Tensor | None) -> int:
    """Return conservative local construction peak bytes for materializing X."""
    explicit_peak = getattr(tangent, "design_construction_peak_bytes", None)
    if explicit_peak is not None:
        return int(explicit_peak)
    rows = getattr(tangent, "design_rows_local", None)
    if rows is None:
        rows = 0 if target is None else int(len(target))
    return int(rows) * int(tangent.n_parameters) * 8


def _check_tangent(tangent) -> None:
    if tangent is None:
        raise ValueError("natural-gradient solve requires tangent=AmplitudeTangentOperator")
    check_revision = getattr(tangent, "_check_revision", None)
    if check_revision is not None:
        check_revision()


def _samples(tangent, rows):
    samples = getattr(tangent, "sample_rows_local", None)
    if samples is not None:
        return samples
    shape = getattr(tangent, "residual_shape", None)
    return shape[0] if shape else rows // (2 if getattr(tangent, "complex_residual", False) else 1)


def _tangent_shift(solver, tangent, force, parallel):
    if solver.damping_mode == "absolute":
        return diagonal_shift(solver.diag_shift)
    rows = getattr(tangent, "design_rows_local", None)
    if rows is None:
        raise ValueError("relative damping needs the local tangent row count")
    count = sum(parallel.row_counts(_samples(tangent, rows), force.device))
    return operator_shift(solver.diag_shift, tangent.matvec, len(force), count, force.device)


def _bounded_minsr(
    solver,
    tangent,
    local_target,
    force,
    parallel,
    counts,
    *,
    block_columns=None,
    gram=None,
    gram_lift=None,
):
    """Exact dual algebra using parameter blocks or tangent products."""
    shift = diagonal_shift(solver.diag_shift)
    rhs = parallel.gather_vector(local_target, counts, prepare=before_collective)
    first = sum(counts[: parallel.rank])

    def lift(vector):
        if gram_lift is not None:
            return before_collective(gram_lift, vector)
        return tangent.adjoint_euclidean(vector[first : first + len(local_target)])

    def primal(vector):
        return tangent.matvec(vector) + shift * vector

    if block_columns is not None:
        gram = before_collective(rhs.new_zeros, (len(rhs), len(rhs)))
        for block in tangent.design_blocks_fn(block_columns):
            columns = parallel.shard_columns(block, counts, prepare=before_collective)
            before_collective(symmetric_gram, columns, out=gram, accumulate=True)
            del columns, block
        parallel.sum_(gram)
    if gram is not None:
        if solver.damping_mode == "relative":
            count = sum(parallel.row_counts(_samples(tangent, len(local_target)), rhs.device))
            shift = before_collective(lambda gram=gram: relative_shift(shift, gram.trace(), count))
        solution, iterations = None, 1
        if isinstance(gram, ColumnGram):
            args = parallel, rhs.device, gram, rhs, shift, solver.tolerance
            if solver.solver == "refine32" or solver.solver == solver.preconditioner == "auto":
                cg = None
                if solver.solver == "auto" and rhs.is_cuda:
                    cg, _ = optional_collective(
                        column_cg_operators, parallel, rhs.device, gram.blocks
                    )
                solution, _ = optional_collective(
                    solve_column_gram,
                    *args,
                    max_steps=solver.max_steps,
                    refine=solver.solver == "refine32",
                    cg=cg,
                )
            if solution is None:
                potri, _ = optional_collective(pivot_operator, parallel, rhs.device, gram.blocks)
                block = gram.blocks[0]
                diagonal = panel_operator(parallel, block, rhs[: len(block)])
                solution, _ = optional_collective(solve_column_gram, *args, potri, diagonal)
            if solution is None:
                gram = before_collective(gram.dense)
        if solution is not None:
            peak, coefficients, square, iterations = solution
        else:
            peak = gram.diagonal().amax()
            coefficients, iterations = solver._solve_replicated(gram, rhs, shift, parallel)
            # In exact arithmetic ||X.T e||² = e.T K e. A formed Gram cannot
            # account for cancellation or roundoff in lifting the coefficients.
            error = gram @ coefficients - rhs
            gram.diagonal().sub_(shift)
            square = error.dot(gram @ error)
        del gram
        vector = lift(coefficients)
        norm = force.norm()
        estimate = square.clamp_min(0).sqrt() / torch.where(norm == 0, 1, norm)
        limit = min(solver.tolerance, 1e-6)
        # The largest singular gain of (X.T X + shift I)^-1 X.T is 1/(2 sqrt(shift)).
        too_large = 2 * shift**0.5 * vector.norm() > (1 + limit) * rhs.norm()
        resolution = torch.finfo(peak.dtype).eps * peak >= shift * limit
        suspect = (square < 0) | (norm == 0) | ~estimate.isfinite() | (estimate >= 0.1 * limit)
        # The fallback performs collectives. All ranks must enter it together.
        metrics = torch.stack(
            (estimate, resolution, too_large | ~vector.isfinite().all(), suspect | ~norm.isfinite())
        )
        proxy, risky, excessive, inaccurate = parallel.max_(metrics).tolist()
        reasons = [
            name
            for name, active in (
                ("requested", solver.verify_blocked_residual),
                ("ridge_resolution", risky),
                ("direction_norm", excessive),
                ("gram_estimate", inaccurate),
            )
            if active
        ]
        reason = "+".join(reasons)
        actual = None
        if reasons:
            measured = relative_norm(primal(vector) - force, force)
            actual = float(parallel.max_(measured))
            # Lifting an accurate dual solve can lose digits through cancellation.
            # Refine the replicated direction against the original operator and RHS.
            if (
                solver.verify_blocked_residual
                and limit < actual < 1
                and not excessive
                and iterations < solver.max_steps
            ):
                refined = conjugate_gradient(
                    primal,
                    force,
                    tolerance=limit,
                    max_steps=solver.max_steps - iterations,
                    initial_guess=vector,
                )
                vector = refined.direction
                iterations += refined.iterations
                actual = relative_residual(primal, vector, force)
                reason += "+primal_cg"
        residual = proxy if actual is None else actual
        solver._check_primal(residual, reason=reason or "estimated")
        return SolveResult(
            vector,
            residual,
            iterations,
            estimated_primal_residual=proxy,
            independently_recomputed_residual=actual,
            residual_check_reason=reason or "estimated",
        )

    if solver.damping_mode == "relative":
        shift = _tangent_shift(solver, tangent, force, parallel)

    def dual_matvec(vector):
        rows = realify_residual(tangent.jvp(lift(vector)))
        return parallel.gather_vector(rows, counts, prepare=before_collective).add(
            vector, alpha=shift
        )

    threshold = 0.9 * min(solver.tolerance, 1e-6)
    if not torch.any(force):
        return SolveResult(torch.zeros_like(force), 0.0, 0)
    solution = conjugate_gradient(
        dual_matvec,
        rhs,
        tolerance=solver.tolerance,
        max_steps=solver.max_steps,
        accept_residual=lambda residual: relative_norm(lift(residual), force) <= threshold,
        reuse_workspace=rhs.is_cuda,
    )
    vector = lift(solution.direction)
    residual = relative_residual(primal, vector, force)
    solver._check_primal(residual)
    return SolveResult(vector, residual, solution.iterations, solution.residual)


class _Metric(Protocol):
    def matvec(self, vector: torch.Tensor, /) -> torch.Tensor: ...


class _Design(Protocol):
    @property
    def n_parameters(self) -> int: ...

    def design_matrix(self) -> torch.Tensor: ...


class _TangentSolver[T](Protocol):
    def solve_tangent(
        self,
        *,
        force: torch.Tensor,
        tangent: T,
        target: torch.Tensor | None,
        parallel: SampleParallel,
        memory_budget_bytes: int | None,
    ) -> SolveResult: ...


class _SolveInputs(TypedDict):
    force: torch.Tensor
    target: torch.Tensor | None
    parallel: NotRequired[SampleParallel]
    memory_budget_bytes: NotRequired[int | None]


@overload
def solve_natural_gradient(
    preconditioner: MatrixFreeSR, *, tangent: _Metric | None, **options: Unpack[_SolveInputs]
) -> SolveResult: ...


@overload
def solve_natural_gradient(
    preconditioner: SR | MinSR, *, tangent: _Design | None, **options: Unpack[_SolveInputs]
) -> SolveResult: ...


@overload
def solve_natural_gradient[T](
    preconditioner: _TangentSolver[T], *, tangent: T, **options: Unpack[_SolveInputs]
) -> SolveResult: ...


def solve_natural_gradient(
    preconditioner,
    *,
    force: torch.Tensor,
    tangent,
    target: torch.Tensor | None,
    parallel: SampleParallel = SampleParallel(),
    memory_budget_bytes: int | None = None,
) -> SolveResult:
    """Solve (G + R) d = force using a built-in or an external tangent solver.

    Never reconstructs a single-state energy RHS. Uses ``QGT.from_design(X, complex_rows=False)``
    with ``euclidean=True`` for MinSR (reusing replicated/sharded/implicit dual solvers),
    dense Cholesky on ``QGT.from_design`` for SR, and true matrix-free CG with ``tangent.matvec``
    (never calling ``tangent.design_matrix()``) for MatrixFreeSR.
    """
    if getattr(preconditioner, "phase_scale", 1.0) != 1.0:
        raise ValueError("phase_scale applies only to a single-state VMC energy target")
    if parallel.group is not None and not coordinated():
        with coordination_scope(parallel, force.device):
            return solve_natural_gradient(
                preconditioner,
                force=force,
                tangent=tangent,
                target=target,
                parallel=parallel,
                memory_budget_bytes=memory_budget_bytes,
            )
    solve = getattr(preconditioner, "solve_tangent", None)
    if solve is not None:
        before_collective(_check_tangent, tangent)

        def external():
            result = solve(
                force=force,
                tangent=tangent,
                target=target,
                parallel=parallel,
                memory_budget_bytes=memory_budget_bytes,
            )
            if not isinstance(result, SolveResult):
                raise TypeError("solve_tangent must return SolveResult")
            vector = result.direction
            if (
                not isinstance(vector, torch.Tensor)
                or vector.shape != force.shape
                or vector.device != force.device
                or vector.dtype != torch.float64
                or vector.layout != torch.strided
                or index(result.iterations) < 0
            ):
                raise ValueError("solve_tangent returned invalid direction or iterations")
            errors = (
                result.residual,
                result.dual_residual,
                result.estimated_primal_residual,
                result.independently_recomputed_residual,
            )
            if (
                result.residual is None
                or any(not isfinite(e) or e < 0 for e in errors if e is not None)
                or not vector.isfinite().all()
            ):
                raise NumericalSolverError(
                    "solve_tangent returned an invalid residual or direction"
                )
            return result

        return before_collective(external)
    if isinstance(preconditioner, MatrixFreeSR):
        before_collective(_check_tangent, tangent)
        shift = _tangent_shift(preconditioner, tangent, force, parallel)

        return preconditioner._solve(tangent.matvec, force.to(torch.float64), shift)

    if isinstance(preconditioner, SR):

        def _check_sr_budget() -> int:
            _check_tangent(tangent)
            budget = preconditioner._budget(memory_budget_bytes)
            p = (
                tangent.n_parameters
                if preconditioner.layer_groups is None and preconditioner.solver is None
                else 0
            )
            peak_design = _design_peak_bytes(tangent, target)
            if 24 * p * p + peak_design > budget:
                raise MemoryError(
                    f"dense SR requires about {24 * p * p + peak_design} bytes "
                    f"(Gram={24 * p * p}, design_peak={peak_design}); limit {budget}"
                )
            return int(budget)

        budget = before_collective(_check_sr_budget)
        X = tangent.design_matrix()
        qgt = QGT.from_design(X, parallel=parallel, complex_rows=False)
        if preconditioner.layer_groups is not None:
            return preconditioner._solve_groups(
                qgt,
                tangent.layout.sizes,
                _samples(tangent, len(X)),
                force.to(torch.float64),
                target,
                budget,
            )
        shift = (
            qgt.relative_shift(preconditioner.diag_shift, _samples(tangent, len(X)))
            if preconditioner.damping_mode == "relative"
            else preconditioner.diag_shift
        )
        if preconditioner.solver == "lsmr":
            return preconditioner._least_squares(qgt, target, budget, shift)
        return qgt.solve(force.to(torch.float64), diag_shift=shift, memory_budget_bytes=budget)

    if isinstance(preconditioner, MinSR):

        def _check_minsr_inputs():
            _check_tangent(tangent)
            if target is None:
                raise ValueError(
                    "MinSR requires an explicit realified Euclidean target y with X^T y = force"
                )
            eff_budget = int(preconditioner._budget(memory_budget_bytes))
            solver = replace(preconditioner, memory_budget_bytes=eff_budget)
            return solver, target.to(torch.float64), eff_budget

        solver, local_target, budget = before_collective(_check_minsr_inputs)
        counts = parallel.row_counts(len(local_target), local_target.device)
        rows = sum(counts)
        peak_design = _design_peak_bytes(tangent, local_target)
        gram_bytes = 24 * rows**2
        parameters = tangent.n_parameters
        cross_shard = rows * ((parameters + parallel.size - 1) // parallel.size)
        dense_operands = 8 * (2 * len(local_target) * parameters + cross_shard)
        block_peak = getattr(tangent, "design_block_peak_bytes", None)
        block_columns = getattr(tangent, "design_block_columns", 0)
        build_per_column = 0
        blocked_peak = budget + 1
        if block_peak is not None:
            build_per_column = block_peak // block_columns
            shard_width = (block_columns + parallel.size - 1) // parallel.size
            exchange = 8 * (2 * len(local_target) * block_columns + rows * shard_width)
            # Only one parameter block and one Gram are live during the accumulation.
            blocked_peak = (
                max(gram_bytes, 8 * rows**2 + max(block_peak, exchange)) + 32 * parameters
            )
        if parallel.group is not None:
            peak_design, dense_operands, blocked_peak, build_per_column, neg_budget = parallel.max_(
                local_target.new_tensor(
                    [peak_design, dense_operands, blocked_peak, build_per_column, -budget],
                    dtype=torch.int64,
                )
            ).tolist()
            budget = -neg_budget
        build_gram = getattr(tangent, "replicated_gram_fn", None)
        if solver._replicated_tangent and build_gram is not None:
            available = budget - 32 * parameters
            gram_lift = None
            if isinstance(build_gram, ReplicatedGram):
                prepared = build_gram.prepare(counts, available)
                gram, gram_lift = (None, None) if prepared is None else prepared
            else:
                gram = build_gram(counts, available)
            if gram is not None:
                return _bounded_minsr(
                    solver,
                    tangent,
                    local_target,
                    force,
                    parallel,
                    counts,
                    gram=gram,
                    gram_lift=gram_lift,
                )
        layout = solver._layout(
            counts, parallel, dense_operands + gram_bytes, budget, device=local_target.device
        )
        gram_storage = 8 * rows * (max(layout.counts) + 11) if layout.sharded else gram_bytes
        dense_peak = max(peak_design, dense_operands + gram_storage)
        if getattr(tangent, "residual_shape", None) is not None and dense_peak > budget:
            if (
                solver._replicated_cholesky
                and block_columns
                and gram_bytes + 32 * parameters <= budget
            ):
                if blocked_peak > budget:
                    available = budget - 32 * parameters - 8 * rows**2
                    block_columns = min(block_columns, available // max(1, build_per_column))
                    if parallel.size > 1:
                        exchange_per_column = 8 * (
                            2 * max(counts) + (rows + parallel.size - 1) // parallel.size
                        )
                        block_columns = min(
                            block_columns, (available - 8 * rows) // max(1, exchange_per_column)
                        )
                if block_columns >= tangent.design_block_min_columns:
                    return _bounded_minsr(
                        solver,
                        tangent,
                        local_target,
                        force,
                        parallel,
                        counts,
                        block_columns=block_columns,
                    )
            if (
                solver.solver not in ("cholesky", "refine32")
                and solver.preconditioner in ("auto", "none")
                and 8 * (10 * rows + 8 * parameters) <= budget
            ):
                return _bounded_minsr(solver, tangent, local_target, force, parallel, counts)
        if peak_design > budget:
            raise MemoryError(
                f"MinSR design matrix construction requires about {peak_design} bytes; limit {budget}"
            )
        X = tangent.design_matrix()
        qgt = QGT.from_design(X, parallel=parallel, complex_rows=False)
        if solver.damping_mode == "relative":
            shift = qgt.relative_shift(solver.diag_shift, _samples(tangent, len(X)))
            solver = replace(solver, damping_mode="absolute", diag_shift=shift)
        return solver.solve_target(qgt, local_target, counts=counts, euclidean=True)

    raise TypeError(
        f"unsupported natural-gradient preconditioner {type(preconditioner).__name__}; "
        "expected SR, MinSR, MatrixFreeSR, or solve_tangent"
    )
