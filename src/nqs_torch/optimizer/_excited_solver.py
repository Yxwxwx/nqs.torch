"""Explicit natural-gradient solver adapter reusing SR, MinSR, and MatrixFreeSR without parallel backends."""

from __future__ import annotations

from dataclasses import replace

import torch

from nqs_torch._precision.failure import (
    NumericalSolverError,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import realify_residual

from . import SR, MatrixFreeSR, MinSR
from ._gram import symmetric_gram
from ._qgt import QGT, diagonal_shift
from .solver import (
    SolveResult,
    conjugate_gradient,
    positive_definite,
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


def _bounded_minsr(solver, tangent, local_target, force, parallel, counts, *, block_columns=None):
    """Exact dual algebra using parameter blocks or tangent products."""
    shift = diagonal_shift(solver.diag_shift)
    rhs = parallel.gather_vector(local_target, counts)
    first = sum(counts[: parallel.rank])

    def lift(vector):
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
        peak = gram.diagonal().amax()
        gram.diagonal().add_(shift)
        coefficients = before_collective(positive_definite, gram, rhs)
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
        actual = relative_residual(primal, vector, force) if reasons else None
        residual = proxy if actual is None else actual
        solver._check_primal(residual, reason=reason or "estimated")
        return SolveResult(
            vector,
            residual,
            1,
            estimated_primal_residual=proxy,
            independently_recomputed_residual=actual,
            residual_check_reason=reason or "estimated",
        )

    def dual_matvec(vector):
        rows = realify_residual(tangent.jvp(lift(vector)))
        return parallel.gather_vector(rows, counts).add(vector, alpha=shift)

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


def _general_minsr(solver, tangent, force, parallel, memory_budget_bytes):
    """Woodbury on the unmodified parameter RHS, with primal refinement and CG fallback."""
    before_collective(_check_tangent, tangent)
    ridge = diagonal_shift(solver.diag_shift)
    budget = solver.memory_budget_bytes
    if budget == "auto":
        if memory_budget_bytes is None:
            raise ValueError("auto MinSR needs a memory budget")
        budget = memory_budget_bytes
    elif memory_budget_bytes is not None:
        budget = min(budget, memory_budget_bytes)
    local = tangent.design_rows_local
    counts = parallel.row_counts(local, force.device)
    p, n = force.numel(), sum(counts)
    peak = max(
        _design_peak_bytes(tangent, None),
        8
        * (
            2 * local * p
            + n * ((p + parallel.size - 1) // parallel.size)
            + 3 * n * n
            + 8 * p
            + 8 * n
        ),
    )
    free = parallel.max_(force.new_tensor([peak - budget, 128 * p - budget], dtype=torch.int64))
    if free[1] > 0:
        raise MemoryError("insufficient workspace for parameter-space CG")

    def apply(v):
        return tangent.matvec(v) + ridge * v

    tol = min(1e-8, solver.tolerance)
    if free[0] <= 0 and solver.gram_storage != "sharded" and solver.solver != "cg":
        design = tangent.design_matrix()
        columns = parallel.shard_columns(design, counts, prepare=before_collective)
        gram = parallel.sum_(before_collective(symmetric_gram, columns))
        del columns
        gram.diagonal().add_(ridge)
        L, info = torch.linalg.cholesky_ex(gram)
        if not parallel.max_(info):
            start = sum(counts[: parallel.rank])
            error = force
            d = torch.zeros_like(force)
            for step in range(1, 4):
                rhs = parallel.gather_vector(design @ error, counts)
                a = torch.cholesky_solve(rhs[:, None], L).flatten()
                projection = parallel.sum_(design.T @ a[start : start + local])
                d.add_((error - projection) / ridge)
                error = force - apply(d)
                residual = float(relative_norm(error, force))
                if residual <= tol:
                    return SolveResult(
                        d,
                        residual,
                        step,
                        independently_recomputed_residual=residual,
                        residual_check_reason="woodbury",
                    )
                if not residual < 1:
                    break
        tangent.release_cache()
        del gram, L, design
    result = conjugate_gradient(
        apply, force, tolerance=tol, max_steps=solver.max_steps, reuse_workspace=force.is_cuda
    )
    return replace(
        result, independently_recomputed_residual=result.residual, residual_check_reason="primal_cg"
    )


def solve_natural_gradient(
    preconditioner,
    *,
    force: torch.Tensor,
    tangent,
    target: torch.Tensor | None,
    parallel: SampleParallel = SampleParallel(),
    memory_budget_bytes: int | None = None,
) -> SolveResult:
    """Solve (G + R) d = force using an existing SR, MinSR, or MatrixFreeSR preconditioner.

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
    if isinstance(preconditioner, MatrixFreeSR):
        before_collective(_check_tangent, tangent)
        shift = diagonal_shift(preconditioner.diag_shift)

        def matvec(v: torch.Tensor) -> torch.Tensor:
            return tangent.matvec(v) + shift * v

        device = force.device
        check = 4 if device.type == "cuda" and preconditioner.max_steps >= 4 else 1
        return conjugate_gradient(
            matvec,
            force.to(torch.float64),
            tolerance=preconditioner.tolerance,
            max_steps=preconditioner.max_steps,
            reuse_workspace=device.type == "cuda",
            check_every=check,
        )

    if isinstance(preconditioner, SR):

        def _check_sr_budget() -> int:
            _check_tangent(tangent)
            budget = (
                preconditioner.memory_budget_bytes
                if memory_budget_bytes is None
                else min(preconditioner.memory_budget_bytes, memory_budget_bytes)
            )
            p = tangent.n_parameters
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
        return qgt.solve(
            force.to(torch.float64),
            diag_shift=preconditioner.diag_shift,
            memory_budget_bytes=budget,
        )

    if isinstance(preconditioner, MinSR):
        if target is None and getattr(tangent, "general_rhs", False):
            return _general_minsr(preconditioner, tangent, force, parallel, memory_budget_bytes)

        def _check_minsr_inputs():
            _check_tangent(tangent)
            if target is None:
                raise ValueError(
                    "MinSR requires an explicit realified Euclidean target y with X^T y = force"
                )
            solver = preconditioner
            if solver.memory_budget_bytes == "auto":
                if memory_budget_bytes is None:
                    raise ValueError(
                        "MinSR(memory_budget_bytes='auto') requires a MemoryPolicy on MultiState"
                    )
                solver = replace(solver, memory_budget_bytes=memory_budget_bytes)
            elif memory_budget_bytes is not None:
                solver = replace(
                    solver,
                    memory_budget_bytes=min(solver.memory_budget_bytes, memory_budget_bytes),
                )
            eff_budget = int(solver.memory_budget_bytes)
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
                solver.solver != "cholesky"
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
        if not getattr(tangent, "refine_primal", False):
            return solver.solve_target(qgt, local_target, counts=counts, euclidean=True)

        # A tiny force can be the difference of large lifted terms. Check the
        # actual RHS even if the reconstructed X.T @ y passed its own check.
        ridge = diagonal_shift(solver.diag_shift)
        try:
            result = solver.solve_target(qgt, local_target, counts=counts, euclidean=True)
        except NumericalSolverError:
            if not solver._replicated_cholesky:
                raise
        else:
            residual = relative_residual(
                lambda d: qgt.matvec(d, diag_shift=ridge), result.direction, force
            )
            if residual <= min(1e-8, solver.tolerance):
                return replace(result, residual=residual)
            del result
        del X, qgt
        refined = _general_minsr(solver, tangent, force, parallel, budget)
        return replace(
            refined, residual_check_reason=f"target_refinement:{refined.residual_check_reason}"
        )

    raise TypeError(
        f"unsupported natural-gradient preconditioner {type(preconditioner).__name__}; "
        "expected SR, MinSR, or MatrixFreeSR"
    )
