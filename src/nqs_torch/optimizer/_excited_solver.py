"""Explicit natural-gradient solver adapter reusing SR, MinSR, and MatrixFreeSR without parallel backends."""

from __future__ import annotations

from dataclasses import replace

import torch

from nqs_torch._precision.failure import before_collective, coordinated, coordination_scope
from nqs_torch.distributed import SampleParallel

from . import SR, MatrixFreeSR, MinSR
from ._qgt import QGT, diagonal_shift
from .solver import SolveResult, conjugate_gradient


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
            peak_design = _design_peak_bytes(tangent, target)
            if peak_design > eff_budget:
                raise MemoryError(
                    f"MinSR design matrix construction requires about {peak_design} bytes; "
                    f"limit {eff_budget}"
                )
            return solver, target

        solver, local_target = before_collective(_check_minsr_inputs)
        X = tangent.design_matrix()
        qgt = QGT.from_design(X, parallel=parallel, complex_rows=False)
        return solver.solve_target(qgt, local_target.to(torch.float64), euclidean=True)

    raise TypeError(
        f"unsupported natural-gradient preconditioner {type(preconditioner).__name__}; "
        "expected SR, MinSR, or MatrixFreeSR"
    )
