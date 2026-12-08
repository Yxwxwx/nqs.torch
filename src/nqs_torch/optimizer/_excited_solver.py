"""Explicit natural-gradient solver adapter reusing SR, MinSR, and MatrixFreeSR without parallel backends."""

from __future__ import annotations

from dataclasses import replace

import torch

from nqs_torch.distributed import SampleParallel

from . import SR, MatrixFreeSR, MinSR
from ._qgt import QGT, diagonal_shift
from .solver import SolveResult, conjugate_gradient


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
    dense Cholesky on ``QGT.from_design`` for SR, and matrix-free CG with ``tangent.matvec``
    for MatrixFreeSR.
    """
    if tangent is None:
        raise ValueError("natural-gradient solve requires tangent=AmplitudeTangentOperator")

    if isinstance(preconditioner, MatrixFreeSR):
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
        budget = (
            preconditioner.memory_budget_bytes
            if memory_budget_bytes is None
            else min(preconditioner.memory_budget_bytes, memory_budget_bytes)
        )
        p = tangent.n_parameters
        design_bytes = 0 if target is None else int(len(target)) * p * 8
        if 24 * p * p + design_bytes > budget:
            raise MemoryError(
                f"dense SR requires about {24 * p * p + design_bytes} bytes; limit {budget}"
            )
        X = tangent.design_matrix()
        qgt = QGT.from_design(X, parallel=parallel, complex_rows=False)
        return qgt.solve(
            force.to(torch.float64),
            diag_shift=preconditioner.diag_shift,
            memory_budget_bytes=budget,
        )

    if isinstance(preconditioner, MinSR):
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
                solver, memory_budget_bytes=min(solver.memory_budget_bytes, memory_budget_bytes)
            )
        eff_budget = int(solver.memory_budget_bytes)
        design_bytes = int(len(target)) * tangent.n_parameters * 8
        if design_bytes > eff_budget:
            raise MemoryError(
                f"MinSR design matrix requires about {design_bytes} bytes; limit {eff_budget}"
            )
        X = tangent.design_matrix()
        qgt = QGT.from_design(X, parallel=parallel, complex_rows=False)
        return solver.solve_target(qgt, target.to(torch.float64), euclidean=True)

    raise TypeError(
        f"unsupported natural-gradient preconditioner {type(preconditioner).__name__}; "
        "expected SR, MinSR, or MatrixFreeSR"
    )
