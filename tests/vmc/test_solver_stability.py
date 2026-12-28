"""Residual rejection and small-force scaling in natural gradient solvers."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.distributed import SampleParallel
from nqs_torch.optimizer import QGT, MinSR
from nqs_torch.optimizer._excited_solver import _bounded_minsr
from nqs_torch.optimizer._gram import implicit_dual_solve
from nqs_torch.optimizer.solver import conjugate_gradient, pipelined_conjugate_gradient


def test_minsr_checks_lifted_direction_on_badly_scaled_rows():
    x = torch.tensor(
        [
            [-3761.451764142931, -803.6736752022855],
            [-3677.7158320914596, -5658.108282140271],
            [5202.845910422507, 1363.715350029826],
            [2236.321685811884, 5098.066607312728],
        ],
        dtype=torch.float64,
    )
    y = x.new_tensor(
        [1.7616098745136384, -0.7179265803716424, -0.7876182344278679, -0.25606505971412785]
    )
    solver = MinSR(diag_shift=0.001, tolerance=1e-10)
    with pytest.raises(NumericalSolverError, match="primal residual"):
        solver.solve_target(QGT.from_design(x, complex_rows=False), y, euclidean=True)

    calls = []

    def blocked(mat, method):
        def mv(v):
            calls.append(True)
            return mat.T @ (mat @ v)

        tangent = SimpleNamespace(
            design_blocks_fn=lambda n: mat.split(n, dim=1),
            matvec=mv,
            adjoint_euclidean=lambda v: mat.T @ v,
        )
        return _bounded_minsr(
            method, tangent, y, mat.T @ y, SampleParallel(), (4,), block_columns=1
        )

    with pytest.raises(NumericalSolverError, match="ridge_resolution"):
        blocked(x, solver)
    assert len(calls) == 1
    clean = blocked(x / 1e4, solver)
    assert (
        clean.estimated_primal_residual is not None
        and clean.independently_recomputed_residual is None
    )
    verified = blocked(x / 1e4, replace(solver, verify_blocked_residual=True))
    assert len(calls) == 2 and verified.residual_check_reason == "requested"
    assert verified.independently_recomputed_residual == verified.residual
    torch.testing.assert_close(clean.direction, verified.direction)
    refined = blocked(x, replace(solver, verify_blocked_residual=True))
    assert refined.residual_check_reason and "primal_cg" in refined.residual_check_reason
    assert 1 < refined.iterations <= solver.max_steps
    assert refined.independently_recomputed_residual == refined.residual <= solver.tolerance
    matrix = x.T @ x + solver.diag_shift * torch.eye(2, dtype=x.dtype)
    torch.testing.assert_close(
        refined.direction, torch.linalg.solve(matrix, x.T @ y), rtol=1e-9, atol=1e-15
    )
    with pytest.raises(NumericalSolverError):
        blocked(x, replace(solver, verify_blocked_residual=True, max_steps=1))


def test_tiny_nonzero_force_survives_cg_and_implicit_minsr():
    tangent = SimpleNamespace(adjoint_euclidean=lambda v: v, matvec=lambda v: v, jvp=lambda v: v)
    for scale in (1e-200, 1e-315, 1e200):
        rhs = torch.tensor([scale, -scale], dtype=torch.float64)
        original = rhs.clone()
        for cg in (conjugate_gradient, pipelined_conjugate_gradient):
            result = cg(lambda v: v, rhs)
            assert torch.equal(result.direction, original) and result.iterations == 1
        dual, steps, _ = implicit_dual_solve(
            rhs.new_zeros((2, 2)), rhs, 1.0, SampleParallel(), tolerance=1e-8, max_steps=2
        )
        assert steps == 1 and torch.equal(dual, original)
        if scale != 1e-315:
            implicit = _bounded_minsr(
                MinSR(diag_shift=1, solver="cg"), tangent, rhs, rhs, SampleParallel(), (2,)
            )
            torch.testing.assert_close(implicit.direction, original / 2, atol=0, rtol=1e-12)
        assert torch.equal(rhs, original)
