"""Covariance, damping, residuals and scaled directions for SR and MinSR."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF
from nqs_torch.optimizer import QGT, SR, MatrixFreeSR, MinSR
from nqs_torch.optimizer._excited_solver import _bounded_minsr
from nqs_torch.optimizer._gram import implicit_dual_solve
from nqs_torch.optimizer.solver import conjugate_gradient, pipelined_conjugate_gradient
from nqs_torch.sampler import SampleBatch
from nqs_torch.vqs import MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate


def test_minsr_reports_diagonal_resolution_on_factorization_failure():
    design = torch.full((2, 1), 2.0**25, dtype=torch.float64)
    qgt = QGT.from_design(design, complex_rows=False)
    with pytest.raises(RuntimeError, match=r"pivot 2 .*spacing 2\.500e-01"):
        MinSR(diag_shift=0.001).solve_target(qgt, design.new_tensor([1, -1]), euclidean=True)


def test_dense_solvers_against_complex_numpy_covariance():
    from nqs_torch.optimizer.solver import relative_residual

    x = torch.ones(3, dtype=torch.float64)
    assert relative_residual(lambda v: v, x, torch.zeros_like(x)) == x.norm().item()
    # The nonzero dual RHS is orthogonal to the Jacobian, so the primal force is zero.
    jacobian = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]], dtype=torch.float64)
    weight = torch.full((4,), 0.25, dtype=torch.float64)
    energy = torch.tensor([0.5, 0.5, -0.5, -0.5], dtype=torch.float64)
    zero_force = MinSR(0.05, solver="cg", tolerance=1e-12).solve(QGT(jacobian, weight), energy)
    torch.testing.assert_close(zero_force.direction, torch.zeros(1, dtype=torch.float64))
    assert zero_force.dual_residual is not None and zero_force.dual_residual <= 1e-12
    rng = np.random.default_rng(861)
    derivatives = rng.normal(size=(9, 7)) + 1j * rng.normal(size=(9, 7))
    weights = rng.uniform(size=9)
    weights /= weights.sum()
    centered = derivatives - weights @ derivatives
    values = rng.normal(size=9) + 1j * rng.normal(size=9)
    residual = values - weights @ values
    expected_metric = (centered.conj().T * weights) @ centered
    force = 2 * ((centered.conj().T * weights) @ residual).real
    diagonal_shift = 0.17
    reference = np.linalg.solve(expected_metric.real + diagonal_shift * np.eye(7), force)
    qgt = QGT(torch.from_numpy(derivatives), torch.from_numpy(weights))
    target = torch.from_numpy(residual)
    torch.testing.assert_close(qgt.dense(), torch.from_numpy(expected_metric.real))
    torch.testing.assert_close(qgt.force(target), torch.from_numpy(force))
    # A singleton column must stay a column under sample and parameter weighting.
    torch.testing.assert_close(qgt.force(target[:, None]), torch.from_numpy(force[:, None]))
    with pytest.raises(ValueError, match="one row per sample"):
        qgt.realify(target[None, :])
    vectors = derivatives.real.T[:, :2]
    regularized = expected_metric.real + 0.3 * np.diag(expected_metric.real.diagonal())
    torch.testing.assert_close(
        qgt.matvec(torch.from_numpy(vectors), diag_scale=0.3),
        torch.from_numpy(regularized @ vectors),
    )
    for result in (
        qgt.solve(qgt.force(target), diag_shift=diagonal_shift),
        MinSR(diag_shift=diagonal_shift).solve(qgt, target),
    ):
        torch.testing.assert_close(result.direction, torch.from_numpy(reference))
        assert result.residual < 1e-12


def test_dense_minsr_elides_only_exactly_zero_phase_derivatives():
    class SignedModel(torch.nn.Module):
        def __init__(self, slope):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor([0.2, -0.1], dtype=torch.float64))
            self.slope = slope

        def forward(self, x):
            real = x.to(self.theta.dtype) @ self.theta
            phase = x[:, 0].double() * torch.pi + self.slope * self.theta[1] * x[:, 1]
            return torch.complex(real, phase)

    x = torch.tensor([[0, 1], [1, 0], [1, 1], [0, 0]]).repeat(128, 1)
    weights = torch.arange(1, len(x) + 1, dtype=torch.float64)
    weights /= weights.sum()
    values = torch.complex(x[:, 0].double(), x[:, 1].double())
    estimate = MonteCarloEstimate(SampleBatch(x), values, weights, (weights * values).sum())
    solver = MinSR(0.1)
    for slope in (0.0, 1e-18, 0.4):
        deriv = LogDerivatives(SignedModel(slope), x, chunk_size=128)
        qgt, counts = solver._dense_qgt(deriv, estimate, SampleParallel())
        assert counts == (len(x) * (1 if slope == 0 else 2),)
        full = QGT(deriv.jacobian(), weights)
        target = estimate.centered_values
        expected = full.solve(full.force(target), diag_shift=0.1)
        actual = solver.solve(qgt, target, counts=counts)
        torch.testing.assert_close(actual.direction, expected.direction, atol=1e-12, rtol=1e-12)


def test_dense_minsr_chunks_derivatives_within_the_solve_budget():
    class ComplexLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.zeros(64, dtype=torch.float64))

        def forward(self, x):
            features = x.to(self.theta.dtype)
            return torch.complex(features @ self.theta, features.flip(1) @ self.theta)

    rng = np.random.default_rng(291843)
    x = rng.integers(0, 2, size=(17, 64))
    weights = rng.random(len(x))
    weights /= weights.sum()
    values = rng.normal(size=len(x)) + 1j * rng.normal(size=len(x))
    centered = values - weights @ values
    jac = x + 1j * x[:, ::-1]
    jac -= weights @ jac
    metric = (jac.conj().T * weights) @ jac
    force = 2 * (jac.conj().T @ (weights * centered)).real
    expected = np.linalg.solve(metric.real + 0.1 * np.eye(x.shape[1]), force)
    estimate = MonteCarloEstimate(
        SampleBatch(torch.from_numpy(x)),
        torch.from_numpy(values),
        torch.from_numpy(weights),
        torch.tensor(weights @ values),
    )
    # The full jacrev batch exceeds this cap. The retained Jacobian, a
    # derivative chunk and the subsequent sample-space solve fit in stages.
    budget = 48 * x.size + 24 * (2 * len(x)) ** 2
    options = dict(chunk_size=len(x), parallel=SampleParallel())
    model = ComplexLinear()
    result = MinSR(0.1, memory_budget_bytes=budget)._direction_with_force(
        model, estimate, **options
    )
    assert result is not None
    solve, actual_force = result
    torch.testing.assert_close(actual_force, torch.from_numpy(force))
    torch.testing.assert_close(solve.direction, torch.from_numpy(expected))
    with pytest.raises(MemoryError, match="limit"):
        MinSR(0.1, memory_budget_bytes=budget - 1)._direction_with_force(model, estimate, **options)


def test_nn_derivatives_and_streamed_sr_agree():
    torch.manual_seed(862)
    vacuum, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(vacuum, occupied)] * 4, sector={0: 2})
    x = space.index.unrank(torch.arange(6))
    model = NNBF(space, hidden_sizes=(2,), n_determinants=2, complex_phase=True)
    derivatives = LogDerivatives(model, x, chunk_size=2)
    vector = torch.randn(derivatives.n_parameters, dtype=torch.float64)
    matrix = derivatives.jacobian()
    torch.testing.assert_close(derivatives.jvp(vector), matrix @ vector.to(matrix.dtype))
    derivatives.prepare(1 << 20)
    torch.testing.assert_close(derivatives.jvp(vector), matrix @ vector.to(matrix.dtype))
    weights = torch.arange(1, 7, dtype=torch.float64) / 21
    values = torch.linspace(-1, 1, 6, dtype=torch.float64) * (1 + 2j)
    mean = weights.to(values.dtype) @ values
    estimate = MonteCarloEstimate(SampleBatch(x), values, weights, mean)
    target = QGT(matrix, weights).force(values - mean)
    torch.testing.assert_close(flatten(derivatives.adjoint(values)), (matrix.mH @ values).real)
    gradient = target.split([p.numel() for p in model.parameters()])
    parallel = SampleParallel()
    results = [
        solver.direction(model, estimate, gradient, chunk_size=2, parallel=parallel)
        for solver in (SR(0.1), MinSR(0.1), MatrixFreeSR(0.1, tolerance=1e-9))
    ]
    for result in results:
        torch.testing.assert_close(result.direction, results[0].direction, atol=1e-8, rtol=1e-7)
        assert result.residual < 1e-9
    torch.testing.assert_close(flatten(gradient), target)
    with pytest.raises(MemoryError, match="budget|limit"):
        MinSR(memory_budget_bytes=8).direction(
            model, estimate, gradient, chunk_size=2, parallel=parallel
        )

    # Hooks can change the differentiated function even on a built-in NNBF.
    # This forward returns a Tensor, while the hook overload also allows dictionary outputs.
    with model.register_forward_hook(lambda _module, _args, logs: 0.5 * logs):  # pyright: ignore[reportOperatorIssue]
        hooked = LogDerivatives(model, x, chunk_size=2)
        hooked.prepare(1 << 20)
        torch.testing.assert_close(hooked.jvp(vector), 0.5 * (matrix @ vector.to(matrix.dtype)))
        metric = QGT(0.5 * matrix, weights)
        expected = MinSR(0.1).solve(metric, values - mean)
        actual = MinSR(0.1).direction(
            model, estimate, tuple(g * 0.5 for g in gradient), chunk_size=2, parallel=parallel
        )
        fused_result = MinSR(0.1)._direction_with_force(
            model, estimate, chunk_size=2, parallel=parallel
        )
        assert fused_result is not None
        fused, force = fused_result
        torch.testing.assert_close(actual.direction, expected.direction)
        torch.testing.assert_close(fused.direction, expected.direction)
        torch.testing.assert_close(force, 0.5 * target)

    class MaskedWavefunction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))

        def forward(self, x):
            mask = x[:, 0] == 1
            real = (self.theta[0] * x[:, 1]).clone()
            real[mask] += self.theta[1]
            return torch.complex(real, self.theta[1] * x[:, -1])

    masked = LogDerivatives(MaskedWavefunction(), x, chunk_size=4)
    exact = torch.stack((x[:, 1], x[:, 0] + 1j * x[:, -1]), dim=1).to(torch.complex128)
    torch.testing.assert_close(masked.jacobian(), exact)


def test_coalesced_centers_keep_the_weighted_complex_minsr_direction():
    x = torch.tensor([[0], [1], [0], [2], [1]])
    weights = torch.tensor([1.0, 2.0, 3.0, 1.0, 4.0], dtype=torch.float64) / 11
    e = torch.tensor([1j, 0.5, 3 - 1j, 7j, -2j], dtype=torch.complex128)
    mean = (e * weights).sum()
    estimate = MonteCarloEstimate(SampleBatch(x), e, weights, mean)
    grouped = estimate.for_derivatives
    parameters = torch.tensor([[1, 0.4j], [0.5, 2j], [2 - 1j, 0]], dtype=e.dtype)
    full = QGT(parameters[x[:, 0]], weights)
    compressed = QGT(parameters[grouped.samples.configurations[:, 0]], grouped.weights)
    solver = MinSR(diag_shift=0.1)
    expected = solver.solve(full, e - mean).direction
    actual = solver.solve(compressed, grouped.centered_values).direction
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=1e-12)


def test_constant_local_energy_has_exactly_zero_force_after_grouping():
    groups = ("U1Fermi",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 4, sector={0: 2})
    model = NNBF(space, hidden_sizes=(3,), complex_phase=True)
    x = space.index.unrank(torch.arange(6)).repeat_interleave(43, dim=0)
    state = MCState(model, sampler=None)
    energy = -74.9628016459653 + 0.13j

    def constant(H, model, x, *, generator):
        return torch.full((len(x),), energy, dtype=torch.complex128)

    estimate = state.estimate(None, estimator=constant, samples=SampleBatch(x))
    _, gradient = state.expectation_gradient(estimate)
    result = MinSR(0.05).direction(
        model, estimate.for_derivatives, gradient, chunk_size=8, parallel=SampleParallel()
    )
    assert estimate.mean.item() == energy
    assert not estimate.for_derivatives.centered_values.any()
    assert not flatten(gradient).any() and not result.direction.any() and result.residual == 0


@pytest.mark.parametrize("solver", [SR, MinSR, MatrixFreeSR])
def test_invalid_damping_mode(solver):
    with pytest.raises(ValueError, match="damping_mode"):
        solver(damping_mode="invalid")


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
