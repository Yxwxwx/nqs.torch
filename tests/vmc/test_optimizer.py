"""Dense and matrix-free natural gradients for real coordinates and complex ψ."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF
from nqs_torch.optimizer import QGT, SR, BoundedSGD, MatrixFreeSR, MinSR
from nqs_torch.sampler import ExactSampler, SampleBatch
from nqs_torch.vqs import MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate

from . import required


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_bounded_sgd_preserves_direction_and_restores_cap(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device is unavailable")
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.complex128, device=device))
    q = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64, device=device))
    opt = BoundedSGD([{"params": [p]}, {"params": [q], "lr": 0.5}], lr=1.0, max_displacement=1.0)
    p.grad = p.new_tensor([3e200 + 4e200j])
    q.grad = q.new_tensor([4e200])
    scale = 1.0 / np.sqrt(29)
    opt.step()
    torch.testing.assert_close(p, p.new_tensor([-(3 + 4j) * scale]), atol=1e-14, rtol=0)
    torch.testing.assert_close(q, q.new_tensor([-2 * scale]), atol=1e-14, rtol=0)
    assert torch.equal(p.grad, p.new_tensor([3e200 + 4e200j]))
    assert torch.equal(q.grad, q.new_tensor([4e200]))
    assert opt.last_displacement is not None
    assert opt.last_displacement["clipped_steps"] == 1
    restored = BoundedSGD([{"params": [p]}, {"params": [q]}], lr=0.1, max_displacement=2.0)
    restored.load_state_dict(deepcopy(opt.state_dict()))
    assert restored.last_displacement == opt.last_displacement
    assert [group["lr"] for group in restored.param_groups] == [1.0, 0.5]
    assert restored.param_groups[0]["max_displacement"] == 1.0
    empty = torch.nn.Parameter(q.new_empty(0))
    empty.grad = empty.new_empty(0)
    restored.add_param_group({"params": [empty]})

    p.grad = p.new_tensor([0.25j])
    q.grad = q.new_tensor([0.5])
    p_ref, q_ref = (torch.nn.Parameter(t.detach().clone()) for t in (p, q))
    p_ref.grad, q_ref.grad = p.grad.clone(), q.grad.clone()
    torch.optim.SGD([{"params": [p_ref]}, {"params": [q_ref], "lr": 0.5}], lr=1.0).step()
    restored.step()
    assert torch.equal(p, p_ref) and torch.equal(q, q_ref)
    assert restored.last_displacement is not None
    assert restored.last_displacement["clipped_steps"] == 1

    q.grad = q.new_tensor([1e200])
    too_small = BoundedSGD([q], lr=1.0, max_displacement=1e-300)
    before = q.detach().clone()
    with pytest.raises(RuntimeError, match="unrepresentable scale"):
        too_small.step()
    assert torch.equal(q, before) and too_small.last_displacement is None
    q.grad = q.new_tensor([1e300])
    too_small_rate = BoundedSGD([q], lr=1e-100, max_displacement=1e-100)
    with pytest.raises(RuntimeError, match="unrepresentable scale or learning rate"):
        too_small_rate.step()
    assert torch.equal(q, before) and too_small_rate.last_displacement is None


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
    options = dict(chunk_size=2, parallel=SampleParallel())
    results = [
        solver.direction(model, estimate, gradient, **options)
        for solver in (SR(0.1), MinSR(0.1), MatrixFreeSR(0.1, tolerance=1e-9))
    ]
    for result in results:
        torch.testing.assert_close(result.direction, results[0].direction, atol=1e-8, rtol=1e-7)
        assert result.residual < 1e-9
    torch.testing.assert_close(flatten(gradient), target)
    with pytest.raises(MemoryError, match="budget|limit"):
        MinSR(memory_budget_bytes=8).direction(model, estimate, gradient, **options)

    # Hooks can change the differentiated function even on a built-in NNBF.
    # This forward returns a Tensor, while the hook overload also allows dictionary outputs.
    with model.register_forward_hook(lambda _module, _args, logs: 0.5 * logs):  # pyright: ignore[reportOperatorIssue]
        hooked = LogDerivatives(model, x, chunk_size=2)
        hooked.prepare(1 << 20)
        torch.testing.assert_close(hooked.jvp(vector), 0.5 * (matrix @ vector.to(matrix.dtype)))
        metric = QGT(0.5 * matrix, weights)
        expected = MinSR(0.1).solve(metric, values - mean)
        actual = MinSR(0.1).direction(model, estimate, tuple(g * 0.5 for g in gradient), **options)
        fused_result = MinSR(0.1)._direction_with_force(model, estimate, **options)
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


@pytest.mark.parametrize("complex_phase", [False, True])
def test_factored_minsr_matches_the_materialized_nnbf_jacobian(complex_phase, monkeypatch):
    torch.manual_seed(53)
    empty, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(empty, occupied)] * 5, sector={0: 2})
    x = space.index.unrank(torch.arange(10))
    model = NNBF(space, hidden_sizes=(5, 3), complex_phase=complex_phase)
    weights = torch.arange(1, 11, dtype=torch.float64) / 55
    values = torch.linspace(-1, 1, 10, dtype=torch.float64)
    if complex_phase:
        values = torch.complex(values, (3 * values).cos())
    mean = (weights * values).sum()
    estimate = MonteCarloEstimate(SampleBatch(x), values, weights, mean)
    derivatives = LogDerivatives(model, x, chunk_size=4)
    jacobian = derivatives.jacobian()
    if complex_phase:
        # Shared hidden layers make the amplitude-phase cross terms nonzero.
        assert (jacobian.real @ jacobian.imag.T).norm() > 0.01
    metric = QGT(jacobian, weights)
    force = metric.force(values - mean)
    gradient = force.split([p.numel() for p in model.parameters()])
    solver = MinSR(0.12)
    expected = solver.solve(metric, values - mean)

    def recompute_derivatives(*_args, **_kwargs):
        pytest.fail("FP64 NNBF products should reuse the factors already formed for MinSR")

    monkeypatch.setattr(LogDerivatives, "jvp", recompute_derivatives)
    monkeypatch.setattr(LogDerivatives, "adjoint", recompute_derivatives)
    actual = solver.direction(model, estimate, gradient, chunk_size=4, parallel=SampleParallel())
    fused_result = solver._direction_with_force(
        model, estimate, chunk_size=4, parallel=SampleParallel()
    )
    assert fused_result is not None
    fused, actual_force = fused_result
    torch.testing.assert_close(actual_force, force, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(actual.direction, expected.direction, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(fused.direction, expected.direction, atol=1e-10, rtol=1e-9)
    assert actual.residual < 1e-10 and fused.residual < 1e-10


@pytest.mark.parametrize("complex_phase,budget_mib", [(False, 23), (True, 75)])
def test_cpu_minsr_tiles_factor_products_under_a_tight_workspace(complex_phase, budget_mib):
    _check_tiled_factor_minsr("cpu", complex_phase, budget_mib)


@pytest.mark.gpu
def test_wide_gram_panel_roundoff_retries_and_workspace():
    from nqs_torch._dispatch import use_wide_gram
    from nqs_torch.linalg import _symmetric_gram

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.linalg.products import wide_gram

    rng = torch.Generator(device="cuda").manual_seed(563)
    x = torch.randn(449, 65544, device="cuda", dtype=torch.float64, generator=rng)[:, 1:65538]
    x[:3].zero_()
    # A nonzero product entirely below the radix grid must survive the FP64 retry.
    x[1, 0], x[1, 3], x[2, 3] = 1, 2.0**-240, 1
    x[3] *= 2.0**460
    x[4] *= 2.0**-460
    x[5, 1::2] = -x[5, :-1:2]
    x[6].fill_(1)
    assert use_wide_gram(x) and wide_gram(x, 1) is None
    norm = torch.linalg.vector_norm(x, dim=1)
    norm[0] = 1
    ref = (x / norm[:, None]) @ (x / norm[:, None]).T
    full = x[:9].cpu().numpy().astype(np.longdouble)
    exact = (full @ full.T).astype(np.float64)
    for budget in (48 << 20, 256 << 20):
        gram = _symmetric_gram(x, workspace=budget)
        assert torch.equal(gram, gram.T) and gram[1, 2] == 2.0**-240
        scaled = gram / norm[:, None] / norm[None, :]
        torch.testing.assert_close(scaled, ref, rtol=0, atol=5e-13)
        expected = gram.new_tensor(exact) / norm[:9, None] / norm[None, :9]
        torch.testing.assert_close(scaled[:9, :9], expected, rtol=0, atol=5e-14)
    x[-1, 0] = float("inf")
    result = required(wide_gram(x, 48 << 20))
    torch.testing.assert_close(result[-1], x @ x[-1], rtol=0, atol=0, equal_nan=True)


@pytest.mark.gpu
def test_wide_gram_strided_tail_and_native_fallback(monkeypatch):
    from nqs_torch import _native
    from nqs_torch._dispatch import initial_moment_scope, use_wide_gram
    from nqs_torch.linalg import _symmetric_gram

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = _native.native_operator(device, "syrk_lower_")
    if kernel is None:
        pytest.skip("optional cuBLAS bindings unavailable")
    rng = torch.Generator(device=device).manual_seed(461)
    x = torch.randn(1025, 65544, dtype=torch.float64, device=device, generator=rng)[:, :65539]
    x[-1].zero_()
    expected = x @ x.T
    calls = []

    def lower(out, rows):
        calls.append(rows.shape)
        out.fill_(float("nan"))
        kernel(out, rows)

    monkeypatch.setattr(_native, "native_operator", lambda *_: lower)
    with initial_moment_scope(True):
        assert not use_wide_gram(x)
    assert not use_wide_gram(x.T)
    result = _symmetric_gram(x)
    assert calls == [x.shape]
    assert torch.equal(result, result.T)
    torch.testing.assert_close(result, expected, atol=1e-9, rtol=2e-12)
    # Small wide designs use triangular tiles, without a second square allocation.
    rows = x[:703]
    ref = expected[:703, :703]
    torch.testing.assert_close(_symmetric_gram(rows), ref, atol=1e-9, rtol=2e-12)
    out = torch.full_like(ref, 0.5)
    assert _symmetric_gram(rows, out=out, accumulate=True) is out
    torch.testing.assert_close(out, ref + 0.5, atol=1e-9, rtol=2e-12)
    assert calls == [x.shape]
    if torch.cuda.get_device_properties(device).multi_processor_count == 114:
        for n in (961, 1024):
            # Non-contiguous design, short GEMM tail and a dirty upper triangle.
            split = _symmetric_gram(x[:n])
            assert calls[-1] == (928, x.shape[1])
            assert torch.equal(split, split.T)
            torch.testing.assert_close(split, expected[:n, :n], atol=1e-9, rtol=2e-12)
    monkeypatch.setattr(_native, "native_operator", lambda *_: None)
    torch.testing.assert_close(_symmetric_gram(x), expected, atol=1e-9, rtol=2e-12)


@pytest.mark.gpu
def test_cuda_minsr_tiles_factor_products_under_a_tight_workspace():
    for complex_phase, budget_mib in ((False, 23), (True, 75)):
        _check_tiled_factor_minsr("cuda", complex_phase, budget_mib)
    _check_tiled_factor_minsr("cuda", False, 16, rows=479, hidden=9, seed=5260)


def _check_tiled_factor_minsr(device, complex_phase, budget_mib, *, rows=687, hidden=4, seed=4388):
    torch.manual_seed(seed)
    empty, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(empty, occupied)] * 12, sector={0: 4})
    x = space.index.unrank(torch.arange(495)).repeat((2, 1))[:rows].to(device)
    model = NNBF(space, hidden_sizes=(hidden,), complex_phase=complex_phase, n_determinants=2).to(
        device
    )
    weights = torch.linspace(0.6, 2.1, len(x), dtype=torch.float64, device=device)
    weights /= weights.sum().item()
    values = torch.linspace(-0.6, 0.8, len(x), dtype=torch.float64, device=device)
    if complex_phase:
        values = torch.complex(values, (3 * values).cos())
    mean = (weights * values).sum()
    estimate = MonteCarloEstimate(SampleBatch(x), values, weights, mean)
    options = dict(chunk_size=64, parallel=SampleParallel())
    dense_result = MinSR(0.06)._direction_with_force(model, estimate, **options)
    assert dense_result is not None
    dense, dense_force = dense_result
    budget = budget_mib << 20
    resident = 0
    if device == "cuda":
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    limited = MinSR(0.06, memory_budget_bytes=budget)
    tiled_result = limited._direction_with_force(model, estimate, **options)
    if device == "cuda":
        torch.cuda.synchronize()
        workspace = torch.cuda.max_memory_allocated() - resident
        assert workspace <= budget, f"{workspace} workspace bytes exceed the {budget}-byte cap"
    assert tiled_result is not None
    tiled, tiled_force = tiled_result
    torch.testing.assert_close(tiled_force, dense_force, atol=2e-11, rtol=2e-10)
    torch.testing.assert_close(tiled.direction, dense.direction, atol=5e-10, rtol=3e-9)
    assert tiled.residual < 1e-8


def test_vmc_limit_credits_only_idle_public_segments(monkeypatch):
    from nqs_torch import memory

    device = torch.device("cuda:1")
    idle = dict(device=1, active_size=0, total_size=600, segment_pool_id=(0, 0))
    segments = [
        idle,
        dict(idle, active_size=1),
        dict(idle, device=0),
        dict(idle, segment_pool_id=(0, 1)),
    ]
    monkeypatch.setattr(memory, "available_memory", lambda *_: 400)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    def fraction(selected):
        assert selected == device
        return 1.0

    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", fraction)
    monkeypatch.setattr(memory, "is_nvidia", lambda _: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *, include_traces: segments)
    auto = memory.MemoryPolicy()
    assert auto._limit(device, 100, reuse_segments=True) == 1000
    assert auto._limit(torch.device("cuda"), 100, reuse_segments=True) == 1000
    assert auto._limit(device, 100) == 460
    assert memory.MemoryPolicy(800)._limit(device, 100, reuse_segments=True) == 800
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    assert auto._limit(device, 100, reuse_segments=True) == 460
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda _: 0.5)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=1000)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 300)
    assert auto._limit(device, 100) == 280
    # Lower the process ceiling to 500 with 600 idle and 200 live pool bytes.
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 800)
    assert auto._limit(device, 100) == 100
    assert auto._limit(device, 100, reuse_segments=True) == 370
    assert memory.MemoryPolicy(800)._limit(device, 100, reuse_segments=True) == 400
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 1200)
    assert auto._limit(device, 100, reuse_segments=True) == 100


def test_memory_policy_preserves_the_vmc_update_and_sampler_rng():
    from nqs_torch import HamiltonianDriver
    from nqs_torch.estimator import LocalEnergyEstimator
    from nqs_torch.memory import MemoryPolicy

    d = HamiltonianDriver()
    d.set_symmetry_groups()
    d.initialize_system(1)
    d.ghamil = d.get_custom_hamiltonian(
        [[(d.Q(), 2)]], [{"": np.eye(2), "X": [[0, 1j], [-1j, -1]]}]
    )
    H = d.get_hamiltonian(d.expr_builder().add_term("X", [0], 1).finalize())

    class UserModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor([0.125, -0.25], dtype=torch.float64))

        def forward(self, x):
            return torch.complex(*self.theta) * x[:, 0]

    def build(memory):
        model = UserModel()
        state = MCState(
            model,
            ExactSampler(H.space),
            n_samples=40,
            seed=209,
            memory=memory,
            chunk_size="auto" if memory else 32,
        )
        return VMC(
            H,
            state=state,
            estimator=LocalEnergyEstimator(chunk_size="auto" if memory else 32),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            preconditioner=MinSR(0.1, memory_budget_bytes="auto" if memory else 1 << 28),
        )

    original, managed = build(None), build(MemoryPolicy(4 << 20))
    a, b = original.step(), managed.step()
    assert b.energy == pytest.approx(a.energy, abs=1e-12)
    assert b.solver_residual is not None
    assert b.solver_residual < 1e-12
    torch.testing.assert_close(original.state.model.theta, managed.state.model.theta)
    assert torch.equal(
        original.state.sampler_rng.get_state(), managed.state.sampler_rng.get_state()
    )
    assert torch.equal(
        original.state.estimator_rng.get_state(), managed.state.estimator_rng.get_state()
    )
    assert managed.estimator is not None
    assert managed.estimator.chunk_size == "auto"
    report = managed.state.memory_report()
    assert report is not None
    plan = report["plan"]
    assert isinstance(plan, dict)
    assert 0 < plan["estimator_budget_bytes"] < 4 << 20
    assert plan["optimizer_bytes"] > 0
    for solver_type in (SR, MinSR):
        for cap in (None, 2 << 20):
            vmc = build(MemoryPolicy(1 << 30))
            vmc.preconditioner = solver_type(0.1, memory_budget_bytes=cap)
            result = vmc.step()
            assert result.solver_residual is not None
            assert result.solver_residual < 1e-12
            resolved = required(vmc.state.memory_report())["plan"]
            assert resolved["derivative_budget_bytes"] > 1 << 28
            assert resolved["solver_budget_bytes"] == (cap or resolved["derivative_budget_bytes"])
            assert vmc.preconditioner.memory_budget_bytes == cap
            torch.testing.assert_close(vmc.state.model.theta, original.state.model.theta)
        assert solver_type()._budget() == 1 << 28
    for solver in (
        SR(0.1, memory_budget_bytes="auto"),
        MinSR(0.1, memory_budget_bytes="auto"),
        MatrixFreeSR(0.1, linearization_budget_bytes="auto"),
    ):
        with pytest.raises(ValueError, match="requires a MemoryPolicy"):
            solver._budget()
        vmc = build(MemoryPolicy(4 << 20))
        vmc.preconditioner = solver
        vmc.step()
        plan = required(vmc.state.memory_report())["plan"]
        assert plan["solver_budget_bytes"] == plan["derivative_budget_bytes"]
        torch.testing.assert_close(vmc.state.model.theta, original.state.model.theta)
    with pytest.raises(ValueError, match="max_steps"):
        MatrixFreeSR(max_steps=0)
    batch = SampleBatch(torch.tensor([[1], [0], [0]]))
    before = original.state.estimate(H, estimator=original.estimator, samples=batch)
    after = managed.state.estimate(H, estimator=managed.estimator, samples=batch)
    default = LocalEnergyEstimator()
    torch.testing.assert_close(
        managed.state.estimate(H, estimator=default, samples=batch).values, before.values
    )
    torch.testing.assert_close(
        original.state.estimate(H, estimator=default, samples=batch).values, before.values
    )
    assert after._center_index is not None
    assert after._center_index[2].shape == (2, 1)
    torch.testing.assert_close(after.values, before.values)
    torch.testing.assert_close(after.for_derivatives.weights, before.for_derivatives.weights)
    torch.testing.assert_close(
        after.for_derivatives.centered_values, before.for_derivatives.centered_values
    )

    # A small derivative batch must not split the next stochastic observation
    # into extra calls. Each call here deliberately consumes a separate RNG draw.
    def random_action(hamiltonian, model, x, *, generator):
        return torch.rand((), dtype=torch.float64, generator=generator).expand(len(x))

    repeated = SampleBatch(torch.tensor([[0], [1]]), counts=torch.tensor([40, 40]))
    fresh = build(MemoryPolicy(4 << 20))
    fresh.state.estimator_rng.set_state(managed.state.estimator_rng.get_state())
    expected = fresh.state.estimate(H, estimator=random_action, samples=repeated)
    actual = managed.state.estimate(H, estimator=random_action, samples=repeated)
    torch.testing.assert_close(actual.values, expected.values, atol=0, rtol=0)
    assert torch.equal(
        fresh.state.estimator_rng.get_state(), managed.state.estimator_rng.get_state()
    )


def test_vmc_reuses_nnbf_factors_without_bypassing_a_custom_solver(monkeypatch):
    torch.manual_seed(42)
    empty, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(empty, occupied)] * 5, sector={0: 2})
    template = NNBF(space, hidden_sizes=(3,), complex_phase=True)

    class SeparateGradient(MinSR):
        def direction(self, model, estimate, gradient, *, chunk_size, parallel):
            assert gradient is not None
            return super().direction(
                model, estimate, gradient, chunk_size=chunk_size, parallel=parallel
            )

    calls = []

    class SeparateSolve(MinSR):
        def solve(self, qgt, centered_energy, *, counts=None):
            calls.append(qgt.n_parameters)
            return super().solve(qgt, centered_energy, counts=counts)

    def diagonal(_H, _model, x, *, generator):
        del generator
        return (x * torch.arange(x.shape[1], device=x.device)).sum(1).double()

    def make(solver):
        model = deepcopy(template)
        state = MCState(model, ExactSampler(space), n_samples=40, chunk_size=6, seed=142)
        return VMC(
            None,
            state=state,
            estimator=diagonal,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.02),
            preconditioner=solver,
        )

    before, after = make(SeparateGradient(0.15)), make(MinSR(0.15))
    expected = before.step()
    overridden = make(SeparateSolve(0.15))
    result = overridden.step()
    assert calls and len(calls) == 1
    assert result.energy == pytest.approx(expected.energy, abs=1e-12)
    torch.testing.assert_close(
        overridden.state.model.state_dict(), before.state.model.state_dict(), atol=1e-10, rtol=1e-9
    )

    def redundant_gradient(*_args, **_kwargs):
        pytest.fail("the force should come from the already constructed MinSR factors")

    monkeypatch.setattr("nqs_torch.vqs._mc_state.energy_gradient", redundant_gradient)
    result = after.step()
    assert result.energy == expected.energy
    assert result.gradient_norm == pytest.approx(expected.gradient_norm, abs=1e-11)
    torch.testing.assert_close(
        after.state.model.state_dict(), before.state.model.state_dict(), atol=1e-10, rtol=1e-9
    )


def test_vmc_reuses_dense_log_derivatives_without_bypassing_custom_force(monkeypatch):
    class Wavefunction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.linspace(0.1, 0.4, 4, dtype=torch.float64))

        def forward(self, x):
            x = x.to(self.theta)
            return torch.complex(x @ self.theta, x.flip(1) @ self.theta)

    class SeparateForce(MCState):
        def expectation_gradient(self, estimate):
            return super().expectation_gradient(estimate)

    space = Space([[Q(), Q()]] * 4)

    def make(state_type):
        model = Wavefunction()
        state = state_type(model, ExactSampler(space), n_samples=24, chunk_size=5, seed=42)
        return VMC(
            None,
            state=state,
            estimator=lambda _, model, x, generator: x.sum(1).double() + 1j * x[:, 0],
            optimizer=torch.optim.SGD(model.parameters(), lr=0.02),
            preconditioner=MinSR(0.1),
        )

    before, after = make(SeparateForce), make(MCState)
    expected = before.step()

    def redundant_gradient(*_args, **_kwargs):
        pytest.fail("the force should come from the already constructed dense log derivatives")

    monkeypatch.setattr("nqs_torch.vqs._mc_state.energy_gradient", redundant_gradient)
    actual = after.step()
    assert actual.energy == expected.energy
    assert actual.gradient_norm == pytest.approx(expected.gradient_norm, abs=1e-11)
    assert actual.solver_residual is not None
    assert actual.solver_residual < 1e-10
    torch.testing.assert_close(after.state.model.theta, before.state.model.theta)


def test_p3_symmetric_gram_cg_blocks_nystrom_pipecgrr_and_implicit_dual():
    from nqs_torch._precision.failure import NumericalSolverError
    from nqs_torch.dynamics.solvers import recommend_solver
    from nqs_torch.linalg import _symmetric_gram as symmetric_gram
    from nqs_torch.optimizer.solver import conjugate_gradient, pipelined_conjugate_gradient

    # 1. Symmetric Gram exact symmetry & FP64 oracle (also exercise tiled path)
    gen = torch.Generator().manual_seed(301)
    x_mat = torch.randn((32, 16), generator=gen, dtype=torch.float64)
    g_ref = x_mat @ x_mat.T
    g_sym = symmetric_gram(x_mat, block=7)
    torch.testing.assert_close(g_sym, g_ref, atol=1e-13, rtol=1e-12)
    assert torch.equal(g_sym, g_sym.T)
    partial = symmetric_gram(x_mat[:, :5])
    assert torch.equal(partial, partial.T)
    symmetric_gram(x_mat[:, 5:], block=7, out=partial, accumulate=True)
    torch.testing.assert_close(partial, g_ref, atol=1e-13, rtol=1e-12)
    assert torch.equal(partial, partial.T)

    # 2. Block-checked CG (check_every=4) vs check_every=1, breakdown, and exact-zero hit
    u_mat, _ = torch.linalg.qr(torch.randn((64, 64), generator=gen, dtype=torch.float64))
    eigs_ill = torch.logspace(0.0, -4.5, 64, dtype=torch.float64)
    a_ill = (u_mat * eigs_ill) @ u_mat.T
    rhs = torch.randn(64, generator=gen, dtype=torch.float64)
    x_exact = torch.linalg.solve(a_ill, rhs)

    res_c1 = conjugate_gradient(a_ill.mv, rhs, tolerance=1e-10, max_steps=600, check_every=1)
    res_c4 = conjugate_gradient(a_ill.mv, rhs, tolerance=1e-10, max_steps=600, check_every=4)
    torch.testing.assert_close(res_c4.direction, x_exact, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(res_c4.direction, res_c1.direction, atol=1e-6, rtol=1e-6)
    assert res_c4.residual <= 1e-10

    # Exact-zero convergence inside a block (dim=2 with check_every=4)
    a_tiny = torch.tensor([[3.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    b_tiny = torch.tensor([1.0, -2.0], dtype=torch.float64)
    res_tiny = conjugate_gradient(a_tiny.mv, b_tiny, tolerance=1e-12, max_steps=20, check_every=4)
    torch.testing.assert_close(
        res_tiny.direction, torch.linalg.solve(a_tiny, b_tiny), atol=1e-12, rtol=1e-11
    )

    # Non-PD breakdown detection
    a_indef = torch.diag(torch.tensor([1.0, -2.0, 3.0, 4.0], dtype=torch.float64))
    with pytest.raises(NumericalSolverError):
        conjugate_gradient(
            a_indef.mv, torch.ones(4, dtype=torch.float64), max_steps=16, check_every=4
        )

    # 3. PIPECGRR on ill-conditioned system (with residual replacement) and breakdown check
    res_pipe = pipelined_conjugate_gradient(
        a_ill.mv, rhs, tolerance=1e-10, max_steps=600, replace_every=30, check_every=4
    )
    assert res_pipe.residual <= 1e-10
    torch.testing.assert_close(res_pipe.direction, x_exact, atol=1e-6, rtol=1e-6)
    with pytest.raises(NumericalSolverError):
        pipelined_conjugate_gradient(a_indef.mv, torch.ones(4, dtype=torch.float64), max_steps=16)

    # 4. MinSR preconditioners ("none", "jacobi", "nystrom") + implicit_dual fallback
    rng = np.random.default_rng(302)
    jac_np = rng.normal(size=(40, 24)) + 1j * rng.normal(size=(40, 24))
    w_np = rng.uniform(0.1, 2.0, size=40)
    w_np /= w_np.sum()
    e_np = rng.normal(size=40) + 1j * rng.normal(size=40)
    de_np = e_np - np.sum(w_np * e_np)
    d_np = jac_np - (w_np @ jac_np)[None, :]
    g_np = ((d_np.conj().T * w_np) @ d_np).real
    f_np = (2.0 * ((d_np.conj().T * w_np) @ de_np)).real
    reg_extra = rng.uniform(0.01, 0.2, size=24)
    v_ref_shift = np.linalg.solve(g_np + 0.05 * np.eye(24), f_np)
    v_ref_diag = np.linalg.solve(g_np + np.diag(0.05 + 0.1 * np.diag(g_np) + reg_extra), f_np)

    qgt = QGT(torch.from_numpy(jac_np), torch.from_numpy(w_np))
    target = torch.from_numpy(de_np)
    for pre in ("none", "jacobi", "nystrom"):
        res_p = MinSR(0.05, solver="cg", tolerance=1e-11, max_steps=300, preconditioner=pre).solve(
            qgt, target
        )
        assert res_p.residual <= 1e-11
        torch.testing.assert_close(
            res_p.direction, torch.from_numpy(v_ref_shift), atol=1e-10, rtol=1e-9
        )

    # Tight budget triggers automatic implicit dual fallback (M=80: 24*80^2=153600 > 90000, while Y fits!)
    imp_solver = MinSR(
        0.05,
        memory_budget_bytes=90_000,
        gram_storage="auto",
        solver="auto",
        tolerance=1e-11,
        max_steps=300,
    )
    res_imp = imp_solver.solve_target(
        qgt,
        2 * target,
        diag_scale=0.1,
        diag_regularization=torch.from_numpy(reg_extra),
    )
    assert res_imp.residual <= 1e-11
    torch.testing.assert_close(
        res_imp.direction, torch.from_numpy(v_ref_diag), atol=1e-10, rtol=1e-9
    )

    # 5. Multi-GPU / factored / implicit-dual solver recommendation
    rec_sharded = recommend_solver(
        500_000, 16384, world_size=4, has_factors=True, memory_budget_bytes=8 << 30
    )
    assert rec_sharded["solver"] == "MinSR" and rec_sharded["gram_storage"] == "sharded"
    rec_small = recommend_solver(240, 1024, world_size=1, memory_budget_bytes=1 << 30)
    assert rec_small["solver"] == "Dense"
    rec_mf = recommend_solver(
        1_000_000, 65536, world_size=2, has_factors=False, memory_budget_bytes=512 << 20
    )
    assert rec_mf["solver"] == "MatrixFree"
