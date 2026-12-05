"""Exercise distributed scientific operations with Gloo or NCCL."""

import os

import h5py
import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.gradient import energy_gradient
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF, SpinAdaptedNNBF
from nqs_torch.models._slater_adjoint import SlaterAdjoint
from nqs_torch.optimizer import QGT, MinSR, _ntk
from nqs_torch.sampler import MetropolisSampler, SampleBatch, SamplerState
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import FullSumState, MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate

from .test_core import single_site

pytestmark = pytest.mark.distributed


@pytest.fixture(scope="module")
def workers(distributed_device):
    if dist.get_world_size() != 4:
        pytest.skip("run with four torchrun workers inside a Slurm allocation")
    return SampleParallel(dist.group.WORLD), distributed_device


class TinyModel(nn.Module):
    def __init__(self, device, complex_phase):
        super().__init__()
        self.theta = nn.Parameter(torch.linspace(0.1, 0.4, 6, device=device, dtype=torch.float64))
        self.complex_phase = complex_phase

    def forward(self, x):
        s = x[:, 0]
        magnitude = self.theta[0] * s + self.theta[1] * s.square() + self.theta[2] * (s == 1)
        phase = self.theta[3] * s + self.theta[4] * s.square() + self.theta[5] * (s == 2)
        return torch.complex(magnitude, phase) if self.complex_phase else magnitude


def _check_dense_full_sum(state, H, matrix, configurations):
    amplitudes = state.model.amplitude(configurations).to(torch.complex128)
    exact = amplitudes.vdot(matrix @ amplitudes) / amplitudes.abs().square().sum()
    gradient = torch.autograd.grad(exact.real, tuple(state.model.parameters()))
    energy, computed = state.expect_and_grad(H)
    torch.testing.assert_close(energy, exact.detach(), atol=2e-13, rtol=0)
    torch.testing.assert_close(computed, gradient, atol=2e-12, rtol=0)
    return energy


def test_spin_adapted_full_sum_uses_same_global_wavefunction(workers):
    parallel, device = workers
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    h1 = -np.eye(4, k=1) - np.eye(4, k=-1)
    g2 = np.zeros((4,) * 4)
    g2[np.arange(4), np.arange(4), np.arange(4), np.arange(4)] = 2
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2)
    torch.manual_seed(94)
    model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(8,)).to(device)
    x = H.index.unrank(torch.arange(H.index.dimension, device=device))
    state = FullSumState(H.space, model, parallel=parallel, chunk_size=9, execution="torch")
    _check_dense_full_sum(
        state, H, torch.as_tensor(H.to_scipy_csr().toarray(), device=device).to(torch.complex128), x
    )


def test_full_sum_uneven_csr_and_collective_node_fallback(workers, monkeypatch):
    parallel, device = workers
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(5, target=driver.Q(2))
    w = np.arange(25, dtype=np.float64).reshape(5, 5) / 100
    h1e = (w + w.T) / 2
    g2e = np.zeros((5,) * 4)
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e)
    x = H.index.unrank(torch.arange(10, device=device))
    torch.manual_seed(141)
    model = NNBF(H.space, hidden_sizes=(3,), complex_phase=True, device=device)
    with torch.no_grad():
        model.orbitals.fill_(1)
        model.orbitals[0, :, 1] = torch.arange(5, device=device)
        model.orbitals[1, :, 1] = 3 * torch.arange(5, device=device)
        assert model.backflow is not None
        model.backflow.weight.zero_()
        model.backflow.bias.zero_()
        assert model.phase is not None
        model.phase.weight.fill_(0.05)
    offset, count = parallel.partition(len(x))
    state = FullSumState(H.space, model, parallel=parallel, chunk_size=2)
    sample = state.sample()
    torch.testing.assert_close(sample.configurations, x[offset : offset + count])
    across = parallel.gather_vector(sample.normalized_weights(parallel), (3, 3, 2, 2))
    weights = model.amplitude(x).detach().abs().square()
    torch.testing.assert_close(across, weights / weights.sum())
    matrix = torch.as_tensor(H.to_scipy_csr().toarray(), dtype=torch.complex128, device=device)
    expected = _check_dense_full_sum(state, H, matrix, x)
    assert state._csr is not None
    cached = state._csr[2][0]
    assert cached is not None
    assert cached.shape == (count, len(x))
    torch.testing.assert_close(state.expect(H), expected)
    assert state._csr[2][0] is cached
    checked = []
    prepare = SlaterAdjoint.prepare

    def record(self):
        logs, flag = prepare(self)
        checked.append(bool(flag))
        return logs, flag

    monkeypatch.setattr(SlaterAdjoint, "prepare", record)
    with torch.no_grad():
        model.orbitals[:, 1, 1] = 0
    _check_dense_full_sum(state, H, matrix, x)
    assert len(checked) == 1
    torch.testing.assert_close(
        parallel.sum_(torch.tensor(int(checked[0]), device=device)),
        torch.ones((), dtype=torch.int64, device=device),
    )
    complex_H = driver.get_qc_hamiltonian(h1e=h1e + 1j * (w - w.T), g2e=g2e)
    complex_matrix = torch.as_tensor(complex_H.to_scipy_csr().toarray(), device=device)
    _check_dense_full_sum(state, complex_H, complex_matrix, x)
    assert state._csr is not None
    assert state._csr[2][0] is not cached
    reference = FullSumState(H.space, model, parallel=parallel, execution="torch")
    _check_dense_full_sum(reference, complex_H, complex_matrix, x)
    assert reference._csr is None
    row_bytes = len(x) * (8 * len(H.space.dims) + 72)
    minimum = len(x) * (8 * len(H.space.dims) + 128) + 2 * 16 + row_bytes
    bounded = FullSumState(H.space, model, parallel=parallel, memory_budget_bytes=minimum)
    _check_dense_full_sum(bounded, complex_H, complex_matrix, x)
    assert bounded._csr is not None
    assert bounded._csr[2][0] is None


def test_full_sum_custom_rows_empty_rank_and_restart(workers, tmp_path):
    parallel, device = workers
    dense = torch.tensor([[0, 0.3j, -0.4], [-0.3j, 0.2, 0.1], [-0.4, 0.1, 0.7]])
    H, matrix = single_site(dense.to(torch.complex128)), dense.to(device, torch.complex128)
    states = torch.arange(3, device=device)[:, None]
    seen = []

    class Rows:
        space, dtype = H.space, H.dtype

        def connections(self, x):
            seen.extend(x[:, 0].tolist())
            return H.connections(x)

    class Wavefunction(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor([0.4, 0.0], dtype=torch.float64, device=device))

        def amplitude(self, x, *, log_scale=0.0):
            values = torch.cat((self.theta.new_ones(1), self.theta))
            return values[x[:, 0]] * torch.exp(-torch.as_tensor(log_scale, device=device))

        def forward(self, x):
            assert len(x), "empty ranks need no model calls"
            amplitude = self.amplitude(x)
            return torch.complex(amplitude.abs().log(), torch.pi * (amplitude < 0).double())

    rows = Rows()

    def make_vmc():
        model = Wavefunction()
        state = FullSumState(H.space, model, parallel=parallel)
        return VMC(rows, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.02))

    vmc = make_vmc()
    _check_dense_full_sum(vmc.state, rows, matrix, states)
    assert seen == ([parallel.rank] if parallel.rank < len(states) else [])
    vmc.step()
    path = parallel.broadcast_object(str(tmp_path) if parallel.rank == 0 else None)
    save_checkpoint(vmc, path, fingerprint="full-sum")
    expected = vmc.step()
    resumed = make_vmc()
    load_checkpoint(resumed, path, fingerprint="full-sum")
    actual = resumed.step()
    assert actual.iteration == expected.iteration == 2
    assert abs(actual.energy - expected.energy) < 2e-13
    torch.testing.assert_close(resumed.state.model.theta, vmc.state.model.theta, atol=0, rtol=0)


def test_nonuniform_weights_global_gradient_and_minsr(distributed_device, monkeypatch):
    from nqs_torch.optimizer._gram import GramLayout

    parallel, device = SampleParallel(dist.group.WORLD), distributed_device
    if parallel.size not in (2, 4):
        pytest.skip("run with two or four Slurm workers")
    for rows, supported in ((2047, False), (2048, True), (4095, True), (4096, False)):
        gram = torch.empty((rows, 0), device=device)
        expected_root = supported and device.type == "cuda" and torch.version.hip is None
        assert _ntk.use_root_gram(gram, parallel.group) is expected_root
    counts = (0, 9) if parallel.size == 2 else (0, 2, 4, 3)
    off = sum(counts[: parallel.rank])
    end = off + counts[parallel.rank]
    rng = np.random.default_rng(496)
    derivatives = rng.normal(size=(sum(counts), 5)) + 1j * rng.normal(size=(sum(counts), 5))
    raw = torch.arange(1, 10, device=device, dtype=torch.float64)
    x = torch.arange(9, device=device).remainder(3)[:, None]
    values = raw.sin() + 1j * raw.cos()
    sample = SampleBatch(x[off:end], weights=raw[off:end])
    weights = sample.normalized_weights(parallel)
    expected_weights = raw / raw.sum()
    torch.testing.assert_close(weights, expected_weights[off:end])
    mean = parallel.sum_((weights * values[off:end]).sum())
    exact_mean = (expected_weights * values).sum()
    torch.testing.assert_close(mean, exact_mean)

    # Keep original sample and realified component order after column exchange.
    activation = raw[off:end, None]
    row = torch.arange(2 * off, 2 * end, device=device, dtype=torch.float64)
    delta = row[:, None] + torch.arange(parallel.size, device=device)
    data, ((across, column),) = _ntk._packed_factor_views(
        ((activation, delta, 0),), weights[:, None], counts, tuple(2 * n for n in counts), parallel
    )
    torch.testing.assert_close(data[:, 0], expected_weights)
    torch.testing.assert_close(across[:, 0], raw)
    expected_column = torch.arange(2 * len(x), device=device, dtype=torch.float64) + parallel.rank
    torch.testing.assert_close(column[:, 0], expected_column)

    model = TinyModel(device, True)
    state = MCState(model, sampler=None, parallel=parallel)
    estimate = state.estimate(
        None, samples=sample, estimator=lambda *_args, **_kwargs: values[off:end]
    )
    torch.testing.assert_close(estimate.mean, exact_mean)
    torch.testing.assert_close(estimate.centered_values, values[off:end] - exact_mean)
    _, centered_gradient = state.expectation_gradient(estimate)
    grad = energy_gradient(
        model, sample.configurations, weights, values[off:end] - mean, parallel=parallel
    )
    reference = energy_gradient(model, x, expected_weights, values - exact_mean)
    torch.testing.assert_close(centered_gradient, reference)
    torch.testing.assert_close(grad, reference)
    direct = LogDerivatives(model, x, chunk_size=2).jacobian()
    expected_dense = MinSR(0.1).solve(QGT(direct, expected_weights), values - exact_mean)
    fused_dense_result = MinSR(0.1)._direction_with_force(
        model, estimate.for_derivatives, chunk_size=2, parallel=parallel
    )
    assert fused_dense_result is not None
    fused_dense, fused_force = fused_dense_result
    torch.testing.assert_close(fused_force, flatten(reference), atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(
        fused_dense.direction, expected_dense.direction, atol=1e-12, rtol=1e-11
    )
    sampler = MetropolisSampler(
        Space([[Q(), Q(), Q()]]),
        rule=LocalRule(),
        n_chains=2,
        n_discard=0,
        sampling_power=1.0,
        parallel=parallel,
    )
    sampled, _ = sampler.sample(
        model, n_samples=counts[parallel.rank], generator=torch.Generator(device=device)
    )
    logs = model(sampled.configurations).real.detach()
    peak = parallel.max_(logs.max() if len(logs) else logs.new_full((), -torch.inf))
    torch.testing.assert_close(sampled.weights, (logs - peak).exp())
    tensor = torch.as_tensor(derivatives, device=device)
    qgt = QGT(tensor[off:end], weights, parallel=parallel)
    serial = QGT(tensor, expected_weights)
    torch.testing.assert_close(qgt.dense(), serial.dense())
    target = values - exact_mean
    expected = MinSR(0.1).solve(serial, target)
    result = MinSR(0.1).solve(qgt, target[off:end])
    torch.testing.assert_close(result.direction, expected.direction, atol=1e-12, rtol=1e-11)
    sharded = MinSR(0.1, gram_storage="sharded", solver="cg", tolerance=1e-12)
    checked_grams = []
    solve = GramLayout.solve

    def verify_gram(layout, matrix, rhs, *args, **kwargs):
        expected_gram = checked_grams.pop()
        assert layout.sharded and 0 < matrix.shape[0] < matrix.shape[1]
        expected_rows = expected_gram[layout.offset : layout.offset + len(matrix)]
        torch.testing.assert_close(matrix, expected_rows, atol=1e-12, rtol=1e-11)
        return solve(layout, matrix, rhs, *args, **kwargs)

    centered = (tensor - expected_weights.to(tensor.dtype) @ tensor) * expected_weights.sqrt()[
        :, None
    ]
    rank_ordered = torch.cat([torch.cat((part.real, part.imag)) for part in centered.split(counts)])
    checked_grams.append(rank_ordered @ rank_ordered.T)
    with monkeypatch.context() as patch:
        patch.setattr(GramLayout, "solve", verify_gram)
        result = sharded.solve(qgt, target[off:end])
    assert not checked_grams
    torch.testing.assert_close(result.direction, expected.direction, atol=1e-12, rtol=1e-11)
    assert result.dual_residual is not None
    assert result.residual <= 1e-12 and result.dual_residual <= 1e-12

    torch.manual_seed(3)
    vacuum, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(vacuum, occupied)] * 5, sector={0: 2})
    x = space.index.unrank(raw.long() - 1)
    model = NNBF(space, hidden_sizes=(4,), complex_phase=True).to(device)
    jacobian = LogDerivatives(model, x, chunk_size=2).jacobian()
    estimate = MonteCarloEstimate(SampleBatch(x[off:end]), values[off:end], weights, mean)
    reference = MonteCarloEstimate(SampleBatch(x), values, expected_weights, exact_mean)
    force = energy_gradient(model, x, expected_weights, values - exact_mean)
    actual = MinSR(0.1).direction(model, estimate, force, chunk_size=2, parallel=parallel)
    expected = MinSR(0.1).solve(QGT(jacobian, reference.weights), reference.values - reference.mean)
    torch.testing.assert_close(actual.direction, expected.direction, atol=1e-10, rtol=1e-9)
    centered = (
        jacobian - expected_weights.to(jacobian.dtype) @ jacobian
    ) * expected_weights.sqrt()[:, None]
    interleaved = torch.view_as_real(centered).transpose(1, 2).reshape(2 * len(x), -1)
    checked_grams.append(interleaved @ interleaved.T)
    with monkeypatch.context() as patch:
        patch.setattr(GramLayout, "solve", verify_gram)
        result_result = sharded._direction_with_force(
            model, estimate, chunk_size=2, parallel=parallel
        )
        assert result_result is not None
        result, actual_force = result_result
    assert not checked_grams
    torch.testing.assert_close(actual_force, flatten(force), atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(result.direction, expected.direction, atol=1e-10, rtol=1e-9)
    assert result.dual_residual is not None
    assert result.residual <= 1e-12 and result.dual_residual <= 1e-12
    for use_root in (False, True):
        with monkeypatch.context() as patch:
            patch.setattr(_ntk, "use_root_gram", lambda *_: use_root)
            fused_result = MinSR(0.1)._direction_with_force(
                model, estimate, chunk_size=2, parallel=parallel
            )
            assert fused_result is not None
            fused, fused_force = fused_result
        torch.testing.assert_close(fused_force, flatten(force), atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(fused.direction, expected.direction, atol=1e-10, rtol=1e-9)


def test_root_gram_subgroup_failure(workers, monkeypatch):
    from nqs_torch._precision.failure import before_collective, coordination_scope

    parallel, device = workers
    group = dist.new_group([1, 2, 3])
    if parallel.rank != 0:
        assert isinstance(group, dist.ProcessGroup)
        try:
            monkeypatch.setattr(_ntk, "use_root_gram", lambda *_: True)
            gram = -torch.eye(2, device=device, dtype=torch.float64)
            weights = gram.new_full((2,), 0.5)
            rhs = gram.new_tensor([1.0, -1.0])
            with pytest.raises(RuntimeError, match="Gram factorization failed on group rank zero"):
                _ntk._sample_coefficients(gram, weights, rhs, 0.1, 1, SampleParallel(group))
            subgroup = SampleParallel(group)
            sizes = (0, 2, 3)
            jac = torch.linspace(-1, 1, 15, dtype=torch.float64, device=device).view(5, 3)
            jac = torch.complex(jac.cos(), jac.square())
            mass = torch.arange(1, 6, dtype=torch.float64, device=device) / 15
            energy = torch.complex(mass.sin(), mass.cos())
            energy = energy - (mass * energy).sum()
            sample = slice(sum(sizes[: subgroup.rank]), sum(sizes[: subgroup.rank + 1]))
            serial = MinSR(0.1).solve(QGT(jac, mass), energy)
            sharded = MinSR(0.1, gram_storage="sharded", solver="cg", tolerance=1e-12)
            qgt = QGT(jac[sample], mass[sample], parallel=subgroup)
            result = sharded.solve(qgt, energy[sample])
            torch.testing.assert_close(result.direction, serial.direction, atol=1e-12, rtol=1e-11)
            assert result.dual_residual is not None
            assert result.residual <= 1e-12 and result.dual_residual <= 1e-12

            def allocate():
                if subgroup.rank == 1:
                    raise MemoryError("test allocation failure")

            with coordination_scope(subgroup, device), pytest.raises(MemoryError):
                before_collective(allocate)
        finally:
            dist.destroy_process_group(group)
    dist.barrier(group=parallel.group)


@pytest.mark.parametrize("complex_phase", [False, True])
def test_full_update_and_resume(workers, tmp_path, complex_phase):
    parallel, device = workers
    matrix = torch.tensor(
        [[0, -0.8, -0.2], [-0.8, -0.2, 0.3], [-0.2, 0.3, 0.4]], dtype=torch.float64
    )
    if complex_phase:
        matrix = matrix.to(torch.complex128)
        matrix[1, 0] += 0.1j
        matrix[0, 1] -= 0.1j
    H = single_site(matrix)

    def make():
        model = TinyModel(device, complex_phase)
        sampler = MetropolisSampler(H.space, rule=LocalRule(), n_chains=7, n_discard=3)
        state = MCState(model, sampler, n_samples=81, seed=524, parallel=parallel)
        return VMC(
            H,
            state=state,
            estimator=LocalEnergyEstimator(method="direct", threshold=1.0, n_draws=8),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.03),
            preconditioner=MinSR(0.15),
        )

    vmc = make()
    vmc.run(3)
    path = parallel.broadcast_object(str(tmp_path) if parallel.rank == 0 else None)
    save_checkpoint(vmc, path, fingerprint=str(complex_phase))
    if parallel.rank == 0:
        with h5py.File(os.path.join(path, "checkpoint.chk"), "r") as saved:
            ranks = saved["ranks"]
            assert isinstance(ranks, h5py.Group)
            assert saved.attrs["complete"] and sorted(ranks) == ["0", "1", "2", "3"]
    rng = torch.get_rng_state()
    device_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    expected = vmc.step()
    result = make()
    if complex_phase:
        mismatched = "other" if parallel.rank == 1 else str(complex_phase)
        with pytest.raises(RuntimeError, match="checkpoint failed on one or more ranks"):
            save_checkpoint(vmc, path, fingerprint=mismatched)
        iteration = vmc.iteration
        vmc.iteration += int(parallel.rank == 1)
        with pytest.raises(RuntimeError, match="checkpoint failed on one or more ranks"):
            save_checkpoint(vmc, path, fingerprint=str(complex_phase))
        vmc.iteration = iteration
        with pytest.raises(RuntimeError, match="checkpoint failed on one or more ranks"):
            load_checkpoint(result, path, fingerprint=mismatched)
        assert result.iteration == 0 and result.state.sampler_state is None
        torch.testing.assert_close(result.state.model.theta, make().state.model.theta)
    load_checkpoint(result, path, fingerprint=str(complex_phase))
    assert torch.equal(torch.get_rng_state(), rng)
    if device_rng is not None:
        assert torch.equal(torch.cuda.get_rng_state(device), device_rng)
    continued = result.step()
    assert continued.iteration == expected.iteration
    assert continued.solver_residual is not None
    assert abs(continued.energy - expected.energy) < 1e-12 and continued.solver_residual < 1e-10
    assert continued.statistics is not None and expected.statistics is not None
    assert continued.statistics.standard_error == pytest.approx(expected.statistics.standard_error)
    assert continued.statistics.effective_samples == pytest.approx(
        expected.statistics.effective_samples
    )
    torch.testing.assert_close(result.state.model.theta, vmc.state.model.theta, atol=1e-12, rtol=0)
    assert isinstance(result.state.sampler_state, SamplerState)
    assert isinstance(vmc.state.sampler_state, SamplerState)
    chain = result.state.sampler_state.configurations
    assert torch.equal(chain, vmc.state.sampler_state.configurations)
    copies = parallel.gather_vector(result.state.model.theta.detach(), [6] * parallel.size)
    torch.testing.assert_close(copies.reshape(4, 6), result.state.model.theta.expand(4, 6))


def test_spin_restricted_minsr_checkpoint_continues_on_four_ranks(workers, tmp_path):
    parallel, device = workers
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    H = driver.get_qc_hamiltonian(
        h1e=np.array([[0.1, -0.3, 0], [-0.3, 0, 0.2], [0, 0.2, 0.4]]), g2e=np.zeros((3,) * 4)
    )

    def make():
        torch.manual_seed(539)
        model = NNBF(H.space, hidden_sizes=(3,), spin_restricted=True).to(device)
        sampler = MetropolisSampler(H.space, n_chains=parallel.partition(13)[1], n_discard=3)
        state = MCState(model, sampler, n_samples=37, seed=702, parallel=parallel)
        return VMC(
            H,
            state=state,
            estimator=LocalEnergyEstimator(method="direct", threshold=0.2, n_draws=8),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            preconditioner=MinSR(0.1),
        )

    original = make()
    original.run(2)
    path = parallel.broadcast_object(str(tmp_path / "singlet.chk") if parallel.rank == 0 else None)
    save_checkpoint(original, path, fingerprint="singlet-restart")
    expected = original.step()
    resumed = make()
    load_checkpoint(resumed, path, fingerprint="singlet-restart")
    actual = resumed.step()
    assert actual.iteration == expected.iteration and abs(actual.energy - expected.energy) < 1e-12
    assert actual.solver_residual is not None
    assert actual.solver_iterations == 1 and actual.solver_residual < 1e-10
    torch.testing.assert_close(resumed.state.model.state_dict(), original.state.model.state_dict())
    for key in ("sampler_rng", "estimator_rng"):
        assert torch.equal(
            getattr(resumed.state, key).get_state(), getattr(original.state, key).get_state()
        )
    assert isinstance(resumed.state.sampler_state, SamplerState)
    assert isinstance(original.state.sampler_state, SamplerState)
    assert torch.equal(
        resumed.state.sampler_state.configurations, original.state.sampler_state.configurations
    )


def test_autoregressive_empty_ranks_weighted_force_and_rng_restart(workers, tmp_path):
    from nqs_torch.models import Transformer
    from nqs_torch.sampler import AutoregressiveSampler

    from .test_autoregressive import transverse_field

    parallel, device = workers
    h = transverse_field(4)

    def build():
        torch.manual_seed(241)
        m = Transformer(h.space, d_model=4, n_heads=1, n_layers=1, dim_feedforward=8).to(device)
        s = AutoregressiveSampler(h.space, method="tree")
        state = MCState(m, s, n_samples=2, parallel=parallel, seed=191)
        return VMC(
            h,
            state=state,
            optimizer=torch.optim.Adam(m.parameters(), lr=0.002),
            estimator=LocalEnergyEstimator(method="semistochastic", threshold=2.0, n_draws=3),
        )

    vmc = build()
    step = vmc.step()
    assert step.sampling is not None
    assert step.sampling["n_unique_local_sum"] == 2
    assert step.statistics is not None
    assert step.statistics.effective_samples == pytest.approx(2)
    path = parallel.broadcast_object(str(tmp_path / "ar.chk") if parallel.rank == 0 else None)
    save_checkpoint(vmc, path, fingerprint="ar-test")
    vmc.state.n_samples = 11
    expected = vmc.step()
    replay = build()
    load_checkpoint(replay, path, fingerprint="ar-test")
    replay.state.n_samples = 11
    actual = replay.step()
    for a, b in zip(vmc.state.model.parameters(), replay.state.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert actual.sampling is not None
    assert actual.energy == expected.energy and actual.sampling["n_samples_global"] == 11
    assert actual.statistics is not None
    assert actual.statistics.effective_samples == pytest.approx(11)
    sampler_state = replay.state.sampler_state
    assert sampler_state is None
    for name in ("sampler_rng", "estimator_rng"):
        assert torch.equal(
            getattr(vmc.state, name).get_state(), getattr(replay.state, name).get_state()
        )
    # Compare a globally centered, sampled force with the same rows evaluated on one rank.
    obs = replay.state.estimate(h)
    rows = parallel.row_counts(len(obs.weights), device)
    x = torch.stack(
        [parallel.gather_vector(col.contiguous(), rows) for col in obs.samples.configurations.T],
        dim=1,
    )
    ws = parallel.gather_vector(obs.weights, rows)
    vals = parallel.gather_vector(obs.values, rows)
    _, want = MCState(replay.state.model, replay.state.sampler).expectation_gradient(
        MonteCarloEstimate(SampleBatch(x), vals, ws, (vals * ws).sum())
    )
    _, got = replay.state.expectation_gradient(obs)
    torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9)
    if parallel.rank == 0:
        replay.state.sampler.memory_budget_bytes = 1
    with pytest.raises(RuntimeError, match="rank-local"):
        replay.state.sample()


def test_tensor_network_sharded_force_sampling_and_restart(workers, tmp_path):
    qtn = pytest.importorskip("quimb.tensor")
    from nqs_torch.models import TensorNetworkWavefunction
    from nqs_torch.sampler import AutoregressiveSampler

    from .test_tensor_network import spin_h

    parallel, device = workers
    h = spin_h(3)

    def make():
        g = qtn.MPS_rand_state(3, 2, dtype="complex128", seed=27)
        m = TensorNetworkWavefunction(h.space, g, site_inds=g.site_inds, device=device)
        s = AutoregressiveSampler(h.space, method="tree", validate=True)
        state = MCState(m, s, n_samples=2, seed=73, parallel=parallel)
        return VMC(h, state=state, optimizer=torch.optim.SGD(m.parameters(), lr=0.002))

    vmc = make()
    state = vmc.state
    x = torch.tensor([[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0]], device=device)
    offset, count = parallel.partition(len(x))
    single = MCState(state.model, None)
    want = single.expectation_gradient(single.estimate(h, samples=SampleBatch(x)))
    got = state.expectation_gradient(
        state.estimate(h, samples=SampleBatch(x[offset : offset + count]))
    )
    torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)
    stats = vmc.step().statistics
    assert stats is not None
    assert stats.effective_samples == pytest.approx(2)
    path = parallel.broadcast_object(str(tmp_path / "mps.chk") if parallel.rank == 0 else None)
    save_checkpoint(vmc, path, fingerprint="distributed-mps")
    state.n_samples = 23
    expected = vmc.step()
    resumed = make()
    load_checkpoint(resumed, path, fingerprint="distributed-mps")
    resumed.state.n_samples = 23
    actual = resumed.step()
    assert actual.sampling is not None
    assert actual.energy == expected.energy and actual.sampling["n_samples_global"] == 23
    assert torch.equal(state.sampler_rng.get_state(), resumed.state.sampler_rng.get_state())
    for p, q in zip(state.model.parameters(), resumed.state.model.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
