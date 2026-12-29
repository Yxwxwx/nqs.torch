"""Sampling, row routing and driver state across ranks."""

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
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF, SpinAdaptedNNBF
from nqs_torch.models._slater_adjoint import SlaterAdjoint
from nqs_torch.optimizer import QGT, MinSR, _ntk
from nqs_torch.sampler import MetropolisSampler, SampleBatch, SamplerState
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import FullSumState, MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate
from tests._fixtures.dense import TinyModel, single_site

pytestmark = pytest.mark.distributed


@pytest.fixture(scope="module")
def workers(distributed_device):
    if dist.get_world_size() != 4:
        pytest.skip("run with four torchrun workers inside a Slurm allocation")
    return SampleParallel(dist.group.WORLD), distributed_device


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
    # The budget admits a streaming row but cannot cover CSR assembly.
    assert bounded._csr is None and bounded._csr_bytes == 0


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


@torch.no_grad()
def test_packed_log_exchange_preserves_signs_and_declines_together(distributed_device):
    from nqs_torch._backend import nvidia_arch
    from nqs_torch._precision.failure import before_collective, coordination_scope
    from nqs_torch.estimator._balance import evaluate_shared_logs
    from nqs_torch.local_energy._values import _evaluate_packed
    from nqs_torch.wavefunction import SpatialOrder

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    if parallel.size != 2 or nvidia_arch(device) != (8, 9):
        pytest.skip("paired Ada spatial exchange")
    pytest.importorskip("triton")
    codes = torch.arange(135013 + 103 * parallel.rank, dtype=torch.int32, device=device)
    budget = 128 << 20

    def run(fn):
        with coordination_scope(parallel, device):
            return before_collective(evaluate_shared_logs, fn, parallel, device)

    def fail(*_):
        raise MemoryError("local value failed")

    def offer(share):
        return share(codes, 10, 0, budget, fail)

    assert run(offer if parallel.rank else lambda _: None) is None
    assert run(lambda s: s(codes, 10, 0, budget if parallel.rank else 1, fail)) is None
    assert run(lambda s: s(codes, 10, parallel.rank, budget, fail)) is None
    assert run(lambda s: s(torch.zeros_like(codes), 10, 0, budget, fail)) is None
    with pytest.raises(MemoryError):
        run(offer if parallel.rank else fail)
    with pytest.raises(MemoryError):
        run(lambda s: s(codes, 10, 0, budget, fail if parallel.rank else lambda rows, _: -rows))

    class Signed(nn.Module):
        real_amplitudes = True

        def packed_spatial_order(self):
            return SpatialOrder(0)

        def forward(self, rows):
            delta = (rows == 1).sum(1) - (rows == 2).sum(1)
            sign = torch.where((rows == 3).sum(1) % 2 == 1, delta.sign(), 1)
            return (sign * (1 + (rows != 0).sum(1))).to(torch.complex128).log()

    model = Signed()
    inputs = torch.cat((codes, codes[:127]))

    def evaluate(share):
        def required(*args):
            result = share(*args)
            assert result is not None and share(*args) is None
            return result

        logs, inverse = _evaluate_packed(
            model, inputs[:64], inputs[64:], 10, 2, 8192, share=required
        )
        return logs[inverse]

    rows = (inputs[:, None].long() >> (2 * torch.arange(10, device=device))) & 3
    expected = model(rows)
    actual = run(evaluate)
    assert torch.equal(actual, expected)
    assert actual.real.isneginf().any() and (actual.imag == torch.pi).any()


def test_exact_cost_routing_preserves_statistical_owners(distributed_device, tmp_path):
    from dataclasses import astuple

    from nqs_torch.estimator import Observations
    from nqs_torch.estimator._balance import evaluate_exact_balanced
    from nqs_torch.hamiltonian import Connections
    from nqs_torch.local_energy import local_energy
    from nqs_torch.stats import energy_statistics

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    basis = torch.arange(16, device=device)
    dense = (basis[:, None] + basis[None, :]).to(torch.float64)
    dense = dense.masked_fill((basis[:, None] >= 8) | (basis[None, :] >= 8), 0) / 16
    dense.diagonal().copy_(basis.to(torch.float64) / 32)

    class Rows:
        dtype = torch.float64

        def connections(self, x):
            index = x[:, 0]
            values = dense[index].clone()
            values[torch.arange(len(x), device=device), index] = 0
            rows, cols = values.nonzero(as_tuple=True)
            offsets = torch.cat((index.new_zeros(1), (values != 0).sum(1).cumsum(0)))
            return Connections(dense[index, index], offsets, cols[:, None], values[rows, cols])

    rank = parallel.rank
    x = (basis[:8] if rank == 0 else basis[8 + rank - 1 : 9 + rank - 1])[:, None]
    counts = torch.arange(1, len(x) + 1, device=device)
    occurrence_weights = counts.to(torch.float64).sqrt()
    samples = SampleBatch(x, counts=counts, weights=occurrence_weights)
    model = TinyModel(device, True)
    state = MCState(model, sampler=None, parallel=parallel)
    rng = state.estimator_rng.get_state()
    seen = []

    class Routed:
        def __call__(self, H, model, rows, *, generator=None):
            def evaluate(rows):
                seen.append(rows)
                return local_energy(H, model, rows, execution="torch")

            costs = [14.0] * 4 if rank == 0 else [0.0]
            return evaluate_exact_balanced(
                evaluate, rows, costs, parallel, block_rows=2, capacity=8
            )

        def estimate_batch(self, H, model, samples, **kwargs):
            return Observations(self(H, model, samples.configurations))

    estimator = Routed()

    estimate = state.estimate(Rows(), samples=samples, estimator=estimator)
    assert estimate.samples is samples
    assert torch.equal(state.estimator_rng.get_state(), rng)
    assert estimate.samples.counts is not None
    assert torch.equal(estimate.samples.counts, counts)
    assert parallel.sum_(torch.cat(seen)[:, 0].lt(8).sum() * (rank != 0)).item() > 0
    psi = model(basis[:, None]).exp().detach()
    expected = (dense.to(torch.complex128) @ psi / psi)[x[:, 0]]
    torch.testing.assert_close(estimate.values, expected, atol=1e-11, rtol=1e-11)
    mass = counts * occurrence_weights
    expected_mean = parallel.sum_((mass * expected).sum()) / parallel.sum_(mass.sum())
    torch.testing.assert_close(estimate.mean, expected_mean)

    sampler = MetropolisSampler(
        Space([[Q()] * len(basis)]), rule=LocalRule(), n_chains=1, n_discard=1, parallel=parallel
    )
    state = MCState(model, sampler, n_samples=8 * parallel.size, seed=211, parallel=parallel)
    state.sample()
    H = Rows()
    vmc = VMC(H, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.01))
    checkpoint = tmp_path / "routing.chk"
    save_checkpoint(vmc, checkpoint, fingerprint="exact-routing")

    def ordered_batch():
        batch = state.sample()
        assert batch.chain_ids is not None and batch.time_ids is not None
        return SampleBatch(
            batch.configurations[: len(x)],
            chain_ids=batch.chain_ids[: len(x)],
            time_ids=batch.time_ids[: len(x)],
        )

    ordered = ordered_batch()
    routed = state.estimate(H, samples=ordered, estimator=estimator)
    replay_rng, replay_chains = state.sampler_rng.get_state(), state.sampler_state
    estimator_rng = state.estimator_rng.get_state()
    assert routed.samples is ordered

    load_checkpoint(vmc, checkpoint, fingerprint="exact-routing")
    replay = state.estimate(H, samples=ordered_batch())
    torch.testing.assert_close(
        replay.samples.configurations, ordered.configurations, rtol=0, atol=0
    )
    torch.testing.assert_close(replay.samples.chain_ids, ordered.chain_ids, rtol=0, atol=0)
    torch.testing.assert_close(replay.samples.time_ids, ordered.time_ids, rtol=0, atol=0)
    torch.testing.assert_close(replay.values, routed.values, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(replay.weights, routed.weights, rtol=0, atol=0)
    assert torch.equal(state.sampler_rng.get_state(), replay_rng)
    assert torch.equal(state.estimator_rng.get_state(), estimator_rng)
    chains = state.sampler_state
    assert isinstance(chains, SamplerState) and isinstance(replay_chains, SamplerState)
    assert torch.equal(chains.configurations, replay_chains.configurations)
    assert (chains.sweeps, chains.accepted, chains.attempts) == (
        replay_chains.sweeps,
        replay_chains.accepted,
        replay_chains.attempts,
    )
    routed_stats, replay_stats = (
        energy_statistics(run.samples, run.values, run.weights, run.mean, parallel=parallel)
        for run in (routed, replay)
    )
    np.testing.assert_allclose(astuple(routed_stats), astuple(replay_stats), rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError, match="centered moments"):
        energy_statistics(
            routed.samples,
            routed.values,
            routed.weights,
            routed.mean,
            parallel=parallel,
            m2_real=routed.values.real if parallel.rank == 0 else None,
        )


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
def test_full_update_and_resume(distributed_device, tmp_path, complex_phase):
    parallel, device = SampleParallel(dist.group.WORLD), distributed_device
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
    assert isinstance(path, str)
    save_checkpoint(vmc, path, fingerprint=str(complex_phase))
    if parallel.rank == 0:
        with h5py.File(os.path.join(path, "checkpoint.chk"), "r") as saved:
            ranks = saved["ranks"]
            assert isinstance(ranks, h5py.Group)
            assert saved.attrs["complete"] and set(ranks) == {str(i) for i in range(parallel.size)}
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
    torch.testing.assert_close(
        copies.reshape(parallel.size, 6), result.state.model.theta.expand(parallel.size, 6)
    )

    if complex_phase:
        # A bad chain on rank one must leave the next update intact on every peer.
        dist.barrier(group=parallel.group)
        if parallel.rank == 0:
            with h5py.File(os.path.join(path, "checkpoint.chk"), "r+") as saved:
                del saved["ranks/1/chains/configurations"]
        dist.barrier(group=parallel.group)
        with pytest.raises(RuntimeError, match="checkpoint failed on one or more ranks"):
            load_checkpoint(result, path, fingerprint=str(complex_phase))
        assert result.iteration == vmc.iteration
        assert result.state.sampler_state.configurations is chain
        assert abs(result.step().energy - vmc.step().energy) < 1e-12
        torch.testing.assert_close(
            result.state.model.theta, vmc.state.model.theta, atol=1e-12, rtol=0
        )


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
    from tests._fixtures.dense import spin_h

    parallel, device = workers
    h = spin_h(4, x=-1, zz=0)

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
    message = "exceed sampling budget" if parallel.rank == 0 else "exceeded memory on another rank"
    with pytest.raises(MemoryError, match=message):
        replay.state.sample()


def test_tensor_network_sharded_force_sampling_and_restart(distributed_device, tmp_path):
    qtn = pytest.importorskip("quimb.tensor")
    from nqs_torch.models import TensorNetworkWavefunction
    from nqs_torch.sampler import AutoregressiveSampler
    from tests._fixtures.dense import spin_h

    parallel, device = SampleParallel(dist.group.WORLD), distributed_device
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
    assert isinstance(path, str)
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


def test_sampler_global_coverage_and_tempered_shift(distributed_device):
    from nqs_torch.stats import sampling_statistics

    group = SampleParallel(dist.group.WORLD)
    device = distributed_device
    from types import SimpleNamespace

    from nqs_torch.driver._loop import run_steps

    reports, flags = [], []
    driver = SimpleNamespace(
        iteration=0, state=SimpleNamespace(parallel=group, model=TinyModel(device, False))
    )

    def step(*, diagnostics):
        flags.append(diagnostics)
        driver.iteration += 1
        return driver.iteration

    driver.step = step
    run_steps(driver, 3, None, 1)
    assert flags == [False, False, True]
    flags.clear()
    run_steps(driver, 4, None, 2, log=reports.append if group.rank == 0 else None)
    assert flags == [False, True, False, True]
    assert reports == ([5, 7] if group.rank == 0 else [])
    with pytest.raises(TypeError, match="log expects"):
        run_steps(driver, 1, None, 1, log=42 if group.rank == 0 else None)
    raw = torch.full((2, 4), 1 + 2j, dtype=torch.complex128, device=device)
    view = raw[:, ::2].conj() if group.rank % 2 else raw[:, :2].conj()
    assert group.sum_(view) is view
    torch.testing.assert_close(view, torch.full_like(view, group.size * (1 - 2j)))
    space = Space([[Q(), Q(), Q()]])
    model = TinyModel(device, False)

    def stay(space, x, *, generator):
        return x, None

    sampler = MetropolisSampler(space, rule=stay, n_chains=1, n_discard=0, sampling_power=1.0)
    state = MCState(model, sampler, n_samples=8 * group.size, parallel=group)
    state.sampler_state = SamplerState(torch.tensor([[group.rank % 2]], device=device))
    sample = state.sample()
    assert sampler.parallel.group is None
    all_logs = model(torch.tensor([[0], [1]], device=device))
    torch.testing.assert_close(sample.weights, (sample.log_psi - all_logs.max()).exp())
    stats = sampling_statistics(sample, sample.log_psi, state=state.sampler_state, parallel=group)
    assert stats.distinct_configurations == 2 and stats.static_chains == group.size
    assert stats.status == "frozen" and stats.split_r_hat == float("inf")
    state.n_samples = 1
    sample = state.sample()
    stats = sampling_statistics(
        sample, sample.configurations[:, 0], state=state.sampler_state, parallel=group
    )
    assert stats.draws == stats.distinct_configurations == stats.chains == 1
    assert stats.effective_samples is None


def test_mcstate_shared_draw_with_empty_rank(distributed_device):
    from nqs_torch.memory import MemoryPolicy

    parallel = SampleParallel(dist.group.WORLD)
    space = Space([[Q(), Q()]])
    sampler = MetropolisSampler(space, rule=LocalRule(), n_chains=2, n_discard=1)
    state = MCState(sampler, TinyModel(distributed_device, True), parallel=parallel, n_samples=1)
    state.memory = MemoryPolicy(1 if parallel.rank == 0 else 8 << 20)
    initial_rng = state.sampler_rng.get_state()
    with pytest.raises(MemoryError):
        state.sample()
    installed = torch.tensor(int(state._memory_plan is not None), device=distributed_device)
    assert not parallel.max_(installed).item()
    assert torch.equal(initial_rng, state.sampler_rng.get_state())
    state.memory = MemoryPolicy(8 << 20)
    batch = state.sample_batch
    assert len(batch.configurations) == state.n_samples_per_rank
    assert state.samples.numel() == state.n_samples_per_rank
    assert state.sampling_statistics().draws == 1
    assert state.sample_batch is batch
    if parallel.rank == 0:
        batch.configurations.zero_()
    assert state.sample_batch is not batch
    state.n_samples = 16 * parallel.size
    assert state.samples.shape == (2, 8, 1)
    stats = state.sampling_statistics(lambda x: x[:, 0])
    assert stats.draws == state.n_samples and stats.chains == 2 * parallel.size
    state.initialize_chains([parallel.rank % 2])
    initial = state.sampler_state
    assert isinstance(initial, SamplerState)
    assert initial.configurations.device == distributed_device
    with pytest.raises((ValueError, RuntimeError)):
        state.initialize_chains([2 if parallel.rank == 0 else 0])
    assert state.sampler_state is initial
    rng = state.sampler_rng.get_state()
    with pytest.raises((ValueError, RuntimeError)):
        state.initialize_chains([[0], [1]], weights=[0, parallel.rank])
    assert torch.equal(state.sampler_rng.get_state(), rng) and state.sampler_state is initial
    assert state.sampling_statistics().draws == state.n_samples
