"""Public draw lifecycle, ordered views and compact independent observations."""

import pytest
import torch
from torch import nn

from nqs_torch.hilbert import Q, Space
from nqs_torch.lattice import grid_bonds
from nqs_torch.models import RNN, Slater
from nqs_torch.sampler import (
    AutoregressiveSampler,
    MetropolisFermionHop,
    MetropolisSampler,
    SampleBatch,
    SamplerState,
)
from nqs_torch.sampler.rules import LocalRule, UniformExcitationRule
from nqs_torch.vqs import MCState

from .test_core import single_site


def test_fermion_chain_view_and_discard():
    torch.manual_seed(0)
    space = Space([[Q(i, groups=("U1Fermi",)) for i in (0, 1)]] * 16, sector={0: 5})
    bonds = grid_bonds((16,), periodic=True)
    sampler = MetropolisFermionHop(space, bonds=bonds, n_chains=16, n_discard=1)
    state = MCState(sampler, Slater(space), n_samples=4096, n_discard_per_chain=16)
    rows = state.samples
    batch = state.sample_batch
    assert sampler.n_discard == 1 and sampler.n_rethermalize == 0
    with pytest.raises(ValueError, match="nonnegative"):
        MCState(sampler, state.model, n_discard_per_chain=-1)
    assert rows.shape == (16, 256, 16) and rows.dtype == torch.int64
    assert (rows.sum(-1) == 5).all()
    assert rows.data_ptr() == batch.configurations.data_ptr()
    assert batch.time_ids is not None and batch.time_ids[0] == 17
    assert batch.chain_ids is not None
    for chain in range(16):
        assert torch.equal(rows[chain], batch.configurations[batch.chain_ids == chain])
    assert state.sampling_statistics(lambda x: x[:, 0]).draws == 4096
    assert state.sample_batch is batch
    state.n_samples = 1024
    assert state.samples.shape == (16, 64, 16)
    times = state.sample_batch.time_ids
    assert times is not None and times[0] == 16 + 256 + 16 + 1
    state.n_samples = 19
    assert state.samples.shape == (19, 16)
    assert state.sampling_statistics().draws == 19
    with pytest.raises(ValueError, match="positive"):
        state.n_samples = 0
    assert state.n_samples_per_rank == 19


def test_public_measurements_share_draw_until_invalidated():
    h = single_site(torch.diag(torch.tensor([0.0, 1.0], dtype=torch.double)))

    class Model(nn.Module):
        bias: torch.Tensor

        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.tensor(0.05, dtype=torch.double))
            self.register_buffer("bias", torch.zeros_like(self.a))

        def forward(self, x):
            return (self.a + self.bias) * x[:, 0].double()

    model = Model()
    sampler = MetropolisSampler(h.space, rule=LocalRule(), n_chains=4, n_discard=2)
    state = MCState(model, sampler, n_samples=48)
    with torch.inference_mode():
        batch = state.sample_batch
    # A later gradient must be able to save the cached integer inputs.
    assert not batch.configurations.is_inference()
    rng = state.sampler_rng.get_state()
    expected = state.samples.double().mean()
    assert state.estimate(h).samples is batch
    torch.testing.assert_close(state.expect(h).real, expected)
    energy, (gradient,) = state.expect_and_grad(h)
    torch.testing.assert_close(energy.real, expected)
    torch.testing.assert_close(gradient, 2 * expected * (1 - expected))
    assert torch.equal(state.sampler_rng.get_state(), rng)
    for t in (model.a, model.bias, None):
        with torch.no_grad():
            (state.samples if t is None else t).add_(1)
        assert state.sample_batch is not batch
        batch = state.sample_batch
    chains = state.sampler_state
    state.reset()
    assert state.sampler_state is chains
    assert state.sample_batch is not batch
    forced = state.sample()
    assert state.sample_batch is forced
    state.reset(chains=True)
    assert state.sampler_state is None
    times = state.sample_batch.time_ids
    assert times is not None and times.min() == 3


def test_tree_remains_compressed():
    space = Space([[Q(i, groups=("U1Fermi",)) for i in (0, 1)]] * 4, sector={0: 2})
    model = RNN(space, hidden_size=4)
    sampler = AutoregressiveSampler(space, method="tree")
    state = MCState(sampler=sampler, model=model, n_samples=2**32)
    x = state.samples
    assert x.shape == (6, 4) and x is state.sample_batch.configurations
    counts = state.sample_batch.counts
    assert counts is not None and counts.sum() == 2**32
    assert state.sampling_statistics().draws == 2**32
    with pytest.raises(TypeError, match="Metropolis"):
        MCState(model, sampler, n_discard_per_chain=10)
    with pytest.raises(TypeError, match="initial chains"):
        state.initialize_chains(x[0])
    assert x is state.sample_batch.configurations


def test_user_sampler_inference_and_model_hooks():
    class CustomSampler:
        sampling_key = 0

        def sample(self, model, *, n_samples, generator, state=None):
            x = torch.randint(2, (n_samples, 1), generator=generator)
            return SampleBatch(x, log_psi=model(x)), (state or 0) + 1

    class Model(nn.Module):
        def forward(self, x):
            return x[:, 0].double() * 0

    model = Model()
    seen = []
    model.register_forward_hook(lambda *args: seen.append(True))
    sampler = CustomSampler()
    state = MCState(model, sampler, n_samples=31)
    with torch.inference_mode():
        batch = state.sample_batch
        assert state.samples is batch.configurations
        assert state.sampling_statistics().acceptance_rate is None
        assert seen == [True]
        sampler.sampling_key += 1
        assert state.sample_batch is not batch
        assert seen == [True, True]


def test_explicit_reference_respects_sector_ownership_and_warmup():
    groups = ("U1Fermi", "U1", "AbelianPG")
    charges = [
        [
            Q(0, 0, 0, groups=groups),
            Q(1, 1, g, groups=groups),
            Q(1, -1, g, groups=groups),
            Q(2, 0, 0, groups=groups),
        ]
        for g in (0, 1, 1, 0)
    ]
    space = Space(charges, sector={0: 2, 1: 0, 2: 0})
    sampler = MetropolisSampler(space, rule=UniformExcitationRule(), n_chains=8, n_discard=3)
    state = MCState(Slater(space), sampler, n_samples=25)
    rng = state.sampler_rng.get_state()
    est_rng = state.estimator_rng.get_state()
    reference = torch.tensor([3, 0, 0, 0])
    state.initialize_chains(reference)
    initial = state.sampler_state
    assert isinstance(initial, SamplerState)
    reference.zero_()
    assert initial.configurations.shape == (8, 4)
    assert (initial.configurations[:, 0] == 3).all()
    assert torch.equal(rng, state.sampler_rng.get_state())
    assert torch.equal(est_rng, state.estimator_rng.get_state())
    batch = state.sample_batch
    assert batch.time_ids is not None and batch.time_ids.min() == 4
    assert space.contains(batch.configurations).all()
    with pytest.raises(ValueError, match="sector"):
        state.initialize_chains([1, 2, 0, 0])
    with pytest.raises(ValueError, match="per local chain"):
        state.initialize_chains(initial.configurations[:2])
    assert state.sample_batch is batch
    state.initialize_chains(initial.configurations)
    assert state.sample_batch is not batch
    times = state.sample_batch.time_ids
    assert times is not None and times.min() == 4


def test_automatic_moves_and_weighted_chain_starts():
    from nqs_torch.gradient import weighted_vjp
    from nqs_torch.sampler.rules import ConstrainedRule

    space = Space([[Q(i, groups=("U1Fermi",)) for i in (0, 1)]] * 4, sector={0: 2})
    sampler = MetropolisSampler(space, n_chains=32)
    assert sampler.sweep_size == 4 and sampler.n_discard == 20
    assert isinstance(sampler.rule, tuple) and isinstance(sampler.rule[-1], ConstrainedRule)
    assert isinstance(MetropolisSampler(single_site(torch.eye(2)).space).rule, ConstrainedRule)
    assert MetropolisSampler(space, sweep_size=2, n_discard=0).n_discard == 0
    model = Slater(space)
    state = MCState(model, sampler, n_samples=128)
    rows = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0]])
    rng = state.sampler_rng.get_state()
    estimator = state.estimator_rng.get_state()
    state.initialize_chains(rows, weights=torch.tensor([0.0, 1e-200], dtype=torch.float64))
    initial = state.sampler_state
    assert isinstance(initial, SamplerState) and (initial.configurations == rows[1]).all()
    assert not torch.equal(rng, state.sampler_rng.get_state())
    assert torch.equal(estimator, state.estimator_rng.get_state())
    rng = state.sampler_rng.get_state()
    for w in ([0, 0], [-1, 1], [1, float("nan")], [2]):
        with pytest.raises(ValueError, match="weights"):
            state.initialize_chains(rows, weights=w)
        assert state.sampler_state is initial and torch.equal(rng, state.sampler_rng.get_state())
    assert space.contains(state.samples.reshape(-1, 4)).all()
    with pytest.raises(ValueError, match="vectors"):
        weighted_vjp(model, rows, torch.ones(2, 1), torch.ones(2))


def test_reference_sweep_respects_capacity_and_born_distribution():
    from ._excited import _make_hubbard_3orb

    h = _make_hubbard_3orb()
    space = h.space
    bank = torch.tensor([[3, 0, 0], [0, 3, 0], [3, 0, 0]])

    def model(x):
        return (x[:, 0] - x[:, 2]).double() * 0.25

    with pytest.raises(MemoryError, match="max_rows"):
        MetropolisSampler.from_reference(h, model, bank, max_rows=2)
    from nqs_torch.hamiltonian import PreparedRows

    class External:
        space = h.space

        def prepare_rows(self, *, device):
            assert device == bank.device
            return PreparedRows(h.connections, capacity=8)

    with pytest.raises(MemoryError, match="declared row capacity"):
        MetropolisSampler.from_reference(External(), model, bank, max_rows=8)
    sampler = MetropolisSampler.from_reference(h, model, bank, n_chains=256)
    external = MetropolisSampler.from_reference(External(), model, bank, n_chains=256)

    def draw(source):
        sample, _ = source.sample(model, n_samples=256, generator=torch.Generator().manual_seed(7))
        return sample.configurations

    assert torch.equal(draw(external), draw(sampler))
    states = space.index.unrank(torch.arange(space.index.dimension))
    target = (2 * model(states)).softmax(0)
    batch, _ = sampler.sample(model, n_samples=32768, generator=torch.Generator().manual_seed(8))
    freq = (batch.configurations[:, None] == states).all(-1).double().mean(0)
    torch.testing.assert_close(freq, target, atol=0.012, rtol=0)
