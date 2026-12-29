"""Sampler contracts, sectors and chain diagnostics."""

import math

import pytest
import torch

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
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    FermionHopRule,
    UniformExcitationRule,
)
from nqs_torch.sampler.rules._bonds import _hop
from nqs_torch.stats import sampling_statistics
from nqs_torch.vqs import MCState
from tests._fixtures.samplers import _space


def test_bond_transition_matrix():
    edges = torch.tensor([[0, 1], [0, 2], [2, 3]])
    for spin in (False, True):
        space = _space(4, spin)
        x = space.index.unrank(torch.arange(space.index.dimension))
        pi = torch.linspace(0.2, 1.0, len(x), dtype=torch.double)
        transition = torch.zeros((len(x), len(x)), dtype=torch.double)
        for i, state in enumerate(x):
            # Enumerate the exact spin-resolved legal moves independently of the kernel.
            possible = [state]
            for a, b in edges.tolist():
                for mask in (1, 2) if spin else (1,):
                    if int(state[a] ^ state[b]) & mask:
                        y = state.clone()
                        y[a] ^= mask
                        y[b] ^= mask
                        possible.append(y)
            n = len(possible)
            u = (torch.arange(n, dtype=torch.double) + 0.5) / n
            proposed, corr = _hop(state.expand(n, -1), edges, 1 + int(spin), u)
            assert set(map(tuple, proposed.tolist())) == set(
                map(tuple, torch.stack(possible).tolist())
            )
            j = (proposed[:, None] == x).all(-1).long().argmax(1)
            transition[i, j] = ((pi[j] / pi[i]) * corr.exp()).clamp_max(1) / n
            transition[i, i] += 1 - transition[i].sum()
        flux = pi[:, None] * transition
        torch.testing.assert_close(flux, flux.T)
        assert (transition.diagonal() > 0).all()
        assert (transition.matrix_power(len(x)) > 0).all()


def test_bond_factory_and_mixed_rule():
    bonds = [(1, 0), (0, 1), (1, 2), (2, 3)]

    space = _space(4, False)
    sampler = MetropolisFermionHop(space, bonds=bonds, n_chains=256, n_discard=16, n_rethermalize=2)
    assert isinstance(sampler.rule, FermionHopRule)
    assert sampler.rule.pairs == ((0, 1), (1, 2), (2, 3))
    rng = torch.Generator().manual_seed(137)
    batch, state = sampler.sample(lambda x: x[:, 0].double() * 0.25, n_samples=8192, generator=rng)
    assert space.contains(batch.configurations).all()
    assert batch.configurations[:, 0].double().mean().item() == pytest.approx(
        1 / (1 + math.exp(-0.5)), abs=0.04
    )
    assert state is not None and state.sweeps == 48
    again, _ = sampler.sample(
        lambda x: -x[:, 0].double(), n_samples=256, state=state, generator=rng
    )
    assert again.time_ids is not None and again.time_ids.min() == 51
    torch.testing.assert_close(again.log_psi, -again.configurations[:, 0].double())

    def bad(space, x, *, generator):
        return x[:1], None

    mix = CompositeRule((ConstrainedRule(), bad))
    with pytest.raises(ValueError, match="matching the chain"):
        mix(space, batch.configurations, generator=rng)
    with pytest.raises(ValueError, match="distinct"):
        FermionHopRule([(1, 1)], active=True)


def test_motion_coverage_and_split_statistics():
    chain = torch.arange(4).repeat(8)
    time = torch.arange(8).repeat_interleave(4)
    frozen = SampleBatch((chain % 2)[:, None], chain_ids=chain, time_ids=time)
    stats = sampling_statistics(
        frozen, (chain % 2).double(), state=SamplerState(frozen.configurations[:4], 8, 0, 32)
    )
    assert stats.status == "frozen" and stats.static_chains == 4 and stats.acceptance_rate == 0
    assert stats.split_r_hat == math.inf and stats.effective_samples is None
    assert stats.weight_ess == 32 and stats.effective_configurations == 2
    obs = ((time + chain) % 3).double()
    x = obs.long()[:, None]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(7))
    moving = SampleBatch(x[order], chain_ids=chain[order], time_ids=time[order])
    result = sampling_statistics(moving, obs[order])
    for factor in (1e-240, 1e200):
        scaled = sampling_statistics(moving, obs[order] * factor)
        assert scaled.split_r_hat == pytest.approx(result.split_r_hat)
        assert scaled.effective_samples == pytest.approx(result.effective_samples)
    halves = obs.view(8, 4).T.reshape(8, 4)
    r = math.sqrt(0.75 + float(halves.mean(1).var() / halves.var(1).mean()))
    assert result.split_r_hat == pytest.approx(r)
    assert result.status == "observed" and result.static_chains == 0
    bad = SampleBatch(x, chain_ids=chain, time_ids=time * 0)
    with pytest.raises(ValueError, match="same time"):
        sampling_statistics(bad)
    cold = sampling_statistics(SampleBatch(x[:4], chain_ids=chain[:4], time_ids=time[:4]))
    assert cold.status == "insufficient_history" and cold.autocorrelation_time is None


def test_tree_and_iid_coverage():
    counts = torch.tensor([2, 3, 1])
    x = torch.tensor([[0], [0], [1]])
    weights = torch.tensor([0.1, 0.2, 0.5], dtype=torch.double)
    packed = SampleBatch(x, counts=counts, weights=weights)
    expanded = SampleBatch(
        x.repeat_interleave(counts, 0), weights=weights.repeat_interleave(counts)
    )
    a, b = map(sampling_statistics, (packed, expanded))
    assert a.draws == 6 and a.distinct_configurations == 2
    assert a.weight_ess == pytest.approx(1.3**2 / (0.02 + 0.12 + 0.25))
    assert a.effective_configurations == pytest.approx(1.3**2 / (0.8**2 + 0.5**2))
    assert a.effective_samples == pytest.approx(b.effective_samples)
    torch.manual_seed(30)
    space = _space(4, False)
    model = RNN(space, hidden_size=4)
    states = space.index.unrank(torch.arange(space.index.dimension))
    expected = model(states).real.mul(2).exp()
    for method in ("iid", "tree"):
        sampler = AutoregressiveSampler(space, method=method, validate=True)
        batch, _ = sampler.sample(
            model, n_samples=8192, generator=torch.Generator().manual_seed(80)
        )
        stats = sampling_statistics(batch)
        assert stats.draws == 8192 and stats.weight_ess == pytest.approx(8192)
        match = (batch.configurations[:, None] == states).all(-1)
        actual = batch.normalized_weights() @ match.double()
        torch.testing.assert_close(actual, expected, atol=0.025, rtol=0)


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
