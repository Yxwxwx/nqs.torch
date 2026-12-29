"""Small-sector transition matrices and independent sampler diagnostics."""

import math

import pytest
import torch

from nqs_torch.hilbert import Q, Space
from nqs_torch.models import RNN, Jastrow
from nqs_torch.sampler import (
    AutoregressiveSampler,
    MetropolisFermionHop,
    SampleBatch,
    SamplerState,
)
from nqs_torch.sampler.rules import CompositeRule, ConstrainedRule, FermionHopRule
from nqs_torch.sampler.rules._bonds import _hop
from nqs_torch.stats import sampling_statistics


def _space(n, spin):
    if spin:
        return Space([(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * n, target=Q(2, 0, 0))
    basis = tuple(Q(i, groups=("U1Fermi",)) for i in range(2))
    return Space([basis] * n, sector={0: 2})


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


@pytest.mark.gpu
def test_active_bonds_gpu_and_pair_amplitudes():
    device = torch.device("cuda")
    for spin in (False, True):
        space = _space(37, spin)
        gen = torch.Generator(device=device).manual_seed(11)
        x = space.random_states(293, generator=gen).T.contiguous().T
        rule = FermionHopRule([(i, (i + 1) % 37) for i in range(37)], active=True)
        before = gen.get_state()
        result = rule(space, x, generator=gen)
        gen.set_state(before)
        u = torch.rand(len(x), generator=gen, device=device, dtype=torch.float64)
        reference = _hop(x, torch.tensor(rule.pairs, device=device), int(spin) + 1, u)
        torch.testing.assert_close(result, reference, atol=2e-15, rtol=0)
        model = Jastrow(
            space, encoding="occupation" if spin else "binary", device=device, use_visible_bias=True
        )
        with torch.no_grad():
            model.couplings.normal_(std=0.025)
        plan = model.prepare_metropolis(x)
        assert plan is not None
        fast = plan(x, model(x), x)
        ref = torch.cat([model(part) for part in x.split(31)])
        torch.testing.assert_close(fast, ref, atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(
            torch.autograd.grad(fast.sum(), tuple(model.parameters())),
            torch.autograd.grad(ref.sum(), tuple(model.parameters())),
        )


def test_prepared_moves_obey_hooks_and_fallback():
    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(4, dtype=torch.float64) / 8)
            self.calls = 0

        def forward(self, x):
            return x.double() @ self.weight

        def prepare_metropolis(self, x):
            def evaluate(current, logs, proposed):
                self.calls += 1
                if self.calls % 3 == 0:
                    return None
                return logs + (proposed - current).double() @ self.weight

            return evaluate

    space = _space(4, False)
    sampler = MetropolisFermionHop(space, n_chains=11, n_discard=3)
    model = Linear()

    def sample():
        return sampler.sample(model, n_samples=90, generator=torch.Generator().manual_seed(65))[0]

    first = sample()
    assert model.calls == 12
    torch.testing.assert_close(first.log_psi, model(first.configurations))
    with model.register_forward_hook(lambda *args: None):
        other = sample()
    assert model.calls == 12
    torch.testing.assert_close(other.configurations, first.configurations)


@pytest.mark.gpu
def test_bond_hops_replay_preserves_rng():
    from nqs_torch._dispatch import use_fp64_sampler_graph
    from nqs_torch.models import NNBF

    if not use_fp64_sampler_graph(torch.device("cuda")):
        pytest.skip("requires the qualified CUDA Graph runtime")
    space = _space(8, True)
    torch.manual_seed(410)
    model = NNBF(space, (16,), device="cuda")
    edges = [(i, (i + 1) % 8) for i in range(8)]
    samplers = [
        MetropolisFermionHop(space, bonds=edges, n_chains=64, sweep_size=3, n_discard=2)
        for _ in range(2)
    ]
    samplers[1]._fp64_graph_enabled = False
    gens = [torch.Generator(device="cuda").manual_seed(190) for _ in samplers]
    states: list[SamplerState | None] = [None, None]
    for _ in range(2):
        with torch.no_grad():
            model.orbitals.add_(0.0001)
        batches = []
        for i, sa in enumerate(samplers):
            batch, states[i] = sa.sample(model, n_samples=256, generator=gens[i], state=states[i])
            batches.append(batch)
        torch.testing.assert_close(batches[0].configurations, batches[1].configurations)
        torch.testing.assert_close(batches[0].log_psi, batches[1].log_psi)
        assert torch.equal(gens[0].get_state(), gens[1].get_state())
    report = samplers[0].graph_report()
    assert report is not None and isinstance(report["replays"], int)
    assert report["replays"] > 0
