"""Persistent Markov chains, sample reuse and observation weights."""

import pytest
import torch
from torch import nn

from nqs_torch.estimator import observe_counts
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import Jastrow, Slater
from nqs_torch.sampler import (
    MetropolisFermionHop,
    MetropolisSampler,
    SampleBatch,
    SamplerState,
)
from nqs_torch.sampler.rules import FermionHopRule, LocalRule
from nqs_torch.sampler.rules._bonds import _hop
from nqs_torch.vqs import MCState
from tests._fixtures.dense import single_site
from tests._fixtures.samplers import _space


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
    from tests._fixtures.excited import _make_hubbard_3orb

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


def _check_observations(device):
    x = torch.arange(4, device=device)[:, None]
    counts = torch.tensor([3, 0, 5, 2], device=device)
    samples = SampleBatch(x, counts=counts)
    offset = torch.tensor(
        [0, 0, 0, 0, 2 + 2j, 4, 6 + 2j, 8, 0, 0], device=device, dtype=torch.complex128
    )
    parent = torch.tensor([0, 0, 0, 2, 2, 2, 2, 2, 3, 3], device=device)
    base = offset.new_tensor([1e200, 0, 2**53, -1e200j])
    draws = base[parent] + offset
    for chunk in (10, 4, 2, 1):
        cursor = 0

        def read(_, __, rows, *, generator):
            nonlocal cursor
            stop = cursor + len(rows)
            assert torch.equal(rows[:, 0], parent[cursor:stop])
            values = draws[cursor:stop]
            cursor = stop
            return values

        result = observe_counts(read, None, None, samples, None, chunk)
        assert cursor == len(draws)
        torch.testing.assert_close(
            result.values, base + base.new_tensor([0, 0, 4 + 0.8j, 0]), rtol=0, atol=1e-15
        )
        # Center the five small offsets directly so the reference is independent of the merge.
        torch.testing.assert_close(
            result.m2_real, base.real.new_tensor([0, 0, 40, 0]), rtol=1e-15, atol=0
        )
        torch.testing.assert_close(
            result.m2_abs, base.real.new_tensor([0, 0, 44.8, 0]), rtol=1e-15, atol=0
        )


def test_counted_observations_ignore_constant_offsets():
    _check_observations("cpu")


def test_counted_observations_validate_the_window_before_drawing():
    x = torch.zeros(2, 1, dtype=torch.int64)

    def unexpected_draw(*args, **kwargs):
        pytest.fail("invalid or empty counts cannot consume estimator draws")

    for counts, chunk in ((None, 2), ((1, 0), 0), ((-1, 2), 1), ((2**63 - 1, 1), 2)):
        samples = SampleBatch(x, counts=None if counts is None else torch.tensor(counts))
        with pytest.raises(ValueError, match="counts"):
            observe_counts(unexpected_draw, None, None, samples, None, chunk)
    for rows in (0, 2):
        samples = SampleBatch(x[:rows], counts=x[:rows, 0])
        result = observe_counts(unexpected_draw, None, None, samples, None, 2)
        assert result.values.shape == (rows,) and not result.values.count_nonzero()


@pytest.mark.gpu
def test_counted_observations_ignore_constant_offsets_cuda():
    _check_observations("cuda")
