"""Metropolis correctness, estimator substitution and exact resume."""

import json
from functools import partial
from hashlib import file_digest
from math import log
from types import SimpleNamespace

import h5py
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import _identity, load_checkpoint, load_model_state, save_checkpoint
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import _values
from nqs_torch.models import NNBF
from nqs_torch.sampler import (
    ExactSampler,
    MetropolisSampler,
    ParallelTempering,
    SampleBatch,
    SamplerState,
)
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    DoubleExcitationRule,
    FermionHopRule,
    HamiltonianRule,
    IndependentRule,
    LocalRule,
    SpinExchangeRule,
    UniformExcitationRule,
)
from nqs_torch.stats import energy_statistics
from nqs_torch.vqs import MCState

from .test_core import single_site


def test_hamiltonian_proposal_probabilities_and_reverse_edges():
    # Unequal row masses, complex phases, a one-way edge and an isolated state.
    matrix = torch.tensor(
        [[0, 3j, 1, 0], [-2j, 0, 2, 0], [0, 4, 0, 0], [0, 0, 0, 0]],
        dtype=torch.complex128,
    )

    class Operator:
        def connections(self, x):
            values = matrix[x[:, 0]]
            owner, target = values.nonzero(as_tuple=True)
            offsets = torch.nn.functional.pad((values != 0).sum(1).cumsum(0), (1, 0))
            return Connections(
                values.diagonal().new_zeros(len(x)), offsets, target[:, None], values[owner, target]
            )

    def check(rule, space, states, proposal):
        rng = torch.Generator(device=states.device).manual_seed(1739)
        inputs = states.repeat_interleave(3072, dim=0)
        moves, correction = rule(space, inputs, generator=rng)
        bins = (moves[:, None] == states).all(-1)
        assert bins.any(1).all()
        target = bins.long().argmax(1)
        source = torch.arange(len(states), device=states.device).repeat_interleave(3072)
        expected = proposal[target, source].log() - proposal[source, target].log()
        torch.testing.assert_close(correction, expected, atol=1e-12, rtol=1e-12)
        observed = bins.view(len(states), 3072, -1).double().mean(1)
        torch.testing.assert_close(observed, proposal, atol=0.035, rtol=0)
        empty, ratios = rule(space, inputs[:0], generator=rng)
        assert empty.shape == inputs[:0].shape and ratios.shape == (0,)

    proposal = matrix.abs()
    proposal[-1, -1] = 1
    check(
        HamiltonianRule(Operator()),
        None,
        torch.arange(4)[:, None],
        proposal / proposal.sum(1, keepdim=True),
    )

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(1, 1))
    h1 = torch.tensor([[0, 2, 0, 0], [2, 0, 3, 0], [0, 3, 0, 0], [0, 0, 0, 0]], dtype=torch.float64)
    h = driver.get_qc_hamiltonian(h1e=h1, g2e=torch.zeros((4,) * 4, dtype=h1.dtype))
    proposal = h1.clone()
    proposal[-1, -1] = 1
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        check(
            HamiltonianRule(h),
            h.space,
            torch.eye(4, device=device, dtype=torch.int64),
            (proposal / proposal.sum(1, keepdim=True)).to(device),
        )


@pytest.mark.parametrize("sites,restricted,cap", [(24, True, 1024), (32, False, 512)])
def test_cpu_direct_estimator_tiles_nnbf(monkeypatch, sites, restricted, cap):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(sites, target=driver.Q(sites, 0))
    i = torch.ones(sites - 1, dtype=torch.float64).diag(1)
    H = driver.get_qc_hamiltonian(h1e=i + i.T, g2e=torch.zeros((sites,) * 4, dtype=i.dtype))
    x = H.space.random_states(3, generator=torch.Generator().manual_seed(17))
    model = NNBF(H.space, hidden_sizes=(3,), spin_restricted=restricted)
    seen = []
    evaluate = _values._evaluate

    def observe(model, states, chunk_size):
        seen.append(chunk_size)
        return evaluate(model, states, chunk_size)

    monkeypatch.setattr(_values, "_evaluate", observe)
    estimator = partial(LocalEnergyEstimator, method="direct", threshold=0.01, n_draws=3)
    auto = estimator()
    reference = estimator(execution="torch")
    a, b = [torch.Generator().manual_seed(5) for _ in range(2)]
    ab = auto(H, model, x, generator=a)
    bb = reference(H, model, x, generator=b)
    torch.testing.assert_close(ab, bb, atol=2e-12, rtol=0)
    assert seen == [cap, 4096] and torch.equal(a.get_state(), b.get_state())
    estimator(chunk_size=128)(H, model, x, generator=a)
    assert seen[-1] == 128
    with pytest.raises(TypeError, match="integer"):
        # Deliberately exercise the public runtime validation with a float.
        estimator(chunk_size=2048.0)(H, model, x)  # pyright: ignore[reportArgumentType]


def test_energy_statistics_scale_before_squaring_sparse_scores():
    rows = torch.arange(4)[:, None]
    samples = SampleBatch(rows, counts=torch.tensor([1, 1, 2, 0]))
    weights = torch.tensor([0.5, 0.5, 1e-200, 0.0], dtype=torch.float64)
    values = torch.tensor([0, 0, 1e200 + 1e200j, 1e200], dtype=torch.complex128)
    stats = energy_statistics(samples, values, weights, values.new_tensor(1 + 1j))
    # Per-draw scores are -1/2, -1/2, +1/2, +1/2 up to FP64 precision.
    assert stats.observation_variance == pytest.approx(2e200, rel=1e-14)
    assert stats.effective_samples == pytest.approx(2.0)
    assert stats.standard_error == pytest.approx(2**0.5)
    # The square of the rare per-draw weight underflows before multiplying the moment.
    m2 = weights.new_tensor([0, 0, 4e300, 0])
    noise = energy_statistics(
        samples, values.zero_(), weights, values.new_zeros(()), m2_real=m2, m2_abs=m2
    )
    assert noise.observation_variance == pytest.approx(2e100, rel=1e-14)
    assert noise.standard_error == pytest.approx(2**0.5 * 1e-50, rel=1e-14, abs=0)


def test_energy_statistics_pairs_autocovariances_from_lag_zero():
    values = torch.tensor([3, 3, -2, -2, 3, 3, -4, -4], dtype=torch.float64)
    weights = torch.full_like(values, 1 / len(values))
    times = torch.arange(len(values))
    samples = SampleBatch(times[:, None], chain_ids=torch.zeros_like(times), time_ids=times)
    stats = energy_statistics(samples, values, weights, torch.dot(weights, values))
    # Lag sums start 76, 14, -48, -7. Only the pair (0, 1) contributes.
    tau = 1 + 2 * 14 / 76
    assert stats.autocorrelation_time == pytest.approx(tau)
    assert stats.effective_samples == pytest.approx(8 / tau)
    assert stats.standard_error == pytest.approx((76 / (8 * 7) * tau) ** 0.5)


def test_energy_statistics_preserves_lag_pairs_with_sparse_time_ids():
    values = torch.tensor([1, 1, 1, -1, -1, -1, -1], dtype=torch.float64)
    weights = torch.full_like(values, 1 / len(values))
    mean = torch.dot(weights, values)
    chains = torch.tensor([0, 0, 0, 0, 0, 101, 101])
    configurations = torch.zeros((len(values), 1), dtype=torch.int64)
    low, high = torch.iinfo(torch.int64).min, torch.iinfo(torch.int64).max
    sparse = torch.tensor([low, low + 1, low + 2, high - 1, high, low, low + 1])
    dense = torch.tensor([0, 1, 2, 7, 8, 0, 1])
    expected, observed = [
        energy_statistics(
            SampleBatch(configurations, chain_ids=chains, time_ids=times),
            values,
            weights,
            mean,
            max_lag=4,
        )
        for times in (dense, sparse)
    ]
    assert observed.autocorrelation_time > 1
    assert observed.autocorrelation_time == pytest.approx(expected.autocorrelation_time)
    assert observed.standard_error == pytest.approx(expected.standard_error)
    assert observed.effective_samples == pytest.approx(expected.effective_samples)


def test_independent_table_reaches_narrow_intervals_and_corrects_actual_mass(monkeypatch):
    # All four narrow intervals fit between adjacent FP32 values near one.
    space = Space([[Q(groups=())] * 6])
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        rows = torch.arange(6, device=device)[:, None]
        rule = IndependentRule(space, rows, [2**30, 1, 0, 1, 1, 1])
        levels = 2**52
        widths = rule._cdf.diff(prepend=rule._cdf.new_zeros(1))
        assert int(rule._cdf[-1]) == levels
        assert widths[2] == 0 and (widths[[1, 3, 4, 5]] > 0).all()
        expected = widths.to(torch.float64) / levels
        prior = torch.full_like(expected, 1 / 6)
        torch.testing.assert_close(
            rule._log_mass(rows, prior.log()).exp(), (expected + prior) / 2, atol=1e-15, rtol=0
        )
        # Hit both inclusive ends of every nonempty integer interval.
        valid = widths.nonzero().flatten()
        ends = rule._cdf[valid]
        draws = torch.cat((ends - widths[valid], ends - 1))
        rng = torch.Generator(device=device).manual_seed(987)
        with monkeypatch.context() as scope:

            def quantiles(high, size, *, device, generator):
                assert high == levels and size == draws.shape and generator is rng
                return draws

            scope.setattr(torch, "randint", quantiles)
            assert torch.equal(rule._draw_table(len(draws), rng), valid.repeat(2))


def test_independent_rule_uses_total_mass_on_and_off_the_table():
    zero, one = Q(0, groups=("U1",)), Q(1, groups=("U1",))
    for prefix in (0, 64):
        # All rows of the longer encoding share their low word.
        space = Space([[zero]] * prefix + [[zero, one]] * 3, sector={0: 1})
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            states = torch.nn.functional.pad(
                torch.eye(3, dtype=torch.int64, device=device), (prefix, 0)
            )
            table = states[[2, 0]]
            weights = torch.tensor([1.0, 2.0], dtype=torch.float64, device=device)
            rule = IndependentRule(space, table, weights, table_probability=0.75)
            tiny = IndependentRule(space, table, [1e-100, 2e-100], table_probability=0.75)
            table.zero_()
            weights.zero_()
            # The viable-prefix law for a single particle is (1/2, 1/4, 1/4).
            prob = torch.tensor([0.625, 0.0625, 0.3125], dtype=torch.float64, device=device)
            x = states.repeat_interleave(4096, 0)
            rng = torch.Generator(device=device).manual_seed(936413)
            y, correction = rule(space, x, generator=rng)
            replay = tiny(space, x, generator=torch.Generator(device=device).manual_seed(936413))
            torch.testing.assert_close((y, correction), replay, atol=1e-13, rtol=0)
            assert space.contains(y).all()
            src = x[:, -3:].argmax(1)
            dst = y[:, -3:].argmax(1)
            torch.testing.assert_close(
                correction, prob[src].log() - prob[dst].log(), atol=1e-13, rtol=0
            )
            torch.testing.assert_close(
                y[:, -3:].reshape(3, 4096, 3).double().mean(1),
                prob.expand(3, 3),
                atol=0.035,
                rtol=0,
            )
            empty, ratio = rule(space, x[:0], generator=rng)
            assert empty.shape == x[:0].shape and ratio.shape == (0,)
            with pytest.raises(ValueError, match="distinct"):
                IndependentRule(space, states[[0, 0]], [1, 2])
            with pytest.raises(ValueError, match="sector"):
                IndependentRule(space, table, [1, 2])
            for bad in ([0, 0], [-1, 1], [1, float("inf")], [1, float("nan")]):
                with pytest.raises(ValueError, match="weights"):
                    IndependentRule(space, states[:2], bad)
            with pytest.raises(ValueError, match="table_probability"):
                IndependentRule(space, states[:2], [1, 1], table_probability=1)


def test_hastings_corrects_independence_rule():
    space = Space([[Q(), Q()]])
    q = torch.tensor([0.2, 0.8], dtype=torch.float64)

    def rule(space, x, *, generator):
        proposed = torch.multinomial(q, len(x), generator=generator, replacement=True)
        return proposed[:, None], (q[x[:, 0]] / q[proposed]).log()

    exact = ExactSampler(space)
    sampler = MetropolisSampler(space, rule=rule, n_chains=1024, n_discard=8)
    target = torch.tensor([0.65, 0.35], dtype=torch.float64)

    def model(x):
        return target[x[:, 0]].log() / 2

    for source in (sampler, exact):
        sample, _ = source.sample(
            model, n_samples=24_576, generator=torch.Generator().manual_seed(801)
        )
        probability = sample.configurations.double().mean().item()
        assert probability == pytest.approx(0.35, abs=0.03)
    p01 = q[1] * min(1, (target[1] * q[0] / (target[0] * q[1])).item())
    p10 = q[0] * min(1, (target[0] * q[1] / (target[1] * q[0])).item())
    torch.testing.assert_close(target[0] * p01, target[1] * p10)


def test_persistent_rethermalization_matches_explicit_discard():
    space = Space([[Q(), Q()]] * 3)

    def make_sampler(warmup):
        return MetropolisSampler(
            space, rule=LocalRule(), n_chains=17, sweep_size=2, n_discard=3, n_rethermalize=warmup
        )

    with pytest.raises(ValueError, match="n_rethermalize"):
        make_sampler(-1)

    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        sampler = make_sampler(2)
        plain = make_sampler(0)
        rng = torch.Generator(device=device).manual_seed(243)
        other = torch.Generator(device=device).manual_seed(243)
        theta = torch.tensor(0.4, dtype=torch.float64, device=device)

        def model(x):
            return theta * x.sum(1)

        def draw(source, gen, size, previous):
            batch, state = source.sample(model, n_samples=size, generator=gen, state=previous)
            assert state is not None
            return batch, state

        cold, state = draw(sampler, rng, 17, None)
        reference, previous = draw(plain, other, 17, None)
        assert state.sweeps == previous.sweeps == 4
        assert torch.equal(cold.configurations, reference.configurations)
        theta.neg_()
        _, previous = draw(plain, other, 34, previous)
        expected, final = draw(plain, other, 23, previous)
        batch, persistent = draw(sampler, rng, 23, state)
        assert torch.equal(rng.get_state(), other.get_state())
        assert torch.equal(batch.configurations, expected.configurations)
        assert batch.log_psi is not None and expected.log_psi is not None
        assert batch.time_ids is not None and expected.time_ids is not None
        assert torch.equal(batch.log_psi, expected.log_psi)
        assert torch.equal(batch.time_ids, expected.time_ids)
        assert torch.equal(persistent.configurations, final.configurations)
        assert persistent.sweeps == final.sweeps == 8
        assert persistent.attempts == final.attempts == 68
        assert persistent.accepted == final.accepted


def test_tempered_sampling_recovers_born_weights_without_overflow():
    log_ratio = log(3.0)
    sampler = MetropolisSampler(
        Space([[Q(), Q()]]), rule=LocalRule(), n_chains=1024, n_discard=24, sampling_power=1.0
    )

    def model(x):
        bit = x[:, 0].double()
        return torch.complex(1000 + bit * log_ratio, bit)

    samples, _ = sampler.sample(
        model, n_samples=32_768, generator=torch.Generator().manual_seed(1907)
    )
    x = samples.configurations
    torch.testing.assert_close(samples.log_psi, model(x), atol=0, rtol=0)
    torch.testing.assert_close(
        samples.weights, ((x[:, 0].double() - 1) * log_ratio).exp(), atol=2e-13, rtol=0
    )
    assert x.double().mean().item() == pytest.approx(0.75, abs=0.02)
    assert samples.normalized_weights().dot(x[:, 0].double()).item() == pytest.approx(0.9, abs=0.01)


def test_double_move_and_constrained_support_in_fixed_irrep():
    groups = ("U1Fermi", "AbelianPG")
    sites = [[Q(0, 0, groups=groups), Q(1, g, groups=groups)] for g in (0, 0, 1, 1)]
    space = Space(sites, sector={0: 2, 1: 0})
    x = space.index.unrank(torch.arange(2))
    y = x.repeat(128, 1)
    rng = torch.Generator().manual_seed(821)
    proposed, _ = FermionHopRule()(space, y, generator=rng)
    assert not space.contains(proposed).any()
    proposed, _ = DoubleExcitationRule()(space, y, generator=rng)
    assert (space.contains(proposed) & (proposed != y).any(1)).any()
    sampler = MetropolisSampler(
        space,
        n_chains=128,
        rule=CompositeRule((FermionHopRule(), DoubleExcitationRule(), ConstrainedRule())),
    )
    sample, _ = sampler.sample(
        lambda x: torch.zeros_like(x[:, 0], dtype=torch.float64), n_samples=1024, generator=rng
    )
    assert space.contains(sample.configurations).all()
    assert torch.unique(sample.configurations, dim=0).shape[0] == 2


def test_fermionic_edges_keep_a_symmetric_opposite_move():
    groups = ("U1Fermi", "U1")
    basis = [Q(*v, groups=groups) for v in ((0, 0), (1, 1), (1, -1), (2, 0))]
    space = Space([basis] * 3, sector={0: 2, 1: 0})
    x = torch.tensor([[1, 0, 2]]).expand(64, -1)
    rule = FermionHopRule(((0, 1),))
    rng = torch.Generator().manual_seed(812)
    y, correction = rule(space, x, generator=rng)
    expected_moved = y[:, 1] == 1
    assert correction is None and space.contains(y).all()
    assert expected_moved.any() and (~expected_moved).any()
    assert torch.equal(y[:, 2], x[:, 2])
    again, _ = rule(space, y, generator=torch.Generator().manual_seed(812))
    torch.testing.assert_close(again, x)


@pytest.mark.gpu
def test_cuda_excitation_preserves_proposals_and_generator(monkeypatch):
    from nqs_torch.sampler import rules

    sz = ("U1Fermi", "U1")
    sgf = ("U1Fermi",)
    spin_site = [Q(*v, groups=sz) for v in ((0, 0), (1, 1), (1, -1), (2, 0))]
    spinor_site = [Q(0, groups=sgf), Q(1, groups=sgf)]
    spaces = (
        Space([spin_site] * 11, sector={0: 10, 1: 2}),
        Space([spin_site] * 5, sector={0: 4, 1: 4}),
        Space([spinor_site] * 51, sector={0: 23}),
        Space([spinor_site] * 1, sector={0: 0}),
        Space([spin_site] * 3, sector={0: 6, 1: 0}),
        Space([spin_site] * 7, sector={0: 5}),
        Space([spinor_site] * 128, sector={0: 29}),
    )
    for space in spaces:
        sample = space.random_states(61, generator=torch.Generator().manual_seed(822)).cuda()
        storage = torch.empty(
            (len(sample), sample.shape[1] * 2), device=sample.device, dtype=sample.dtype
        )
        x = storage[:, ::2]
        x.copy_(sample)
        if space.fermion_layout[0] == 2:
            rng = torch.Generator(device=x.device).manual_seed(924)
            cloned = rng.clone_state()
            swapped, correction = SpinExchangeRule()(space, x, generator=rng)
            with monkeypatch.context() as scope:
                scope.setattr(rules, "use_triton_fermion_moves", lambda *_: False)
                expected, _ = SpinExchangeRule()(space, x, generator=cloned)
            assert torch.equal(swapped, expected)
            assert torch.equal(rng.get_state(), cloned.get_state())
            eligible = (x == 1).any(1) & (x == 2).any(1)
            assert correction is None and space.contains(swapped).all()
            assert torch.equal((swapped != x).sum(1), eligible.long() * 2)
            assert torch.equal((x & 1) + (x >> 1), (swapped & 1) + (swapped >> 1))
        for rule in (
            FermionHopRule(),
            DoubleExcitationRule(),
            UniformExcitationRule(),
            UniformExcitationRule(include_doubles=False),
        ):
            a = torch.Generator(device=x.device).manual_seed(923)
            b = a.clone_state()
            observed, ratio = rule(space, x, generator=a)
            with monkeypatch.context() as scope:
                scope.setattr(rules, "use_triton_fermion_moves", lambda *_: False)
                expected, _ = rule(space, x, generator=b)
            assert ratio is None
            assert torch.equal(observed, expected)
            assert torch.equal(a.get_state(), b.get_state())


def test_uniform_excitation_counts_every_small_sz_and_sgf_move_once(monkeypatch):
    groups = ("U1Fermi", "U1")
    basis = [Q(*v, groups=groups) for v in ((0, 0), (1, 1), (1, -1), (2, 0))]
    sz = Space([basis] * 3, sector={0: 2, 1: 0})
    sgf = Space([[Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))]] * 4, sector={0: 2})
    rule = UniformExcitationRule()
    generator = torch.Generator().manual_seed(888)
    draws = 8192
    for space in (sz, sgf):
        n = space.index.dimension
        starts = space.index.unrank(torch.arange(n)).repeat_interleave(draws, dim=0)
        proposed, correction = rule(space, starts, generator=generator)
        assert correction is None and space.contains(proposed).all()
        targets = space.index.rank(proposed)
        encoded = targets + n * torch.arange(n).repeat_interleave(draws)
        counts = torch.bincount(encoded, minlength=n * n).reshape(n, n)
        torch.testing.assert_close(
            counts.double() / draws,
            torch.full((n, n), 1 / n, dtype=torch.float64),
            atol=0.016,
            rtol=0,
        )

    # Visit each proposal index once, including the null move and unequal spin channels.
    singles = UniformExcitationRule(include_doubles=False)
    open_shell = Space([basis] * 4, sector={0: 3, 1: 1})
    for space, width in ((open_shell, 2), (sgf, 1)):
        states = space.index.unrank(torch.arange(space.index.dimension))
        bits = (states[..., None] >> torch.arange(width)) & 1
        distance = (bits[:, None] != bits[None]).sum(dim=(-1, -2))
        expected = distance <= 2
        size = int(expected[0].sum())
        starts = states.repeat_interleave(size, dim=0)

        def every_index(high, shape, *, device, generator):
            assert high == size and shape == (len(starts),)
            return torch.arange(len(starts), device=device) % high

        with monkeypatch.context() as scope:
            scope.setattr(torch, "randint", every_index)
            proposed, correction = singles(space, starts, generator=generator)
        assert correction is None and space.contains(proposed).all()
        neighbors = space.index.rank(proposed).view(len(states), size)
        observed = torch.zeros_like(expected, dtype=torch.int64)
        observed.scatter_add_(1, neighbors, torch.ones_like(neighbors))
        torch.testing.assert_close(observed, expected.long())


@pytest.mark.parametrize("tempered", [False, True])
def test_checkpoint_restores_random_estimator_and_persistent_chains(tmp_path, tempered):
    H = single_site(torch.tensor([[0, -1.0], [-1.0, 0.3]], dtype=torch.float64))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor(0.25, dtype=torch.float64))

        def forward(self, x):
            return self.theta * x[:, 0]

    def make():
        model = Model()
        factory = partial(ParallelTempering, betas=(1, 0.5, 0)) if tempered else MetropolisSampler
        sampler = factory(H.space, rule=LocalRule(), n_chains=17, n_discard=3)
        state = MCState(model, sampler, n_samples=73, seed=207)
        return VMC(
            H,
            state=state,
            optimizer=torch.optim.Adam(model.parameters(), lr=0.04),
            estimator=LocalEnergyEstimator(method="direct", threshold=2.0, n_draws=5),
        )

    vmc = make()
    vmc.run(n_steps=3)
    # A public draw advances the persistent chains. Only the diagnostics
    # cache is ephemeral, both training streams must restart at the next draw.
    observed_batch = vmc.state.sample_batch
    assert vmc.state.estimate(H).samples is observed_batch
    save_checkpoint(vmc, tmp_path, fingerprint="two-level-model")
    with h5py.File(tmp_path / "checkpoint.chk", "r") as saved:
        assert saved.attrs["complete"] and saved.attrs["iteration"] == 3
        theta = saved["model/theta"]
        configs = saved["ranks/0/chains/configurations"]
        assert isinstance(theta, h5py.Dataset) and isinstance(configs, h5py.Dataset)
        assert theta.dtype.name == "float64"
        assert configs.shape == (51 if tempered else 17, 1)
    rng = torch.get_rng_state()
    expected = vmc.step()
    resumed = make()
    _ = resumed.state.samples
    load_checkpoint(resumed, tmp_path, fingerprint="two-level-model")
    assert torch.equal(torch.get_rng_state(), rng)
    observed = resumed.step()
    assert observed.iteration == expected.iteration and observed.energy == expected.energy
    assert observed.statistics == expected.statistics
    assert observed.acceptance_rate == expected.acceptance_rate
    torch.testing.assert_close(resumed.state.model.theta, vmc.state.model.theta, atol=0, rtol=0)
    assert isinstance(resumed.state.sampler_state, SamplerState)
    assert isinstance(vmc.state.sampler_state, SamplerState)
    assert torch.equal(
        resumed.state.sampler_state.configurations, vmc.state.sampler_state.configurations
    )
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(resumed, tmp_path, fingerprint="other")
    with h5py.File(tmp_path / "checkpoint.chk", "r+") as saved:
        rank = saved["ranks/0"]
        assert isinstance(rank, h5py.Group)
        rank.create_dataset("device_rng", shape=(16,), dtype="u1")
    before = torch.get_rng_state()
    sampler_rng = resumed.state.sampler_rng.get_state()
    estimator_rng = resumed.state.estimator_rng.get_state()
    theta = resumed.state.model.theta.detach().clone()
    chains = resumed.state.sampler_state
    adam = resumed.optimizer.state[resumed.state.model.theta]
    with pytest.raises(ValueError, match="device type"):
        load_checkpoint(resumed, tmp_path, fingerprint="two-level-model")
    assert resumed.iteration == observed.iteration
    assert resumed.state.sampler_state is chains
    assert resumed.optimizer.state[resumed.state.model.theta] is adam
    assert torch.equal(resumed.state.model.theta, theta)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(resumed.state.sampler_rng.get_state(), sampler_rng)
    assert torch.equal(resumed.state.estimator_rng.get_state(), estimator_rng)


def test_checkpoint_replaces_only_after_a_complete_write(tmp_path, monkeypatch):
    model = nn.Linear(2, 1, dtype=torch.float64)
    model.register_buffer("phase/data", torch.tensor([2 + 3j], dtype=torch.complex128))
    model.register_buffer("reduced_precision", torch.tensor([0.1, -3], dtype=torch.bfloat16))
    model.register_buffer("empty", torch.empty(0, 2, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters())
    vmc = SimpleNamespace(state=SimpleNamespace(model=model), optimizer=optimizer, iteration=17)
    path = tmp_path / "run.chk"
    save_checkpoint(vmc, path, fingerprint="model")
    assert set(tmp_path.iterdir()) == {path}
    assert h5py.is_hdf5(path)
    state = load_model_state(path)
    assert getattr(state, "_metadata") == getattr(model.state_dict(), "_metadata")
    for key, value in model.state_dict().items():
        torch.testing.assert_close(state[key], value, atol=0, rtol=0)
    original = path.read_bytes()

    def fail(_fd):
        raise OSError("simulated disk write failure")

    monkeypatch.setattr("nqs_torch.checkpoint.os.fsync", fail)
    vmc.iteration += 1
    with pytest.raises(OSError, match="disk write failure"):
        save_checkpoint(vmc, path, fingerprint="model")
    assert path.read_bytes() == original and set(tmp_path.iterdir()) == {path}


def test_checkpoint_reads_legacy_manifest(tmp_path):
    model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125, momentum=0.8)
    state = SimpleNamespace(model=model, reset=lambda: None)
    vmc = SimpleNamespace(state=state, optimizer=optimizer, iteration=11)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    saved_weight = model.weight.detach().clone()
    saved_rng = torch.get_rng_state()
    generation = tmp_path / ("a" * 32)
    generation.mkdir()
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": 11},
        generation / "shared.pt",
    )
    torch.save({"cpu_rng": saved_rng}, generation / "rank-0.pt")
    hashes = {}
    for shard in generation.iterdir():
        with shard.open("rb") as stream:
            hashes[shard.name] = file_digest(stream, "sha256").hexdigest()
    manifest = {
        "version": 1,
        "complete": True,
        "identity": _identity(vmc, "legacy"),
        "generation": generation.name,
        "world_size": 1,
        "sha256": hashes,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    vmc.iteration = 0
    optimizer.step()
    torch.rand(4)
    load_checkpoint(vmc, tmp_path, fingerprint="legacy")
    assert vmc.iteration == 11 and torch.equal(saved_rng, torch.get_rng_state())
    assert torch.equal(model.weight, saved_weight)
    assert torch.equal(load_model_state(tmp_path)["weight"], saved_weight)
    assert torch.equal(optimizer.state[model.weight]["momentum_buffer"], model.weight.grad)


def test_spin_exchange_conserves_occupations_and_has_symmetric_support():
    groups = ("U1Fermi", "U1", "AbelianPG")
    sites = [
        [
            Q(0, 0, 0, groups=groups),
            Q(1, 1, g, groups=groups),
            Q(1, -1, g, groups=groups),
            Q(2, 0, 0, groups=groups),
        ]
        for g in (0, 1, 2, 3, 1, 2)
    ]
    space = Space(sites, sector={0: 6, 1: 0, 2: 0})
    starts = torch.tensor([[1, 1, 2, 2, 3, 0], [0, 0, 3, 3, 3, 0]])
    rule = SpinExchangeRule()
    rng = torch.Generator().manual_seed(154)
    x = starts[:1].expand(8192, -1)
    y, ratio = rule(space, x, generator=rng)
    assert ratio is None and space.contains(y).all()
    assert torch.equal(y[:, 4:], x[:, 4:]) and ((x != y).sum(1) == 2).all()
    choices, counts = y.unique(dim=0, return_counts=True)
    assert len(choices) == 4 and (counts - 2048).abs().max() < 200
    back, _ = rule(space, choices.repeat_interleave(2048, 0), generator=rng)
    frequency = (back == x).all(1).reshape(4, -1).double().mean(1)
    torch.testing.assert_close(frequency, torch.full_like(frequency, 0.25), atol=0.04, rtol=0)
    for rows in (starts[1:], starts[:0]):
        torch.testing.assert_close(rule(space, rows, generator=rng)[0], rows)
    spinor = Space([[Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))]], sector={0: 1})
    with pytest.raises(ValueError, match="spatial orbital"):
        rule(spinor, torch.ones(1, 1, dtype=torch.long), generator=rng)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_ordered_metropolis_sweep(device):
    from nqs_torch.memory import _proposal_tensors, _storage_bytes

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    space = Space([[Q()] * 4])
    rows = torch.arange(4, device=device)[:, None]
    weights = torch.tensor([1, 4, 9, 2], dtype=torch.float64, device=device)
    local = LocalRule()
    jump = IndependentRule(space, rows, weights.flip(0), table_probability=0.9)
    with pytest.raises(ValueError, match="nonempty"):
        MetropolisSampler(space, rule=())
    with pytest.raises(ValueError, match="sweep_size"):
        MetropolisSampler(space, rule=(local, jump), sweep_size=1)

    def model(x):
        return weights[x[:, 0]].log() / 2

    start = SamplerState(rows.repeat(16, 1), sweeps=1)
    n = len(start.configurations)
    rng = torch.Generator(device=device).manual_seed(27)
    ref_rng = rng.clone_state()
    combined = MetropolisSampler(space, rule=(local, local, jump), n_chains=n)
    size = _storage_bytes(rows.device, jump.storage_tensors())
    assert _storage_bytes(rows.device, _proposal_tensors(combined)) == size > 0
    batch, end = combined.sample(model, n_samples=2 * n, generator=rng, state=start)
    assert end is not None and batch.log_psi is not None
    current = start
    accepted = 0
    for draw in range(2):
        for rule, count in ((local, 2), (jump, 1)):
            sampler = MetropolisSampler(space, rule=rule, sweep_size=count, n_chains=n)
            _, current = sampler.sample(model, n_samples=n, generator=ref_rng, state=current)
            assert current is not None
            accepted += current.accepted
        assert torch.equal(batch.configurations[draw * n : (draw + 1) * n], current.configurations)
    assert torch.equal(rng.get_state(), ref_rng.get_state())
    assert end.sweeps == 3 and end.attempts == 6 * n and end.accepted == accepted
    assert torch.equal(batch.log_psi, model(batch.configurations))


def test_reference_proposal_has_exact_single_excitation_support():
    groups = ("U1Fermi", "U1", "AbelianPG")
    spin = [
        [
            Q(0, 0, 0, groups=groups),
            Q(1, 1, g, groups=groups),
            Q(1, -1, g, groups=groups),
            Q(2, 0, 0, groups=groups),
        ]
        for g in (0, 1, 1)
    ]
    spinor = [[Q(i, groups=("U1Fermi",)) for i in (0, 1)]] * 4
    for space in (
        Space(spin, sector={0: 2, 1: 0, 2: 0}),
        Space(spin, sector={0: 3}),
        Space(spinor, sector={0: 2}),
        Space(spinor, sector={0: 4}),
    ):
        states = space.index.unrank(torch.arange(space.index.dimension))
        bits = torch.arange(space.fermion_layout[0])
        occupancy = (states[..., None] >> bits) & 1

        def model(x):
            return x.double().sum(1) * (0.13 - 0.3j)

        for ref, pattern in zip(states, occupancy, strict=True):
            table = states[(occupancy != pattern).sum((1, 2)) <= 2]
            expected = IndependentRule.from_model(space, table, model)
            actual = IndependentRule.from_reference(space, ref, model, chunk_size=2)
            assert actual.fingerprint() == expected.fingerprint()
            with pytest.raises(MemoryError, match="rows"):
                IndependentRule.from_reference(space, ref, model, max_rows=0)


@pytest.mark.distributed
def test_parallel_tempering_marginals(distributed_device):
    space = Space([[Q(), Q()]])
    rng = torch.Generator(device=distributed_device).manual_seed(578)
    sampler = ParallelTempering(
        space, betas=(1, 0.5, 0), rule=LocalRule(), n_chains=2048, n_discard=16
    )

    def model(x):
        b = x[:, 0].double()
        return torch.complex(b * log(3), b)

    samples, state = sampler.sample(model, n_samples=32768, generator=rng)
    torch.testing.assert_close(samples.log_psi, model(samples.configurations), atol=0, rtol=0)
    assert state is not None
    assert samples.configurations.double().mean().item() == pytest.approx(0.9, abs=0.015)
    torch.testing.assert_close(
        state.configurations.view(3, -1).double().mean(1),
        torch.tensor([0.9, 0.75, 0.5], device=distributed_device, dtype=torch.float64),
        atol=0.04,
        rtol=0,
    )
    assert state.attempts == 3 * 32768

    def nodal(x):
        return torch.where(x[:, 0] == 0, 0.0, -torch.inf).double()

    initial = sampler.initial_state([0], device=distributed_device)
    samples, state = sampler.sample(nodal, n_samples=4097, generator=rng, state=initial)
    assert state is not None
    assert not samples.configurations.any()
    assert state.configurations.view(3, -1)[-1].any()
    for betas in ((1,), (0, 1), (1, 0.5, 0.5), (1, -1)):
        with pytest.raises(ValueError, match="betas"):
            ParallelTempering(space, betas=betas)


@pytest.mark.parametrize("bad", ["cpu_rng", "model", "optimizer"])
def test_checkpoint_preflight_preserves_live_state(tmp_path, bad):
    model = nn.Linear(2, 1, dtype=torch.float64)
    state = SimpleNamespace(model=model, reset=lambda: None)
    vmc = SimpleNamespace(
        state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.03), iteration=1
    )
    path = tmp_path / "step.h5"
    save_checkpoint(vmc, path, fingerprint="preflight")
    with h5py.File(path, "r+") as file:
        if bad == "cpu_rng":
            del file["ranks/0/cpu_rng"]
            file["ranks/0/cpu_rng"] = torch.zeros(3, dtype=torch.uint8).numpy()
        elif bad == "model":
            del file["model/bias"]
            file["model/bias"] = torch.ones(3, dtype=torch.float64).numpy()
        else:
            vmc.optimizer = torch.optim.Adam([{"params": [model.weight]}, {"params": [model.bias]}])
    with torch.no_grad():
        model.weight.add_(0.1)
    vmc.iteration = 2
    vmc.optimizer.param_groups[0]["lr"] = 0.0001
    rng = torch.get_rng_state()
    params = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(vmc, path, fingerprint="preflight")
    assert vmc.iteration == 2 and vmc.optimizer.param_groups[0]["lr"] == 0.0001
    assert torch.equal(torch.get_rng_state(), rng)
    for old, current in zip(params, model.parameters(), strict=True):
        assert torch.equal(current, old)
