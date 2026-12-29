"""Constrained proposals and weighted energy uncertainties."""

import pytest
import torch

from nqs_torch.hilbert import Q, Space
from nqs_torch.sampler import (
    MetropolisSampler,
    SampleBatch,
)
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    DoubleExcitationRule,
    FermionHopRule,
    IndependentRule,
    SpinExchangeRule,
)
from nqs_torch.stats import energy_statistics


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
