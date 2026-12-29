"""Independent small-space oracles for constrained autoregressive wavefunctions."""

from itertools import product

import numpy as np
import pytest
import torch

from nqs_torch.hilbert import PrefixConstraint, Q, Space
from nqs_torch.models import Autoregressive
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import FullSumState
from tests._fixtures.dense import spin_h
from tests._fixtures.models import Phase, Table, spin_space


def test_prefix_automaton_and_proposal_against_independent_enumeration():
    groups = ("U1", "Z3", "AbelianPG")
    a, b, c = (Q(*v, groups=groups) for v in [(-1, 2, 3), (0, 0, 0), (1, 1, 5)])
    sites = [(a, b, c), (c, a), (b, c, a)]
    for sector in ({}, {0: 0}, {1: 0, 2: 6}):
        space = Space(sites, sector=sector)
        rows = list(product(*[range(len(s)) for s in sites]))

        def legal(x):
            v = [s[i].values for s, i in zip(sites, x, strict=True)]
            total = [sum(q[0] for q in v), sum(q[1] for q in v) % 3, v[0][2] ^ v[1][2] ^ v[2][2]]
            return all(total[i] == t for i, t in sector.items())

        rows = [x for x in rows if legal(x)]
        constraint = space.prefix_constraint
        assert constraint.widths("cpu").tolist() == [len(site) for site in sites]
        for x in rows:
            node = constraint.initial(1, device="cpu")
            logp = 0.0
            for i, xi in enumerate(x):
                choices = {r[i] for r in rows if r[:i] == x[:i]}
                assert constraint.allowed(node, site=i)[0].tolist() == [
                    k in choices for k in range(len(sites[i]))
                ]
                logp -= np.log(len(choices))
                node = constraint.advance(node, site=i, values=torch.tensor([xi]))
            assert space.constrained_proposal.log_probability(
                torch.tensor([x])
            ).item() == pytest.approx(logp)
    with pytest.raises(ValueError, match="empty"):
        PrefixConstraint(Space(sites, sector={0: 100}))
    with pytest.raises(MemoryError):
        PrefixConstraint(space, memory_budget_bytes=16)
    large = Space([(b, c)] * 150, sector={0: 75})
    assert large.index.dimension > 2**127
    assert large.prefix_constraint.nbytes < 2**20
    bad = torch.tensor([-1, 999])
    assert not constraint.allowed(bad, site=0).any()
    assert constraint.advance(bad, site=0, values=bad).tolist() == [-1, -1]

    dims = (3, 1, 5, 2)
    space = Space([tuple(Q() for _ in range(d)) for d in dims])
    generator = torch.Generator().manual_seed(70)
    oracle = generator.clone_state()
    x, logp = space.constrained_proposal.sample(29, generator=generator)
    uniforms = torch.rand((len(dims), len(x)), generator=oracle, dtype=torch.float64)
    expect = torch.stack([(dim * u).long() for u, dim in zip(uniforms, dims, strict=True)], dim=1)
    assert torch.equal(x, expect) and torch.equal(generator.get_state(), oracle.get_state())
    torch.testing.assert_close(logp, x.new_full((len(x),), -np.log(30), dtype=torch.float64))
    assert torch.equal(space.constrained_proposal.log_probability(x), logp)


def test_fullsum_force_matches_dense_rayleigh_finite_differences():
    h = spin_h(3, x=-1, zz=0)
    model = Autoregressive(h.space, Table(2), Phase())
    x = h.index.unrank(torch.arange(8))
    matrix = torch.from_numpy(h.to_scipy_csr().toarray()).to(torch.complex128)
    param = model.amplitude_model.logits
    direction = torch.arange(6, dtype=torch.float64).cos().reshape_as(param)

    def rayleigh():
        psi = model(x).exp()
        return (psi.conj() @ (matrix @ psi) / psi.abs().square().sum()).real

    energy, (grad,) = FullSumState(h.space, model).expect_and_grad(h)
    torch.testing.assert_close(energy.real, rayleigh())
    initial = param.detach().clone()
    with torch.no_grad():
        for eps in (1e-4, 1e-5):
            param.copy_(initial + eps * direction)
            plus = rayleigh()
            param.copy_(initial - eps * direction)
            minus = rayleigh()
            torch.testing.assert_close(
                (plus - minus) / (2 * eps), (grad * direction).sum(), rtol=1e-5, atol=1e-7
            )
        param.copy_(initial)


def test_tree_multinomial_law_budget_and_replay():
    from nqs_torch.sampler._autoregressive import _multinomial_counts

    # At this probability 1-p rounds to one in FP64, yet rare events are observable.
    g = torch.Generator().manual_seed(106)
    logs = torch.tensor([[0.0, np.log(1e-17)]], dtype=torch.float64).expand(256, 2)
    trials = torch.full((256,), 2**53)
    tiny = _multinomial_counts(logs, trials, g)
    assert torch.equal(tiny.sum(1), trials) and 1 <= tiny[:, 1].sum() < 55
    model = Autoregressive(spin_space(2), Table(2))
    x = model.space.index.unrank(torch.arange(4))
    p = (2 * model(x).real.detach()).exp()
    n = 256
    rows = []
    for seed in range(1870, 2126):
        sampler = AutoregressiveSampler(
            model.space, method="tree", traversal=("dfs" if seed % 2 else "bfs")
        )
        batch, _ = sampler.sample(model, n_samples=n, generator=torch.Generator().manual_seed(seed))
        assert batch.counts is not None
        assert int(batch.counts.sum()) == n and (batch.counts > 0).all()
        ranks = model.space.index.rank(batch.configurations)
        assert ranks.unique().numel() == len(ranks)
        rows.append(torch.zeros(4, dtype=torch.float64).scatter_(0, ranks, batch.counts.double()))
    frequency = torch.stack(rows)
    cov = n * (torch.diag(p) - p[:, None] * p)
    assert ((frequency.mean(0) - n * p).abs() < 6 * (cov.diag() / len(rows)).sqrt()).all()
    se = ((cov.diag()[:, None] * cov.diag() + cov.square()) / (len(rows) - 1)).sqrt()
    assert ((frequency.T.cov() - cov).abs() < 6 * se).all()
    model = Autoregressive(spin_space(131), Table(2))
    with torch.no_grad():
        model.amplitude_model.logits[:, 1] = -torch.inf
    sampler = AutoregressiveSampler(
        model.space, method="tree", chunk_size=1, memory_budget_bytes=32000
    )
    rng = torch.Generator().manual_seed(99)
    got, _ = sampler.sample(model, n_samples=2**40, generator=rng)
    assert got.configurations.shape == (1, 131) and not got.configurations.any()
    assert got.counts is not None and got.counts.tolist() == [2**40]
    with pytest.raises(ValueError, match="binomial"):
        sampler.sample(model, n_samples=2**53 + 1, generator=rng)
    with pytest.raises(MemoryError):
        AutoregressiveSampler(model.space, method="tree", memory_budget_bytes=400).sample(
            model, n_samples=1, generator=rng
        )


def test_counted_observations_match_expanded_complex_iid_statistics_and_force():
    from nqs_torch.estimator import LocalEnergyEstimator
    from nqs_torch.sampler import SampleBatch
    from nqs_torch.stats import energy_statistics
    from nqs_torch.vqs import MCState

    h = spin_h(3, x=-1, zz=0)
    model = Autoregressive(h.space, Table(2), Phase())
    state = MCState(model, AutoregressiveSampler(h.space), chunk_size=3)
    x = h.index.unrank(torch.tensor([2, 5, 7, 1]))
    counts = torch.tensor([8, 2, 4, 0])
    weights = torch.tensor([1.0, 0.5, 2.0, 0.25], dtype=torch.float64)

    class Stream:
        def __init__(self):
            self.offset = 0

        def __call__(self, h, m, x, *, generator):
            j = torch.arange(self.offset, self.offset + len(x), dtype=torch.float64)
            self.offset += len(x)
            return torch.complex(1e4 + j.sin() + x[:, 0], j.cos() * 2)

    def compare(counted, flat, est):
        a = state.estimate(h, samples=counted, estimator=est())
        b = state.estimate(h, samples=flat, estimator=est())
        torch.testing.assert_close(a.mean, b.mean)
        torch.testing.assert_close(
            state.expectation_gradient(a)[1], state.expectation_gradient(b)[1]
        )

        def stats(o):
            return energy_statistics(
                o.samples, o.values, o.weights, o.mean, m2_real=o.m2_real, m2_abs=o.m2_abs
            )

        sa, sb = stats(a), stats(b)
        for k in (
            "observation_variance",
            "standard_error",
            "effective_samples",
            "autocorrelation_time",
        ):
            assert getattr(sa, k) == pytest.approx(getattr(sb, k), abs=1e-10)
        return sa

    for weight in (None, weights):
        counted = SampleBatch(x, weights=weight, counts=counts)
        flat = SampleBatch(
            x.repeat_interleave(counts, 0),
            weights=None if weight is None else weight.repeat_interleave(counts),
        )
        for est in (Stream, LocalEnergyEstimator):
            sa = compare(counted, flat, est)
            if weight is None:
                assert sa.effective_samples == pytest.approx(14) and sa.autocorrelation_time == 1
    for method in ("direct", "semistochastic"):
        est = LocalEnergyEstimator(method=method, threshold=2, n_draws=3, chunk_size=3)
        state.estimator_rng.manual_seed(592)
        out = state.estimate(h, samples=SampleBatch(x, counts=counts), estimator=est)
        rng = torch.Generator().manual_seed(592)
        expanded = torch.cat(
            [est(h, model, part, generator=rng) for part in flat.configurations.split(3)]
        )
        assert out.m2_real is not None and out.m2_abs is not None
        for i, observations in enumerate(expanded.split(counts[:3].tolist())):
            delta = observations - observations.mean()
            torch.testing.assert_close(out.values[i], observations.mean())
            torch.testing.assert_close(out.m2_real[i], delta.real.square().sum())
            torch.testing.assert_close(out.m2_abs[i], delta.abs().square().sum())
        assert torch.equal(state.estimator_rng.get_state(), rng.get_state())
