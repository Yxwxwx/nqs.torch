"""Independent small-space oracles for constrained autoregressive wavefunctions."""

from functools import partial
from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import PrefixConstraint, Q, Space
from nqs_torch.models import Autoregressive
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import FullSumState
from nqs_torch.wavefunction import conditional_log_probs


def spin_space(n):
    return Space([(Q(), Q())] * n)


class Table(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.logits = nn.Parameter(
            torch.arange((dim + 1) * dim, dtype=torch.float64).reshape(dim + 1, dim).sin()
        )

    def forward(self, tokens):
        return self.logits[tokens]


class Phase(nn.Module):
    def forward(self, x):
        return 0.31 * x.double().sum(1)


def transverse_field(n):
    d = HamiltonianDriver()
    d.set_symmetry_groups()
    d.initialize_system(n)
    d.ghamil = d.get_custom_hamiltonian(
        [[(d.Q(), 2)]] * n, [{"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]])}] * n
    )
    return d.get_hamiltonian(d.expr_builder().add_term("X", range(n), -1).finalize())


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


def test_iid_conditionals_normalization_phase_and_registered_model():
    from unittest.mock import patch

    space = Space(
        [(Q(), Q(1, 0, 0)), (Q(), Q(1, 0, 0), Q(2, 0, 0)), (Q(), Q(1, 0, 0))], sector={0: 2}
    )
    model = Autoregressive(space, Table(3), Phase())
    x = space.index.unrank(torch.arange(space.index.dimension))
    logs = model(x)
    chosen = []
    for i in range(3):
        conditionals = conditional_log_probs(model, x[:, :i], site=i)
        assert conditionals is not None
        chosen.append(conditionals.gather(1, x[:, i : i + 1])[:, 0])
    torch.testing.assert_close(torch.stack(chosen).sum(0), 2 * logs.real)
    torch.testing.assert_close((2 * logs.real).exp().sum(), logs.real.new_ones(()))

    class User(nn.Module):
        def forward(self, x):
            return model(x)

    @conditional_log_probs.register(User)
    def external(user, prefix, *, site):
        return model.conditional_log_probs(prefix, site=site)

    rng = torch.Generator().manual_seed(185)
    sampler = AutoregressiveSampler(space, method="iid", validate=True)
    state, chains = sampler.sample(User(), generator=rng, n_samples=4096)
    assert chains is None and state.counts is None
    torch.testing.assert_close(state.log_psi, model(state.configurations))
    expected = (2 * logs.real).exp()
    actual = torch.bincount(space.index.rank(state.configurations), minlength=len(x))
    assert (
        (actual - 4096 * expected).abs() < 6 * (4096 * expected * (1 - expected)).sqrt() + 1
    ).all()
    saved = rng.get_state()
    assert sampler.sample(User(), generator=rng, n_samples=0)[0].configurations.shape == (0, 3)
    assert torch.equal(rng.get_state(), saved)
    with pytest.raises(TypeError, match="conditional"):
        sampler.sample(Phase(), generator=rng, n_samples=1)
    with pytest.raises(ValueError, match="binary"):
        sampler.compile()
    binary = Autoregressive(spin_space(4), Table(2), Phase())
    small = AutoregressiveSampler(binary.space, cache="none")
    g = torch.Generator().manual_seed(133)
    baseline = small.sample(binary, generator=g, n_samples=13)[0]
    compile_graph = torch.compile
    with patch(
        "torch.compile", side_effect=lambda fun, **kw: compile_graph(fun, backend="eager", **kw)
    ):
        small.compile()
    optimized = small.sample(binary, generator=g.manual_seed(133), n_samples=13)[0]
    torch.testing.assert_close(optimized.configurations, baseline.configurations)
    torch.testing.assert_close(optimized.log_psi, baseline.log_psi)
    with pytest.raises(ValueError, match="illegal"):
        model(torch.zeros((1, 3), dtype=torch.long))
    with torch.no_grad():
        model.amplitude_model.logits.fill_(-torch.inf)
    with pytest.raises(ValueError, match="logits"):
        model(x)


def test_fullsum_force_matches_dense_rayleigh_finite_differences():
    h = transverse_field(3)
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

    h = transverse_field(3)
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


def transformer_oracle(device):
    from nqs_torch.driver import VMC
    from nqs_torch.models import Transformer
    from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR
    from nqs_torch.sampler import SampleBatch
    from nqs_torch.vqs import MCState
    from nqs_torch.wavefunction import prepare_autoregressive

    torch.manual_seed(118)
    h = transverse_field(4)
    model = Transformer(
        h.space, d_model=8, n_heads=2, n_layers=2, dim_feedforward=12, device=device
    )
    rows = h.index.unrank(torch.arange(16, device=device))
    direct = model(rows)
    torch.testing.assert_close(
        (2 * direct.real).exp().sum(), direct.real.new_ones(()), rtol=1e-10, atol=1e-11
    )
    measured = {}
    for mode in ("contiguous", "shared_prefix"):
        session = prepare_autoregressive(
            model, space=h.space, device=rows.device, cache=mode, memory_budget_bytes=2**22
        )
        prefix = rows[:1, :0]
        assert session is not None
        cache = session.initial(1)
        for site in range(4):
            logp, updated = session.step(prefix, site=site, cache=cache)
            torch.testing.assert_close(
                logp, model.conditional_log_probs(prefix, site=site), atol=1e-11, rtol=1e-10
            )
            parent = torch.arange(len(prefix), device=device).flip((0,)).repeat_interleave(2)
            cache = session.branch(updated, parent)
            prefix = torch.cat(
                [prefix[parent], torch.arange(2, device=device).repeat(len(prefix))[:, None]], dim=1
            )
        measured[mode] = session.retained(cache)
        session.close()
        with pytest.raises(RuntimeError, match="closed"):
            session.step(prefix[:, :3], site=3, cache=cache)
        for traversal in ("auto", "dfs", "bfs"):
            method = "iid" if traversal == "auto" else "tree"
            s = AutoregressiveSampler(
                h.space, method=method, traversal=traversal, cache=mode, chunk_size=7, validate=True
            )
            g = torch.Generator(device=device).manual_seed(95)
            batch, _ = s.sample(model, n_samples=53, generator=g)
            torch.testing.assert_close(batch.log_psi, model(batch.configurations))
    assert measured["shared_prefix"] < measured["contiguous"]
    state = MCState(
        model, AutoregressiveSampler(h.space, method="tree"), n_samples=23, chunk_size=16
    )
    sample = SampleBatch(rows, weights=(2 * direct.real.detach()).exp())
    est = state.estimate(h, samples=sample)
    energy, gradient = state.expectation_gradient(est)
    reference = FullSumState(h.space, model, execution="torch").expect_and_grad(h)
    torch.testing.assert_close((energy, gradient), reference, atol=1e-10, rtol=1e-9)
    directions = []
    for solver in (SR(0.4), MinSR(0.4), MatrixFreeSR(0.4, tolerance=1e-11)):
        result = solver.direction(model, est, gradient, chunk_size=16, parallel=state.parallel)
        directions.append(result.direction)
    for value in directions[1:]:
        torch.testing.assert_close(value, directions[0], atol=2e-8, rtol=1e-7)
    step = VMC(h, state=state, optimizer=torch.optim.Adam(model.parameters())).step()
    assert step.statistics is not None
    assert step.statistics.effective_samples == pytest.approx(23) and step.acceptance_rate is None


def test_transformer_decode_branches_and_differentiable_full_sequence():
    transformer_oracle("cpu")
    from nqs_torch.estimator import LocalEnergyEstimator
    from nqs_torch.memory import MemoryPolicy
    from nqs_torch.models import Transformer
    from nqs_torch.vqs import MCState

    h = transverse_field(6)
    model = Transformer(h.space, d_model=8, n_heads=2, n_layers=1, dim_feedforward=16)
    state = MCState(
        model,
        AutoregressiveSampler(h.space, method="tree"),
        n_samples=32,
        memory=MemoryPolicy(64 << 20),
    )
    estimator = LocalEnergyEstimator()
    estimate = state.estimate(h, estimator=estimator, samples=state._sample_for_estimate(estimator))
    rows = estimate.samples.configurations
    assert estimate._center_index is not None
    assert len(rows) > 1 and estimate._center_index[1:] == (rows._version, None, None)
    rows[1].copy_(rows[0])
    assert len(estimate.for_derivatives.samples.configurations) == len(rows) - 1


@pytest.mark.gpu
def test_transformer_fp64_on_accelerator(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    transformer_oracle(device)
    groups = ("U1", "Z3", "AbelianPG")
    q = [Q(*v, groups=groups) for v in ((0, 0, 0), (-2, 2, 1), (1, 1, 4))]
    space = Space([q, q[:2], q, q, q[:2], q, q, q], sector={0: 0, 2: 0})
    x = space.random_states(35, generator=torch.Generator(device=device).manual_seed(315))
    ar = Autoregressive(space, Table(3)).to(device)
    for last, y in [(False, x), (False, x[::2]), (True, x[:, :4]), (True, x[:, :-1])]:
        ar.execution = "torch"
        expected = ar._masks(y, last=last)
        ar.execution = "auto"
        torch.testing.assert_close(ar._masks(y, last=last), expected)
    _check_reference_transformer_norm(device, monkeypatch)
    _check_mixed_transformer(device, monkeypatch)


def _check_reference_transformer_norm(device, monkeypatch):
    from nqs_torch._dispatch import use_triton_transformer_norm
    from nqs_torch.models import Transformer
    from nqs_torch.precision import evaluate

    if not use_triton_transformer_norm(device, "auto", reference=True):
        return
    from nqs_torch._kernels.triton.models import normalization

    space = spin_space(8)
    model = Transformer(space, d_model=48, n_heads=4, n_layers=1, dim_feedforward=96, device=device)
    rows = space.index.unrank(torch.arange(256, device=device))
    reference_rows = rows.repeat((8, 1))
    norm = normalization.normalize
    writes = set()

    def record(x, weight, bias, eps, dtype):
        assert x.dtype == weight.dtype == bias.dtype == torch.float64
        writes.add(dtype)
        return norm(x, weight, bias, eps, dtype)

    with monkeypatch.context() as patch:
        patch.setattr(normalization, "normalize", record)
        patch.setattr(model, "execution", "torch")
        reference = evaluate(model, reference_rows, precision="reference")
        patch.setattr(model, "execution", "auto")
        evaluate(model, rows, precision="reference")
        assert not writes
        fused = evaluate(model, reference_rows, precision="reference")
        assert writes == {torch.float64}
        torch.testing.assert_close(fused, reference, atol=1e-12, rtol=1e-12)
        writes.clear()
        calls = []
        with model.amplitude_model.head[0].register_forward_hook(lambda *_: calls.append(True)):
            hooked = evaluate(model, reference_rows, precision="reference")
        assert calls == [True] and not writes
        torch.testing.assert_close(hooked, reference, atol=0, rtol=0)


def _check_mixed_transformer(device, monkeypatch):
    from nqs_torch._backend import is_volta
    from nqs_torch._dispatch import use_nvidia_triton, use_wavefunction_compute
    from nqs_torch._precision.failure import NumericalValueError
    from nqs_torch._wavefunction import wavefunction_values
    from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
    from nqs_torch.models import Transformer
    from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

    if not use_wavefunction_compute(device, torch.float32):
        return
    torch.manual_seed(81)
    space = spin_space(8)
    model = Transformer(space, d_model=48, n_heads=4, n_layers=1, dim_feedforward=96, device=device)
    policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, on_unsupported="error")
    if is_volta(device) and use_nvidia_triton(device):
        from nqs_torch._kernels.triton.models import normalization

        normalize = normalization.normalize
        writes = set()

        def record(x, weight, bias, eps, dtype):
            assert x.dtype == weight.dtype == bias.dtype == torch.float64
            writes.add(dtype)
            return normalize(x, weight, bias, eps, dtype)

        rows = space.index.unrank(torch.arange(256, device=device))
        with monkeypatch.context() as patch:
            patch.setattr(normalization, "normalize", record)
            found = evaluate(model, rows, precision=policy)
            assert writes == {torch.float32, torch.float64}
            writes.clear()
            patch.setattr(model, "execution", "torch")
            reference = evaluate(model, rows, precision=policy)
            assert not writes
        torch.testing.assert_close(found, reference, atol=2e-7, rtol=2e-7)
        torch.testing.assert_close((2 * found.real).exp().sum(), found.real.new_tensor(1.0))
        assert torch.equal(found.imag, reference.imag)

        prefix = torch.empty((193, 0), dtype=torch.int64, device=device)
        with torch.no_grad(), precision_scope(model, policy):
            session = model.prepare_autoregressive(
                space=space, device=device, cache="auto", memory_budget_bytes=64 << 20
            )
            assert session is not None
            try:
                assert session.project_rows >= len(prefix)
                incremental, _ = session.step(prefix, site=0, cache=session.initial(len(prefix)))
                expected = model.conditional_log_probs(prefix, site=0)
                torch.testing.assert_close(incremental, expected, atol=2e-6, rtol=2e-6)
            finally:
                session.close()

        with monkeypatch.context() as patch, precision_scope(model, policy):
            patch.setattr(
                model,
                "finalize_autoregressive",
                lambda x, *, log_probability: torch.full_like(log_probability, torch.nan),
            )
            sampler = AutoregressiveSampler(space, method="iid", chunk_size=16)
            generator = torch.Generator(device=device).manual_seed(34)
            with pytest.raises(NumericalValueError, match="invalid log amplitudes"):
                sampler.sample(model, n_samples=33, generator=generator)

    states = torch.randint(2, (257, 8), device=device)
    cotangent = torch.randn(len(states), dtype=torch.complex128, device=device)
    parameters = tuple(model.parameters())

    def adjoint():
        logs = wavefunction_values(model, states)
        return flatten(torch.autograd.grad(logs, parameters, cotangent))

    with precision_scope(model, policy, role="derivative"):
        expected = adjoint()
        torch.testing.assert_close(adjoint(), expected, atol=0, rtol=0)
        direction = torch.randn_like(expected)
        replay = LogDerivatives(model, states, chunk_size=len(states)).jvp(direction)
        torch.testing.assert_close(
            cotangent.vdot(replay).real, expected.dot(direction), atol=2e-5, rtol=2e-6
        )


def test_prefix_neighbors_packed_cache_and_stale_sample_logs():
    from nqs_torch import local_energy
    from nqs_torch.estimator import LocalEnergyEstimator
    from nqs_torch.local_energy._amplitudes import AmplitudeCache
    from nqs_torch.models import Transformer
    from nqs_torch.vqs import MCState

    torch.manual_seed(731)
    h = transverse_field(6)
    m = Transformer(
        h.space, d_model=8, n_heads=2, n_layers=1, dim_feedforward=12, neighbor_cache_bytes=2**23
    )
    x = h.index.unrank(torch.tensor([0, 51, 23]))
    with torch.no_grad():
        prepared = m.prepare_neighbors(x, n_neighbors=13)
        parent = torch.tensor([2, 1, 1, 0, 0, 0])
        y = x[parent].clone()
        for j in range(1, 6):
            y[j, 6 - j] ^= 1
        assert prepared is not None
        torch.testing.assert_close(prepared.evaluate(parent, y), m(y), atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(local_energy(h, m, x), local_energy(h, m, x, execution="torch"))
    m.neighbor_cache_bytes = 0
    centers = x.repeat(4, 1)
    for method, threshold in [("exact", 0.0), ("semistochastic", 2.0), ("direct", 2.0)]:
        g = torch.Generator().manual_seed(738)
        evaluate = partial(
            local_energy,
            h,
            m,
            centers,
            method=method,
            threshold=threshold,
            n_draws=17,
            generator=g,
            chunk_size=2,
        )
        ref = evaluate()
        end = g.get_state()
        g.manual_seed(738)
        info = {}
        got = evaluate(amplitude_cache_bytes=2**15, cache_info=info)
        torch.testing.assert_close(ref, got)
        assert torch.equal(end, g.get_state()) and info["hits"] > 0
        assert info["cache_bytes"] <= 2**15
    st = MCState(m, AutoregressiveSampler(h.space, method="tree"), n_samples=25)

    class Inspect(LocalEnergyEstimator):
        def estimate_batch(self, H, model, samples, *, known_logs=None, **kw):
            seen.append(known_logs is not None)
            return super().estimate_batch(H, model, samples, known_logs=known_logs, **kw)

    est = Inspect()
    seen = []
    st.estimate(h, estimator=est)
    samples = st._sample_for_estimate(est)
    with torch.no_grad():
        logits = m.amplitude_model.head[-1]
        assert isinstance(logits, nn.Linear) and logits.bias is not None
        logits.bias[0] += 0.6
    stale = st.estimate(h, estimator=est, samples=samples)
    torch.testing.assert_close(
        stale.values, local_energy(h, m, samples.configurations).to(torch.complex128)
    )
    st.estimate(h, estimator=est, samples=st.sample())
    assert seen == [True, False, False]

    samples = st._sample_for_estimate(est)
    samples.configurations[:, 0].bitwise_xor_(1)
    changed_rows = st.estimate(h, estimator=est, samples=samples)
    assert not seen[-1]
    torch.testing.assert_close(changed_rows.values, local_energy(h, m, samples.configurations))

    samples = st._sample_for_estimate(est)
    assert samples.log_psi is not None
    samples.log_psi.add_(0.7j)
    changed_logs = st.estimate(h, estimator=est, samples=samples)
    assert not seen[-1]
    torch.testing.assert_close(changed_logs.values, local_energy(h, m, samples.configurations))

    cache = AmplitudeCache(spin_space(195), 128)
    ids = torch.zeros((4, 195), dtype=torch.long)
    ids[1, 63] = 1
    ids[2, 128] = 1
    ids[3, 194] = 1
    keys = cache.encode(ids)

    def fn(a):
        return (a * torch.arange(195)).sum(1).double()

    torch.testing.assert_close(cache.evaluate(keys, ids, fn), fn(ids))
    torch.testing.assert_close(
        cache.evaluate(keys.flip((0,)), ids.flip((0,)), fn), fn(ids).flip((0,))
    )
    assert cache.hits > 0 and cache.evicted > 0


@pytest.mark.gpu
def test_shared_kv_branches_and_singleton_suffix_on_a_cuda_stream():
    from nqs_torch.models import Transformer
    from nqs_torch.sampler._autoregressive import _multinomial_counts

    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(7193)
    space = Space([(Q(), Q(), Q())] * 17)
    model = Transformer(space, d_model=24, n_heads=2, n_layers=2, dim_feedforward=47, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream), torch.no_grad():
        sampler = AutoregressiveSampler(space, method="tree", chunk_size=73)
        candidate, _ = sampler.sample(model, n_samples=145, generator=generator)
        end = generator.get_state()
        generator.manual_seed(7193)
        model.execution = "torch"
        reference, _ = AutoregressiveSampler(
            space, method="tree", chunk_size=73, execution="torch"
        ).sample(model, n_samples=145, generator=generator)
        assert torch.equal(candidate.configurations, reference.configurations)
        assert candidate.counts is not None and reference.counts is not None
        assert torch.equal(candidate.counts, reference.counts) and torch.equal(
            end, generator.get_state()
        )
        torch.testing.assert_close(
            candidate.log_psi, model(candidate.configurations), atol=1e-11, rtol=1e-10
        )
        if torch.cuda.get_device_capability(device) == (7, 0):
            from nqs_torch._kernels.triton.sampler.tree import multinomial_counts

            # Flipping a nearly certain category still resolves the tiny probability at 2**53.
            logs = torch.tensor(
                [[0.0, -40.0, -torch.inf]], device=device, dtype=torch.float64
            ).expand(129, -1)
            trials = torch.full((129,), 2**53, device=device)
            generator.manual_seed(290)
            actual = multinomial_counts(logs, trials, generator)
            generator.manual_seed(290)
            assert torch.equal(actual, _multinomial_counts(logs, trials, generator))
            assert actual[:, 1].sum() > 0 and not actual[:, 2].any()
            model.execution = "auto"
            first, second = [
                model.prepare_autoregressive(
                    space=space, device=device, cache="shared_prefix", memory_budget_bytes=2**22
                )
                for _ in range(2)
            ]
            assert first is not None and second is not None
            prefix = trials.new_empty((1, 0))
            with pytest.raises(ValueError, match="same decode session"):
                second.step(prefix, site=0, cache=first.initial(1))
            # A hook that changes the MLP must affect both full and incremental forward.
            mlp = model.amplitude_model.blocks[0].mlp
            assert isinstance(mlp, nn.Sequential)
            hook = mlp[2].register_forward_hook(
                lambda _, args, value: value + 0.5  # pyright: ignore[reportOperatorIssue]
            )
            try:
                sample, _ = sampler.sample(model, n_samples=31, generator=generator)
                torch.testing.assert_close(
                    sample.log_psi, model(sample.configurations), atol=1e-11, rtol=1e-10
                )
            finally:
                hook.remove()
            assert first is not None
            first.close()
            assert second is not None
            second.close()
    torch.cuda.current_stream(device).wait_stream(stream)


@pytest.mark.distributed
def test_mixture_normalization_and_conditionals(distributed_device):
    from nqs_torch.models import AutoregressiveMixture

    device = distributed_device
    space = Space([(Q(), Q(1, 0, 0))] * 4, sector={0: 2})
    x = space.index.unrank(torch.arange(6, device=device))
    experts = [Autoregressive(space, Table(2)).to(device) for _ in range(2)]
    with torch.no_grad():
        experts[1].amplitude_model.logits.mul_(-1.8)
    model = AutoregressiveMixture(space, experts, weights=(3, 1))
    ref = 0.75 * (2 * experts[0](x)).exp() + 0.25 * (2 * experts[1](x)).exp()
    assert ref.sum().item() == pytest.approx(1.0)
    got = (2 * model(x)).exp()
    torch.testing.assert_close(got, ref, rtol=1e-13, atol=1e-14)
    loss = got @ x[:, 0].double()
    g = torch.autograd.grad(loss, tuple(model.parameters()))
    want = torch.autograd.grad(ref @ x[:, 0].double(), tuple(model.parameters()))
    torch.testing.assert_close(g, want, rtol=1e-10, atol=1e-12)
    joint = sum(
        model.conditional_log_probs(x[:, :i], site=i).gather(1, x[:, i : i + 1])[:, 0]
        for i in range(4)
    )
    assert isinstance(joint, torch.Tensor)
    torch.testing.assert_close(joint.exp(), ref, rtol=1e-12, atol=1e-14)
    sampler = AutoregressiveSampler(space, method="tree", validate=True)
    batch, _ = sampler.sample(
        model, n_samples=40000, generator=torch.Generator(device=device).manual_seed(345)
    )
    assert batch.counts is not None
    freq = ref.new_zeros(len(x)).index_add_(
        0, space.index.rank(batch.configurations), batch.counts.double() / 40000
    )
    torch.testing.assert_close(freq, ref, atol=0.012, rtol=0)
    with pytest.raises(ValueError, match="weight"):
        AutoregressiveMixture(space, experts, weights=[1, -1])
