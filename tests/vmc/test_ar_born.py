"""Exact physical and tuple laws for independent normalized columns."""

import math

import numpy as np
import pytest
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import SpinAdaptedTransformer, StateCollection
from nqs_torch.objective import NES, DirectAR
from nqs_torch.optimizer import MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import AutoregressiveBorn, ExactSum, GuidedMixture, MeasureBatch, TupleBatch
from nqs_torch.vqs import MultiState


def system(device="cpu"):
    torch.manual_seed(7)
    d = HamiltonianDriver()
    d.set_symmetry_groups("U1Fermi", "U1")
    d.initialize_system(3, target=d.Q(2, 0))
    h = np.diag(np.ones(2), 1)
    g = np.zeros((3,) * 4)
    i = np.arange(3)
    g[i, i, i, i] = 2.0
    H = d.get_qc_hamiltonian(h1e=h + h.T, g2e=g, ecore=0.25)
    family = StateCollection(
        [
            SpinAdaptedTransformer(H.space, two_s=0, d_model=4, n_layers=1, tail_hidden=4)
            for _ in range(2)
        ]
    ).to(device)
    x = H.space.index.unrank(torch.arange(9, device=device))
    return H, family, x


def direct():
    return GuidedMixture(mode="ar_mixture", guide_strength=0.0)


@pytest.mark.distributed
@torch.no_grad()
def test_grouped_ar_draws_preserve_label_order_and_stream(distributed_device):
    from nqs_torch.sampler import AutoregressiveSampler

    H, family, _ = system(distributed_device)
    guide = H.space.constrained_proposal
    sampler = AutoregressiveSampler(H.space, method="iid", chunk_size=64)
    for eps in (0.0, 0.5):
        seed = 4242 + dist.get_rank()
        rng = torch.Generator(device=distributed_device).manual_seed(seed)
        reference = torch.Generator(device=distributed_device).manual_seed(seed)
        mixture = GuidedMixture(mode="ar_mixture", guide_strength=eps)
        batch, _ = mixture.sample_measure(
            H.space, family, n_samples=57, generator=rng, chunk_size=64
        )
        weights = torch.tensor([1.0, 1.0, eps], device=distributed_device, dtype=torch.float64)
        labels = torch.multinomial(
            weights / weights.sum(), 57, replacement=True, generator=reference
        )
        rows = torch.empty_like(batch.configurations)
        for i, model in enumerate(family.states):
            size = int((labels == i).sum())
            part, _ = sampler.sample(model, n_samples=size, generator=reference)
            rows[labels == i] = part.configurations
        if eps:
            rows[labels == 2], _ = guide.sample(int((labels == 2).sum()), generator=reference)
        assert torch.equal(rng.get_state(), reference.get_state())
        assert torch.equal(rows, batch.configurations)
        density = family.amplitude(rows).abs().square().sum(1)
        expected = (density + eps * guide.log_probability(rows).exp()) / (2.0 + eps)
        torch.testing.assert_close(batch.log_measure.exp(), expected, rtol=2e-12, atol=2e-14)


@torch.no_grad()
def test_born_joint_law_and_persistent_refresh():
    H, f, x = system()
    rng = torch.Generator().manual_seed(118)
    for sampler, margin in (
        (AutoregressiveBorn(row_updates=3), 0.0),
        (AutoregressiveBorn(row_updates=3, proposal_margin=3.0), 3.0),
        (AutoregressiveBorn(row_updates=3, draw_method="tree"), 0.0),
        (AutoregressiveBorn(row_updates=3, method="metropolis", draw_method="tree"), 0.0),
    ):
        batch, chain = sampler.sample_tuples(H.space, f, n_tuples=4096, generator=rng)
        assert int(sampler.diagnostics["proposal_rounds"]) >= 1
        assert sampler.checkpoint_config().get("proposal_margin", 0.0) == margin
        a = f.amplitude(x)
        det2 = (
            torch.linalg.det(a[torch.cartesian_prod(torch.arange(9), torch.arange(9))])
            .abs()
            .square()
            .view(9, 9)
        )
        p = det2 / det2.sum()
        ideal = math.factorial(2) * torch.linalg.det(a.mH @ a).real / 4
        stats = sampler.diagnostics
        rate = int(stats["passed"]) / int(stats["proposed"])
        assert abs(rate - ideal) < 6 * (ideal * (1 - ideal) / int(stats["proposed"])).sqrt()
        picked = batch.configurations
        index = (picked[:, :, None] == x).all(-1).long().argmax(2)
        freq = torch.bincount(index[:, 0] * 9 + index[:, 1], minlength=81).view(
            9, 9
        ).double() / len(picked)
        assert ((freq - p).abs() < 6 * (p * (1 - p) / len(picked)).sqrt() + 2 / len(picked)).all()
        torch.testing.assert_close(
            freq.sum(0) + freq.sum(1),
            (a @ torch.linalg.inv(a.mH @ a) @ a.mH).diagonal().real,
            rtol=0,
            atol=0.04,
        )
        torch.testing.assert_close(
            batch.log_measure, det2[index[:, 0], index[:, 1]].log(), rtol=1e-10, atol=1e-11
        )
        if chain is not None:
            next(f.parameters()).add_(0.15)
            batch, new = sampler.sample_tuples(
                H.space, f, n_tuples=len(picked), generator=rng, state=chain
            )
            assert new is not None and new.attempts == 2 * 3 * len(picked)
            torch.testing.assert_close(chain.configurations, picked)
            truth = torch.linalg.slogdet(
                f.amplitude(batch.configurations.flatten(0, 1)).reshape(-1, 2, 2)
            ).logabsdet
            torch.testing.assert_close(batch.log_measure, 2 * truth, atol=1e-11, rtol=1e-11)
    with pytest.raises(NumericalValueError, match="exhausted"):
        AutoregressiveBorn(max_proposals=1, proposal_margin=1e308).sample_tuples(
            H.space, f, n_tuples=2, generator=rng
        )
    for bad in (-1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="proposal_margin"):
            AutoregressiveBorn(proposal_margin=bad)


def test_exact_measures_force_and_metric():
    H, f, x = system()
    a = f.amplitude(x).detach()
    q = a.abs().square().mean(1)
    counts = torch.arange(1, len(x) + 1)
    physical = MultiState(H.space, model=f, sampling=direct())
    physical.set_fixed_batch(MeasureBatch(x, q.log(), counts=counts, weights=q / counts))
    plain = MultiState(H.space, model=f, sampling=ExactSum())
    ref = NES().evaluate(H, plain, need_tangent=True)
    rows = torch.combinations(torch.arange(len(x)), r=2)
    w = torch.linalg.det(a[rows]).abs().square()
    active = w > 1e-24
    born = MultiState(H.space, model=f, sampling=AutoregressiveBorn())
    born.set_fixed_batch(TupleBatch(x[rows[active]], w[active].log(), weights=w[active]))
    vector = torch.randn_like(ref.force)
    assert ref.tangent is not None
    for obj, state in [(NES(born_estimator="marginal"), born), (DirectAR(), physical)]:
        ev = obj.evaluate(H, state, need_tangent=True)
        assert ev.tangent is not None and ev.target is not None
        torch.testing.assert_close(ev.force, ref.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(ev.loss, ref.loss, atol=1e-10, rtol=0)
        design = ev.tangent.design_matrix()
        torch.testing.assert_close(design.T @ ev.target, ref.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(
            design.T @ (design @ vector), ref.tangent.matvec(vector), atol=1e-8, rtol=1e-9
        )
        build_gram = ev.tangent.replicated_gram_fn
        assert build_gram is not None
        counts = (len(design),)
        assert build_gram(counts, 1) is None
        gram = build_gram(counts, 64 << 20)
        assert gram is not None
        torch.testing.assert_close(gram, design @ design.T, atol=1e-9, rtol=1e-9)
        shift = 0.2
        result = solve_natural_gradient(
            MatrixFreeSR(diag_shift=shift, tolerance=1e-10, max_steps=80),
            force=ev.force,
            tangent=ev.tangent,
            target=ev.target,
        )
        normal = design.T @ design
        normal.diagonal().add_(shift)
        torch.testing.assert_close(
            result.direction, torch.linalg.solve(normal, ref.force), atol=1e-8, rtol=1e-8
        )
        assert result.residual < 1e-7
        dual = solve_natural_gradient(
            MinSR(diag_shift=shift, verify_blocked_residual=True),
            force=ev.force,
            tangent=ev.tangent,
            target=ev.target,
        )
        torch.testing.assert_close(dual.direction, result.direction, atol=1e-8, rtol=1e-8)
    with pytest.raises(ValueError, match="ar_mixture"):
        DirectAR().evaluate(H, plain)


def test_equal_weight_restart(tmp_path):
    H, f, _ = system()

    def loop(H, model):
        state = MultiState(
            H.space,
            model=model,
            sampling=AutoregressiveBorn(method="metropolis", row_updates=3, draw_method="tree"),
            seed=829,
            n_samples=96,
            action_method="systematic",
            action_threshold=1.5,
            action_draws=8,
        )
        return ExcitedVMC(
            H,
            state=state,
            objective=NES(born_estimator="marginal"),
            optimizer=torch.optim.AdamW(model.parameters(), lr=0.0007),
        )

    original = loop(H, f)
    original.step()
    file = tmp_path / "restart.h5"
    save_checkpoint(original, file, fingerprint="ar-test")
    expected = original.step()
    new_h, fresh, _ = system()
    restored = loop(new_h, fresh)
    load_checkpoint(restored, file, fingerprint="ar-test")
    actual = restored.step()
    assert actual.iteration == expected.iteration == 2
    assert actual.loss == expected.loss
    for ref, p in zip(f.parameters(), fresh.parameters(), strict=True):
        torch.testing.assert_close(ref, p, rtol=0, atol=0)
    torch.testing.assert_close(
        original.state.sampler_rng.get_state(), restored.state.sampler_rng.get_state()
    )
    torch.testing.assert_close(
        original.state.estimator_rng.get_state(), restored.state.estimator_rng.get_state()
    )


@pytest.mark.distributed
def test_empty_rank_ar_born_and_direct(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    H, f, _ = system(distributed_device)
    sampler = AutoregressiveBorn()
    _, n = parallel.partition(1)
    sample, _ = sampler.sample_tuples(
        H.space,
        f,
        n_tuples=n,
        generator=torch.Generator(device=distributed_device).manual_seed(129 + parallel.rank),
        parallel=parallel,
    )
    assert sample.n_tuples == n
    for sampling, obj, n in [
        (sampler, NES(born_estimator="marginal"), 128),
        (direct(), DirectAR(), 256),
    ]:
        state = MultiState(
            H.space, model=f, sampling=sampling, n_samples=n, seed=1864, parallel=parallel
        )
        driver = ExcitedVMC(
            H,
            state=state,
            objective=obj,
            optimizer=torch.optim.AdamW(f.parameters(), lr=1e-4),
            preconditioner=MinSR(diag_shift=0.1, verify_blocked_residual=True),
        )
        assert driver.step().iteration == 1
        for p in f.parameters():
            avg = parallel.sum_(p.detach().clone()) / parallel.size
            torch.testing.assert_close(p, avg, atol=1e-12, rtol=0)


def test_compressed_derivatives_preserve_weak_draws():
    H, f, _ = system()
    for sampler, full, small in (
        (
            AutoregressiveBorn(),
            NES(born_estimator="marginal"),
            NES(born_estimator="marginal", coalesce_rows=True),
        ),
        (direct(), DirectAR(), DirectAR(coalesce_rows=True)),
    ):
        state = MultiState(
            H.space,
            model=f,
            sampling=sampler,
            n_samples=128,
            seed=774,
            action_method="systematic",
            action_threshold=3.0,
            action_draws=1,
        )
        batch = (
            state.draw_tuple_batch()
            if isinstance(sampler, AutoregressiveBorn)
            else state.draw_physical_batch(f)[0]
        )
        state.set_fixed_batch(batch)
        rng = state.estimator_rng.get_state()
        ref = full.evaluate(H, state, need_tangent=True)
        end = state.estimator_rng.get_state()
        state.estimator_rng.set_state(rng)
        compressed = small.evaluate(H, state, need_tangent=True)
        assert torch.equal(state.estimator_rng.get_state(), end)
        assert not torch.equal(rng, end)
        assert compressed.diagnostics["n_derivative_rows_local"] <= 6
        assert compressed.tangent is not None and ref.tangent is not None
        assert compressed.target is not None and ref.target is not None
        assert compressed.target.numel() < ref.target.numel()
        torch.testing.assert_close(compressed.loss, ref.loss, atol=1e-11, rtol=0)
        torch.testing.assert_close(compressed.force, ref.force, atol=1e-9, rtol=1e-10)
        v = torch.randn_like(ref.force)
        torch.testing.assert_close(
            compressed.tangent.matvec(v), ref.tangent.matvec(v), atol=1e-9, rtol=1e-9
        )
        design = compressed.tangent.design_matrix()
        torch.testing.assert_close(design.T @ compressed.target, ref.force, atol=1e-9, rtol=1e-10)
        method = MinSR(diag_shift=0.15, damping_mode="relative")
        directions = [
            solve_natural_gradient(
                method, force=value.force, tangent=value.tangent, target=value.target
            ).direction
            for value in (ref, compressed)
        ]
        torch.testing.assert_close(*directions, atol=2e-9, rtol=2e-9)


def test_spare_column_partitions_cover_each_parameter_once():
    from nqs_torch.gradient._amplitude import RealParameterLayout
    from nqs_torch.objective._column_gram import _balanced_columns

    heads = [torch.nn.Sequential(*(torch.nn.Linear(8, 8) for _ in range(6))) for _ in range(3)]
    columns = [(i, head, RealParameterLayout(head)) for i, head in enumerate(heads)]
    for size in (1, 2, 3):
        parts = list(_balanced_columns(columns, size))
        assert [id(p) for _, _, part in parts for p in part.parameters] == [
            id(p) for head in heads for p in head.parameters()
        ]
        if size == 2:
            assert [part.n_parameters for _, _, part in parts] == [432, 432, 216, 216]
        else:
            assert parts == columns


@pytest.mark.distributed
def test_independent_complex_panels_match_global_design(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    H, _, x = system(distributed_device)
    f = StateCollection(
        [
            SpinAdaptedTransformer(
                H.space, two_s=0, d_model=12, n_heads=4, n_layers=1, tail_hidden=8
            )
            for _ in range(3)
        ]
    ).to(distributed_device)
    q = f.amplitude(x).detach().abs().square().mean(1)
    multiplicity = torch.arange(1, 10, device=x.device)
    obj = DirectAR()

    def evaluate(p, rows):
        state = MultiState(H.space, model=f, sampling=direct(), parallel=p)
        state.set_fixed_batch(MeasureBatch(x[rows], q[rows].log(), counts=multiplicity[rows]))
        return obj.evaluate(H, state, need_tangent=True)

    full = evaluate(SampleParallel(), slice(None))
    assert full.tangent is not None and full.target is not None
    matrix = full.tangent.design_matrix()
    shift = 0.2
    gram = matrix @ matrix.T
    gram.diagonal().add_(shift)
    expected = matrix.T @ torch.linalg.solve(gram, full.target)
    shards = torch.tensor_split(torch.arange(len(x), device=x.device), parallel.size)
    local = evaluate(parallel, shards[parallel.rank])
    torch.testing.assert_close(local.force, full.force, atol=1e-9, rtol=1e-9)
    assert local.tangent is not None and local.target is not None
    build = local.tangent.replicated_gram_fn
    assert build is not None
    # Each rank owns both real and imaginary rows of its shard in the dual system.
    order = torch.arange(len(matrix), device=x.device).reshape(2, len(x), 3)
    chunks = [order[:, shard].flatten() for shard in shards]
    budget = 640 << 10
    actual = build(tuple(map(len, chunks)), budget)
    assert actual is not None
    permuted = matrix[torch.cat(chunks)]
    torch.testing.assert_close(actual, permuted @ permuted.T, atol=1e-8, rtol=1e-9)
    solution = solve_natural_gradient(
        MinSR(diag_shift=shift, verify_blocked_residual=True),
        force=local.force,
        tangent=local.tangent,
        target=local.target,
        parallel=parallel,
    )
    torch.testing.assert_close(solution.direction, expected, atol=2e-8, rtol=2e-8)
    assert solution.residual < 1e-8

    # A repeated support exercises the coefficient basis with uneven rank-local row counts.
    expanded = evaluate(parallel, shards[parallel.rank].repeat(32))
    assert expanded.tangent is not None and expanded.tangent.replicated_gram_fn is not None
    repeated = [order[:, shard.repeat(32)].flatten() for shard in shards]
    actual = expanded.tangent.replicated_gram_fn(tuple(map(len, repeated)), 128 << 20)
    assert actual is not None
    indices = torch.cat(repeated)
    expected_gram = (matrix @ matrix.T)[indices][:, indices] / 32
    torch.testing.assert_close(actual, expected_gram, atol=1e-9, rtol=1e-9)

    # Repeat each physical row on every rank, including nonuniform multiplicities.
    obj.coalesce_rows = True
    pooled = evaluate(parallel, slice(None))
    assert pooled.tangent is not None
    # Three doubles and three pairs of spin-reversed singles.
    assert pooled.diagnostics["n_derivative_rows_local"] == parallel.partition(6)[1]
    torch.testing.assert_close(pooled.force, full.force, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(
        pooled.tangent.matvec(expected), matrix.T @ (matrix @ expected), atol=1e-9, rtol=1e-8
    )
