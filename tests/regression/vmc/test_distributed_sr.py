"""Distributed SR on heterogeneous shards and under restricted workspace."""

import numpy as np
import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import energy_gradient
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF
from nqs_torch.optimizer import QGT, MinSR, _factor_gram, _ntk
from nqs_torch.sampler import MetropolisSampler, SampleBatch
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate
from tests._fixtures import required
from tests._fixtures.dense import TinyModel

pytestmark = pytest.mark.distributed


def test_nonuniform_weights_global_gradient_and_minsr(distributed_device, monkeypatch):
    from nqs_torch.optimizer import _gram
    from nqs_torch.optimizer._gram import GramLayout

    parallel, device = SampleParallel(dist.group.WORLD), distributed_device
    if parallel.size not in (2, 3, 4):
        pytest.skip("run with two, three or four Slurm workers")
    for rows, supported in ((2047, False), (2048, True), (4095, True), (4096, False)):
        gram = torch.empty((rows, 0), dtype=torch.float64, device=device)
        expected_root = supported and device.type == "cuda" and torch.version.hip is None
        assert _ntk.use_root_gram(gram, parallel.group) is expected_root
    counts = {2: (0, 9), 3: (0, 4, 5), 4: (0, 2, 4, 3)}[parallel.size]
    off = sum(counts[: parallel.rank])
    end = off + counts[parallel.rank]
    rng = np.random.default_rng(496)
    derivatives = rng.normal(size=(sum(counts), 5)) + 1j * rng.normal(size=(sum(counts), 5))
    raw = torch.arange(1, 10, device=device, dtype=torch.float64)
    x = torch.arange(9, device=device).remainder(3)[:, None]
    values = raw.sin() + 1j * raw.cos()
    sample = SampleBatch(x[off:end], weights=raw[off:end])
    weights = sample.normalized_weights(parallel)
    expected_weights = raw / raw.sum()
    torch.testing.assert_close(weights, expected_weights[off:end])
    mean = parallel.sum_((weights * values[off:end]).sum())
    exact_mean = (expected_weights * values).sum()
    torch.testing.assert_close(mean, exact_mean)

    # Keep original sample and realified component order after column exchange.
    activation = raw[off:end, None]
    row = torch.arange(2 * off, 2 * end, device=device, dtype=torch.float64)
    delta = row[:, None] + torch.arange(parallel.size, device=device)
    data, ((across, column),) = _factor_gram._packed_factor_views(
        ((activation, delta, 0),), weights[:, None], counts, tuple(2 * n for n in counts), parallel
    )
    torch.testing.assert_close(data[:, 0], expected_weights)
    torch.testing.assert_close(across[:, 0], raw)
    expected_column = torch.arange(2 * len(x), device=device, dtype=torch.float64) + parallel.rank
    torch.testing.assert_close(column[:, 0], expected_column)

    model = TinyModel(device, True)
    state = MCState(model, sampler=None, parallel=parallel)
    estimate = state.estimate(
        None, samples=sample, estimator=lambda *_args, **_kwargs: values[off:end]
    )
    torch.testing.assert_close(estimate.mean, exact_mean)
    torch.testing.assert_close(estimate.centered_values, values[off:end] - exact_mean)
    _, centered_gradient = state.expectation_gradient(estimate)
    grad = energy_gradient(
        model, sample.configurations, weights, values[off:end] - mean, parallel=parallel
    )
    reference = energy_gradient(model, x, expected_weights, values - exact_mean)
    torch.testing.assert_close(centered_gradient, reference)
    torch.testing.assert_close(grad, reference)
    direct = LogDerivatives(model, x, chunk_size=2).jacobian()
    expected_dense = MinSR(0.1).solve(QGT(direct, expected_weights), values - exact_mean)
    fused_dense_result = MinSR(0.1)._direction_with_force(
        model, estimate.for_derivatives, chunk_size=2, parallel=parallel
    )
    assert fused_dense_result is not None
    fused_dense, fused_force = fused_dense_result
    torch.testing.assert_close(fused_force, flatten(reference), atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(
        fused_dense.direction, expected_dense.direction, atol=1e-12, rtol=1e-11
    )
    sampler = MetropolisSampler(
        Space([[Q(), Q(), Q()]]),
        rule=LocalRule(),
        n_chains=2,
        n_discard=0,
        sampling_power=1.0,
        parallel=parallel,
    )
    sampled, _ = sampler.sample(
        model, n_samples=counts[parallel.rank], generator=torch.Generator(device=device)
    )
    logs = model(sampled.configurations).real.detach()
    peak = parallel.max_(logs.max() if len(logs) else logs.new_full((), -torch.inf))
    torch.testing.assert_close(sampled.weights, (logs - peak).exp())
    tensor = torch.as_tensor(derivatives, device=device)
    qgt = QGT(tensor[off:end], weights, parallel=parallel)
    serial = QGT(tensor, expected_weights)
    torch.testing.assert_close(qgt.dense(), serial.dense())
    target = values - exact_mean
    expected = MinSR(0.1).solve(serial, target)
    result = MinSR(0.1).solve(qgt, target[off:end])
    torch.testing.assert_close(result.direction, expected.direction, atol=1e-12, rtol=1e-11)
    sharded = MinSR(0.1, gram_storage="sharded", solver="cg", tolerance=1e-12)
    checked_grams = []
    solve = GramLayout.solve

    def verify_gram(layout, matrix, rhs, *args, **kwargs):
        expected_gram = checked_grams.pop()
        assert layout.sharded and 0 < matrix.shape[0] < matrix.shape[1]
        expected_rows = expected_gram[layout.offset : layout.offset + len(matrix)]
        torch.testing.assert_close(matrix, expected_rows, atol=1e-12, rtol=1e-11)
        return solve(layout, matrix, rhs, *args, **kwargs)

    centered = (tensor - expected_weights.to(tensor.dtype) @ tensor) * expected_weights.sqrt()[
        :, None
    ]
    rank_ordered = torch.cat([torch.cat((part.real, part.imag)) for part in centered.split(counts)])
    checked_grams.append(rank_ordered @ rank_ordered.T)
    with monkeypatch.context() as patch:
        patch.setattr(GramLayout, "solve", verify_gram)
        result = sharded.solve(qgt, target[off:end])
    assert not checked_grams
    torch.testing.assert_close(result.direction, expected.direction, atol=1e-12, rtol=1e-11)
    assert result.dual_residual is not None
    assert result.residual <= 1e-12 and result.dual_residual <= 1e-12
    with monkeypatch.context() as patch:
        patch.setattr(_gram, "_reuse_cg_workspace", lambda *_: True)
        result = sharded.solve(qgt, target[off:end])
        torch.testing.assert_close(result.direction, expected.direction, atol=1e-12, rtol=1e-11)
        assert result.dual_residual is not None
        assert result.residual <= 1e-12 and result.dual_residual <= 1e-12
        # More ranks than real parameters leaves empty parameter-column shards.
        thin = QGT(tensor[off:end, :1], weights, parallel=parallel)
        full = QGT(tensor[:, :1], expected_weights)
        result = sharded.solve(thin, target[off:end])
        expected_thin = MinSR(0.1).solve(full, target)
        torch.testing.assert_close(
            result.direction, expected_thin.direction, atol=1e-12, rtol=1e-11
        )

    torch.manual_seed(3)
    vacuum, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(vacuum, occupied)] * 5, sector={0: 2})
    x = space.index.unrank(raw.long() - 1)
    model = NNBF(space, hidden_sizes=(4,), complex_phase=True).to(device)
    jacobian = LogDerivatives(model, x, chunk_size=2).jacobian()
    estimate = MonteCarloEstimate(SampleBatch(x[off:end]), values[off:end], weights, mean)
    reference = MonteCarloEstimate(SampleBatch(x), values, expected_weights, exact_mean)
    force = energy_gradient(model, x, expected_weights, values - exact_mean)
    actual = MinSR(0.1).direction(model, estimate, force, chunk_size=2, parallel=parallel)
    expected = MinSR(0.1).solve(QGT(jacobian, reference.weights), reference.values - reference.mean)
    torch.testing.assert_close(actual.direction, expected.direction, atol=1e-10, rtol=1e-9)
    centered = (
        jacobian - expected_weights.to(jacobian.dtype) @ jacobian
    ) * expected_weights.sqrt()[:, None]
    interleaved = torch.view_as_real(centered).transpose(1, 2).reshape(2 * len(x), -1)
    reference_gram = interleaved @ interleaved.T
    modes = [(1, False), (8, False)]
    if device.type == "cuda":
        modes.append((8, True))
    for bundle, overlap in modes:
        checked_grams.append(reference_gram)
        with monkeypatch.context() as patch:
            patch.setattr(GramLayout, "solve", verify_gram)
            patch.setattr(_factor_gram, "_BUNDLE_LIMIT", bundle)
            patch.setattr(_factor_gram, "use_gram_overlap", lambda _, enabled=overlap: enabled)
            tiles = GramLayout.tiles
            if overlap:
                # Exercise slot reuse even when there are only two owners.
                patch.setattr(GramLayout, "tiles", lambda layout, _: tiles(layout, 1))
            combined = sharded._direction_with_force(
                model, estimate, chunk_size=2, parallel=parallel
            )
            assert combined is not None
            result, actual_force = combined
        assert not checked_grams
        torch.testing.assert_close(actual_force, flatten(force), atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(result.direction, expected.direction, atol=1e-10, rtol=1e-9)
        assert result.dual_residual is not None
        assert result.residual <= 1e-12 and result.dual_residual <= 1e-12
    if device.type == "cuda":
        accumulate = _factor_gram._accumulate_factor_tile
        produced = 0

        def fail_with_payload_in_flight(*args):
            nonlocal produced
            produced += 1
            if parallel.rank == 0 and produced == 2:
                raise MemoryError("injected Gram tile failure")
            return accumulate(*args)

        with monkeypatch.context() as patch:
            patch.setattr(_factor_gram, "_BUNDLE_LIMIT", 8)
            patch.setattr(_factor_gram, "use_gram_overlap", lambda _: True)
            patch.setattr(_factor_gram, "_accumulate_factor_tile", fail_with_payload_in_flight)
            with pytest.raises(MemoryError):
                sharded._direction_with_force(model, estimate, chunk_size=2, parallel=parallel)
        assert produced == 2
        store = _gram._add_owner_rows

        def fail_on_final_owner(*args):
            if parallel.rank == parallel.size - 1:
                raise MemoryError("injected final Gram write failure")
            store(*args)

        with monkeypatch.context() as patch:
            patch.setattr(_factor_gram, "_BUNDLE_LIMIT", 8)
            patch.setattr(_factor_gram, "use_gram_overlap", lambda _: True)
            patch.setattr(_gram, "_add_owner_rows", fail_on_final_owner)
            with pytest.raises(MemoryError):
                sharded._direction_with_force(model, estimate, chunk_size=2, parallel=parallel)
    for use_root in (False, True):
        with monkeypatch.context() as patch:
            patch.setattr(_ntk, "use_root_gram", lambda *_: use_root)
            fused_result = MinSR(0.1)._direction_with_force(
                model, estimate, chunk_size=2, parallel=parallel
            )
            assert fused_result is not None
            fused, fused_force = fused_result
        torch.testing.assert_close(fused_force, flatten(force), atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(fused.direction, expected.direction, atol=1e-10, rtol=1e-9)


def test_replicated_minsr_direct_solve_recovers_with_empty_rank(distributed_device, monkeypatch):
    from nqs_torch.optimizer import _gram_solve

    parallel = SampleParallel(dist.group.WORLD)
    x = torch.tensor([[1, -2], [-3, 4], [2, 1]], device=distributed_device, dtype=torch.float64)
    y = x.new_tensor([3, 1, -2])
    local = slice(None) if parallel.rank == 1 else slice(0)
    metric = QGT.from_design(x[local], complex_rows=False, parallel=parallel)
    solver = MinSR(0.125)

    def fail(*args):
        raise MemoryError("no Cholesky scratch")

    with monkeypatch.context() as patch, pytest.raises(MemoryError):
        if parallel.rank == 0:
            patch.setattr(_gram_solve, "positive_definite", fail)
        solver.solve_target(metric, y[local], euclidean=True)
    result = solver.solve_target(metric, y[local], euclidean=True)
    gram = x.T @ x
    gram.diagonal().add_(0.125)
    torch.testing.assert_close(
        result.direction, torch.linalg.solve(gram, x.T @ y), rtol=1e-12, atol=1e-13
    )


def test_packed_factor_exchange_recovers_after_one_rank_fails(distributed_device, monkeypatch):
    from nqs_torch._precision.failure import coordination_scope

    parallel = SampleParallel(dist.group.WORLD)
    counts = (0,) + (3,) * (parallel.size - 1)
    rows = torch.arange(sum(counts), dtype=torch.float64, device=distributed_device)[:, None]
    start = sum(counts[: parallel.rank])
    x = rows[start : start + counts[parallel.rank]]
    factors = [(x, x + 1, 0), (x + 2, x + 3, 0)]

    def exchange():
        return _factor_gram._packed_factor_views(
            factors, x, counts, counts, parallel, replicate=True
        )

    def fail(*args, **kwargs):
        raise MemoryError("no packing buffer")

    with coordination_scope(parallel, distributed_device):
        for owner, method in ((torch, "cat"), (torch.Tensor, "new_empty")):
            with monkeypatch.context() as patch, pytest.raises(MemoryError):
                if parallel.rank == 0:
                    patch.setattr(owner, method, fail)
                exchange()
        data, pairs = exchange()
    torch.testing.assert_close(data, rows)
    for i, (a, d) in zip(range(2), pairs, strict=True):
        torch.testing.assert_close(a, rows + 2 * i)
        torch.testing.assert_close(d, rows + 2 * i + 1)
        assert a.untyped_storage().data_ptr() == d.untyped_storage().data_ptr()


@pytest.mark.gpu
def test_replicated_narrow_factors_preserve_global_metric(distributed_device, monkeypatch):
    device = distributed_device
    if device.type != "cuda" or dist.get_backend() != "nccl":
        pytest.skip("requires NCCL")
    parallel = SampleParallel(dist.group.WORLD)
    torch.manual_seed(123)
    space = Space([(Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",)))] * 5, sector={0: 2})
    basis = space.index.unrank(torch.arange(10, device=device))
    ids = torch.arange(1025, device=device)
    w = (ids + 1).double()
    w /= w.sum()
    start, count = parallel.partition(len(ids))
    local = slice(start, start + count)
    seen = []
    solve = _ntk._sample_coefficients

    def record(*args, replica, **kwargs):
        seen.append(replica is not None)
        return solve(*args, replica=replica, **kwargs)

    monkeypatch.setattr(_ntk, "_sample_coefficients", record)
    monkeypatch.setattr(_ntk, "use_sharded_ntk", lambda _: True)
    monkeypatch.setattr(_ntk, "use_replicated_factors", lambda _: True)
    for phase in (False, True):
        model = NNBF(space, hidden_sizes=(4,), complex_phase=phase).to(device)
        j = LogDerivatives(model, basis, chunk_size=10).jacobian()[ids % 10]
        y = ids.double().cos() + (1j * ids.double().sin() if phase else 0)
        mean = (w * y).sum()
        j = j - (w[:, None] * j).sum(0)
        metric = (j.mH @ (w[:, None] * j)).real
        force = 2 * (j.mH @ (w * (y - mean)).to(j.dtype)).real
        metric.diagonal().add_(0.2)
        expected = torch.linalg.solve(metric, force)
        est = MonteCarloEstimate(SampleBatch(basis[ids[local] % 10]), y[local], w[local], mean)
        if not phase:

            def fail(*args):
                raise MemoryError("no Gram scratch")

            with monkeypatch.context() as patch, pytest.raises(MemoryError):
                if parallel.rank == 0:
                    patch.setattr(_factor_gram, "_add_replicated_products", fail)
                MinSR(0.2, memory_budget_bytes=1 << 29).direction_target(
                    model, est, 2 * y[local], chunk_size=128, parallel=parallel
                )
        # A single smaller rank must disable the full exchange on every peer.
        for limited in (False, True):
            budget = (32 << 20) * (4 if phase else 1) if limited and not parallel.rank else 1 << 29
            sr = MinSR(0.2, memory_budget_bytes=budget)
            result, actual_force = required(
                sr._direction_with_force(model, est, chunk_size=128, parallel=parallel)
            )
            assert seen.pop() is not limited
            torch.testing.assert_close(actual_force, force, atol=1e-10, rtol=1e-9)
            torch.testing.assert_close(result.direction, expected, atol=1e-10, rtol=1e-9)
        if not phase:
            # Fit four but not six matrices. Only change the shape gate for this fixture.
            with monkeypatch.context() as patch:
                patch.setattr(_factor_gram, "large_factor_rows", lambda n: n == len(ids))
                patch.setattr(_ntk, "use_gram_reductions", lambda _: True)
                for limited in (False, True):
                    mib = 32 if limited and not parallel.rank else 40
                    sr = MinSR(0.2, memory_budget_bytes=mib << 20)
                    result, actual_force = required(
                        sr._direction_with_force(model, est, chunk_size=128, parallel=parallel)
                    )
                    assert seen.pop() is not limited
                    torch.testing.assert_close(actual_force, force, atol=1e-10, rtol=1e-9)
                    torch.testing.assert_close(result.direction, expected, atol=1e-10, rtol=1e-9)


@pytest.mark.gpu
def test_factored_gram_honors_packet_and_packing_budgets(distributed_device, monkeypatch):
    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    if device.type != "cuda" or torch.version.hip or parallel.size not in (2, 3, 4):
        pytest.skip("requires two, three or four NVIDIA NCCL workers")

    counts, budgets = {
        # Fixed 9-row fixture with two factors of widths 4×20 and 5×4.
        # Each case is (bytes, packed, bundles, simultaneous payload buffers).
        2: (
            (0, 9),
            (
                (18648, False, 0, 0),
                (20087, False, 0, 0),
                (20088, False, 1, 1),
                (20447, False, 1, 1),
                (20448, False, 1, 2),
                (27023, False, 1, 2),
                (27024, True, 0, 0),
                (27383, True, 0, 0),
                (27384, True, 1, 1),
                (27743, True, 1, 1),
                (27744, True, 1, 2),
            ),
        ),
        3: (
            (0, 4, 5),
            (
                (12240, False, 0, 0),
                (13319, False, 0, 0),
                (13320, False, 1, 1),
                (13535, False, 1, 1),
                (13536, False, 1, 2),
                (1 << 20, False, 1, 2),
            ),
        ),
        4: (
            (0, 2, 4, 3),
            (
                (10816, False, 0, 0),
                (11751, False, 0, 0),
                (11752, False, 1, 1),
                (11967, False, 1, 1),
                (11968, False, 1, 2),
                (15831, False, 1, 2),
                (15832, True, 0, 0),
                (16047, True, 0, 0),
                (16048, True, 1, 1),
                (16263, True, 1, 1),
                (16264, True, 1, 2),
            ),
        ),
    }[parallel.size]
    torch.manual_seed(43)
    basis = [(Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",)))] * 5
    space = Space(basis, sector={0: 2})
    model = NNBF(space, hidden_sizes=(4,)).to(device)
    assert model.ntk_factor_widths() == ((4, 20, 2), (5, 4, 1))
    assert sum(p.numel() for p in model.parameters()) == 144
    x = space.index.unrank(torch.arange(9, device=device))
    weights = torch.arange(1, 10, dtype=torch.float64, device=device) / 45
    energies = torch.linspace(-0.8, 0.7, 9, dtype=torch.float64, device=device).cos()
    sl = slice(sum(counts[: parallel.rank]), sum(counts[: parallel.rank + 1]))
    estimate = MonteCarloEstimate(SampleBatch(x[sl]), energies[sl], weights[sl], weights @ energies)
    jacobian = LogDerivatives(model, x, chunk_size=2).jacobian().real
    design = (jacobian - weights @ jacobian) * weights.sqrt()[:, None]
    force = design.T @ (2 * weights.sqrt() * (energies - weights @ energies))
    metric = design.T @ design
    metric.diagonal().add_(0.1)
    direction = torch.linalg.solve(metric, force)
    packed, payloads = [], []
    build_packed, build_bundle = _factor_gram._packed_factor_views, _factor_gram._bundled_gram
    new_empty = torch.Tensor.new_empty

    def record_packed(*args):
        packed.append(True)
        return build_packed(*args)

    def record_bundle(
        gram, layout, factors, packed_factors, counts, rows, size, tile, components, *, overlap
    ):
        sizes = []

        def record_workspace(tensor, shape, *args, **kwargs):
            if tensor is gram:
                sizes.append(shape)
            return new_empty(tensor, shape, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "new_empty", record_workspace)
            build_bundle(
                gram,
                layout,
                factors,
                packed_factors,
                counts,
                rows,
                size,
                tile,
                components,
                overlap=overlap,
            )
        # The last two allocations are the separate delta and activation products.
        assert sizes[-2:] == [(tile, 9), (tile, 9)]
        payloads.append(len(sizes) - 2)

    if not _ntk.use_sharded_ntk(device):
        # Exercise the candidate on Ada alongside the native Volta path.
        monkeypatch.setattr(_ntk, "use_sharded_ntk", lambda _: True)
    monkeypatch.setattr(_factor_gram, "_BUNDLE_LIMIT", 2)
    monkeypatch.setattr(_factor_gram, "use_gram_overlap", lambda _: True)
    monkeypatch.setattr(_factor_gram, "_packed_factor_views", record_packed)
    monkeypatch.setattr(_factor_gram, "_bundled_gram", record_bundle)
    for budget, expect_packed, bundles, buffers in budgets:
        policy = MinSR(
            0.1, memory_budget_bytes=budget, gram_storage="sharded", solver="cg", tolerance=1e-12
        )
        solved = policy._direction_with_force(model, estimate, chunk_size=2, parallel=parallel)
        assert solved is not None
        result, actual_force = solved
        assert packed == [True] * expect_packed, budget
        assert payloads == [buffers] * bundles, budget
        packed.clear()
        payloads.clear()
        torch.testing.assert_close(actual_force, force, atol=1e-11, rtol=1e-9)
        torch.testing.assert_close(result.direction, direction, atol=1e-11, rtol=1e-9)
        assert result.dual_residual is not None and result.dual_residual <= 1e-12
        assert result.residual <= 1e-12
        torch.testing.assert_close(estimate.samples.configurations, x[sl], atol=0, rtol=0)


def test_p3_async_scatter_symmetric_and_implicit_dual_distributed(distributed_device, monkeypatch):
    """Verify fixed-draw parallel equivalence for sharded Gram, Nystrom, PIPECGRR, and implicit dual."""
    from nqs_torch.optimizer.solver import pipelined_conjugate_gradient

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    world = parallel.size
    rank = parallel.rank

    if device.type == "cuda" and world == 2 and torch.cuda.get_device_capability(device) == (8, 9):
        from nqs_torch.optimizer._gram import GramLayout, _GramOverlap, sharded_dense_gram

        # 4095 parameters split into 2048 and 2047 columns. The schedule must
        # agree at the symmetric path boundary and keep the short wave contiguous.
        gram_counts = (513, 512)
        layout = GramLayout(gram_counts, parallel, sharded=True)
        gen = torch.Generator(device=device).manual_seed(910)
        columns = torch.randn(
            (sum(gram_counts), 4095), generator=gen, device=device, dtype=torch.float64
        )
        row_span = slice(layout.offset, layout.offset + gram_counts[rank])
        gram = columns.new_zeros(layout.shape)
        waves = []
        submit = _GramOverlap.submit_scatter

        def check_scatter(self, slot, target, send, recv, offset, owned):
            assert send.is_contiguous()
            waves.append(len(recv))
            return submit(self, slot, target, send, recv, offset, owned)

        monkeypatch.setattr(_GramOverlap, "submit_scatter", check_scatter)
        for width in (4095, 4096):
            current = columns if width == 4095 else torch.nn.functional.pad(columns, (0, 1))
            col_offset, local_width = parallel.partition(width)
            sharded_dense_gram(
                gram.zero_(),
                layout,
                current[:, col_offset : col_offset + local_width].contiguous(),
                128,
                n_parameters=width,
                available_bytes=8 << 20,
            )
            torch.testing.assert_close(gram, current[row_span] @ current.T, atol=1e-10, rtol=1e-12)
        assert sum(waves) == max(gram_counts) and waves[-1] < waves[0]

        # Factored waves use the same packed transport with two derivative rows per sample.
        sample_counts = (130, 129)
        sample_layout = GramLayout(sample_counts, parallel, sharded=True)
        first = sample_layout.offset
        local = slice(first, first + sample_counts[rank])
        delta_rows = slice(2 * local.start, 2 * local.stop)
        n = sum(sample_counts)
        activation = columns[:n, :3].contiguous()
        delta = columns[: 2 * n, 3:8].contiguous()
        gram_factored = columns.new_zeros((2 * sample_counts[rank], 2 * n))
        waves.clear()
        _factor_gram._bundled_gram_scatter(
            gram_factored,
            sample_layout,
            [(activation[local], delta[delta_rows], 1)],
            None,
            sample_counts,
            tuple(2 * c for c in sample_counts),
            1,
            2,
            128,
        )
        design = (activation.repeat_interleave(2, dim=0)[:, :, None] * delta[:, None, :]).flatten(1)
        design = torch.cat((design, delta), dim=1)
        torch.testing.assert_close(gram_factored, design[delta_rows] @ design.T)
        assert waves == [256, 4]

    # Uneven sample counts including an empty rank when world >= 3
    if world == 2:
        counts = (13, 19)
    else:
        counts = tuple([0] + [11 + r for r in range(1, world)])
    n_total = sum(counts)
    p_dim = 18
    off = sum(counts[:rank])
    end = off + counts[rank]

    gen = torch.Generator(device="cpu").manual_seed(909)
    jac_full = torch.complex(
        torch.randn((n_total, p_dim), generator=gen, dtype=torch.float64),
        torch.randn((n_total, p_dim), generator=gen, dtype=torch.float64),
    ).to(device)
    w_raw = torch.rand(n_total, generator=gen, dtype=torch.float64).to(device) + 0.1
    w_full = w_raw / w_raw.sum()
    e_full = torch.complex(
        torch.randn(n_total, generator=gen, dtype=torch.float64),
        torch.randn(n_total, generator=gen, dtype=torch.float64),
    ).to(device)
    de_full = e_full - (w_full * e_full).sum()
    reg_extra = (torch.rand(p_dim, generator=gen, dtype=torch.float64) + 0.05).to(device)

    # Independent serial FP64 oracle
    qgt_serial = QGT(jac_full, w_full)
    g_serial = qgt_serial.dense()
    ref_shift = MinSR(0.08).solve(qgt_serial, de_full)
    ref_diag = MinSR(0.08).solve_target(
        qgt_serial, 2 * de_full, diag_scale=0.15, diag_regularization=reg_extra
    )

    qgt_dist = QGT(jac_full[off:end], w_full[off:end], parallel=parallel)
    for pre in ("none", "jacobi", "nystrom"):
        res = MinSR(
            0.08,
            gram_storage="sharded",
            solver="cg",
            tolerance=1e-11,
            max_steps=300,
            preconditioner=pre,
        ).solve(qgt_dist, de_full[off:end])
        dv = res.direction - ref_shift.direction
        g_norm = float(torch.sqrt((dv @ (g_serial @ dv)).clamp_min(0.0)).item())
        assert g_norm < 1e-10
        assert res.residual <= 1e-11
        assert res.dual_residual is not None and res.dual_residual <= 1e-11

    # Only the smallest rank's dense Gram fits at this budget. Every rank must use
    # implicit dual, even if it owns no rows.
    real_rows = 2 * n_total
    gram_rows = (real_rows + world - 1) // world
    min_columns = p_dim // world
    tight_budget = 8 * (6 * min(counts) * p_dim + real_rows * (min_columns + gram_rows + 11))
    res_imp = MinSR(
        0.08,
        memory_budget_bytes=tight_budget,
        gram_storage="auto",
        solver="auto",
        tolerance=1e-11,
        max_steps=300,
    ).solve_target(qgt_dist, 2 * de_full[off:end], diag_scale=0.15, diag_regularization=reg_extra)
    dv_imp = res_imp.direction - ref_diag.direction
    assert float(torch.sqrt((dv_imp @ (g_serial @ dv_imp)).clamp_min(0.0)).item()) < 1e-10
    assert res_imp.residual <= 1e-11

    # Distributed PIPECGRR with explicit scalar all_reduce
    a_full = g_serial + 0.08 * torch.eye(p_dim, dtype=torch.float64, device=device)
    rhs_full = qgt_serial.force(de_full)

    def reduce_fn(vec):
        out = vec.clone()
        parallel.sum_(out)
        return out / world

    res_pipe = pipelined_conjugate_gradient(
        a_full.mv, rhs_full, tolerance=1e-11, max_steps=200, reduce_scalars=reduce_fn
    )
    assert res_pipe.residual <= 1e-11
    torch.testing.assert_close(res_pipe.direction, ref_shift.direction, atol=1e-10, rtol=1e-9)

    # Complex-phase NNBF factored path (o=1 non-divisible phase head) on sharded CG
    torch.manual_seed(77)
    basis = [(Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",)))] * 5
    space = Space(basis, sector={0: 2})
    model = NNBF(space, hidden_sizes=(6,), complex_phase=True).to(device)
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    x_all = space.index.unrank(torch.arange(10, device=device))
    quotient, remainder = divmod(10, world - 1)
    nnbf_counts = (
        (4, 6) if world == 2 else (0, *(quotient + (i < remainder) for i in range(world - 1)))
    )
    n_off = sum(nnbf_counts[:rank])
    n_end = n_off + nnbf_counts[rank]
    w_nnbf = torch.arange(1, 11, dtype=torch.float64, device=device) / 55.0
    e_nnbf = torch.complex(
        torch.linspace(-1.0, 1.0, 10, dtype=torch.float64, device=device),
        torch.linspace(0.5, -0.4, 10, dtype=torch.float64, device=device),
    )
    mean_nnbf = (w_nnbf * e_nnbf).sum()
    est_local = MonteCarloEstimate(
        SampleBatch(x_all[n_off:n_end]), e_nnbf[n_off:n_end], w_nnbf[n_off:n_end], mean_nnbf
    )
    jac_nnbf = LogDerivatives(model, x_all, chunk_size=4).jacobian()
    ref_nnbf = MinSR(0.1).solve(QGT(jac_nnbf, w_nnbf), e_nnbf - mean_nnbf)
    nnbf_solve = MinSR(
        0.1, gram_storage="sharded", solver="cg", tolerance=1e-11
    )._direction_with_force(model, est_local, chunk_size=4, parallel=parallel)
    assert nnbf_solve is not None
    got_nnbf, _ = nnbf_solve
    assert got_nnbf.residual <= 1e-11
    torch.testing.assert_close(got_nnbf.direction, ref_nnbf.direction, atol=1e-10, rtol=1e-9)


def test_factored_targets_with_empty_rank_and_zero_mass(distributed_device, monkeypatch):
    """A zero-weight row and a completely empty shard contribute no Jacobian columns."""
    parallel, device = SampleParallel(dist.group.WORLD), distributed_device
    if parallel.size < 2:
        pytest.skip("requires an empty rank and at least one rank with samples")
    vacuum, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(vacuum, occupied)] * 5, sector={0: 2})
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(torch.Generator().manual_seed(33).get_state())
        model = NNBF(space, hidden_sizes=(4,), complex_phase=True).to(device)
    ids = torch.arange(10, device=device)
    x = space.index.unrank(ids)
    w = ids.to(torch.float64)
    w = w / w.sum()
    target = torch.complex(w.sin(), w.cos())
    target[0] = target.new_tensor(11.0 - 7.0j)
    take = ids % (parallel.size - 1) == parallel.rank - 1
    estimate = MonteCarloEstimate(SampleBatch(x[take]), target[take], w[take], w.new_zeros(()))
    jac = LogDerivatives(model, x, chunk_size=4).jacobian()
    design = w.sqrt()[:, None] * (jac - w.to(jac.dtype) @ jac)
    metric = (design.mH @ design).real
    metric.diagonal().add_(0.15)

    def no_dense(*args):
        raise AssertionError("expected factored derivatives")

    monkeypatch.setattr(MinSR, "_dense_qgt", no_dense)
    for euclidean in (True, False):
        actual, force = MinSR(0.15).direction_target(
            model, estimate, target[take], chunk_size=3, parallel=parallel, euclidean=euclidean
        )
        rhs = target if euclidean else w.sqrt() * target
        expected_force = (design.mH @ rhs).real
        expected = torch.linalg.solve(metric, expected_force)
        torch.testing.assert_close(force, expected_force, atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(actual.direction, expected, atol=1e-10, rtol=2e-9)
