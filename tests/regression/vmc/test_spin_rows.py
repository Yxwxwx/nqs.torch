"""Packed occupations, basis conventions and replay of ordered neighbors."""

from typing import Literal

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin
from tests._fixtures import output_hook, required
from tests._fixtures.spin import _sector, _sz


@torch.no_grad()
def test_packed_spatial_order_restores_signed_multistate_rows():
    from nqs_torch.local_energy._polar import _packed_polar
    from nqs_torch.memory import _inference_workspace
    from nqs_torch.wavefunction import packed_spatial_order

    torch.manual_seed(31)
    # Exercise both sign bits of the packed integer, unequal and repeated rows,
    # and a reversed pair spanning different forward tiles.
    for sites, dtype in ((16, torch.int32), (32, torch.int64)):
        space = _sz(sites, 2 * sites - 4, 0)
        x = torch.nn.functional.pad(_sector(_sz(6, 8, 0)), (sites - 6, 0), value=3)
        x = x.repeat(6, 1)[torch.randperm(len(x) * 6)]
        codes = (x << (2 * torch.arange(sites))).sum(1).to(dtype)
        assert codes.min() < 0 < codes.max()
        states = [
            SpinAdaptedNNBF(space, two_s=s, hidden_sizes=(8,), decomposition="real_interpolation")
            for s in (0, 2)
        ]
        assert packed_spatial_order(StateCollection(states)) is None
        for state in states:
            family = StateCollection([state, state])
            plan = packed_spatial_order(family)
            assert plan is not None
            ordered, _, _ = plan(codes)
            assert len(ordered) < len(codes.unique())
            for (keys, inverse), tile in zip(
                plan.groups(ordered, 13), ordered.split(13), strict=True
            ):
                shift = 2 * torch.arange(sites)
                rows = (tile.long()[:, None] >> shift) & 3
                expected_charge = (rows & 1) + (rows >> 1)
                torch.testing.assert_close(
                    (keys[inverse].long()[:, None] >> shift) & 3, expected_charge
                )
            expected = family.amplitude(x)
            for budget in (1024, 32 << 20):
                with _inference_workspace(budget):
                    unit, scale = _packed_polar(family, codes, 1024, (sites, 2))
                torch.testing.assert_close(unit * scale.exp(), expected, atol=1e-13, rtol=1e-11)
            state.execution = "torch"
            assert packed_spatial_order(family) is None
        assert packed_spatial_order(StateCollection([states[0], nn.Identity()])) is None


@pytest.mark.distributed
@torch.no_grad()
def test_compact_spin_order_preserves_the_full_fock_word(distributed_device):
    from nqs_torch._dispatch import use_compact_spin_keys
    from nqs_torch.wavefunction import SpatialOrder

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    gen = torch.Generator(device=device).manual_seed(77)
    for sites, dtype in ((10, torch.int32), (21, torch.int64)):
        x = torch.randint(4, (65537, sites), device=device, generator=gen)
        x[0] = 3
        x[1] = 0
        x[2, -1] = 2
        x[3] = x[2]
        bits = 2 * torch.arange(sites, device=device)
        codes = (x << bits).sum(1).to(dtype)
        assert use_compact_spin_keys(codes, sites)
        assert not use_compact_spin_keys(codes, 22)
        assert not use_compact_spin_keys(codes, 4 * codes.element_size())
        swapped = (((x % 2) * 2 + x // 2) << bits).sum(1).to(dtype)
        reps = torch.minimum(codes, swapped)
        unique = SpatialOrder()(codes, sites=sites, partitions=2, unique=True)
        assert unique[2] is None and torch.equal(unique[0][unique[1]], codes)
        torch.testing.assert_close(
            unique, SpatialOrder()(codes, partitions=2, unique=True), atol=0, rtol=0
        )
        for parity, partitions in ((0, 1), (1, 2)):
            plan = SpatialOrder(parity)
            ordered, restore, phase = plan(codes, sites=sites, partitions=partitions)
            assert torch.equal(ordered[restore], reps)
            assert len(ordered) == len(reps.unique())
            negative = (swapped < codes) & ((x == 3).sum(1) % 2 != parity)
            assert phase is not None
            assert torch.equal(phase, 1 - 2 * negative.to(torch.int8))
            torch.testing.assert_close(
                (ordered, restore, phase), plan(codes, partitions=partitions), atol=0, rtol=0
            )


@pytest.mark.distributed
@torch.no_grad()
def test_ordered_charge_tiles_keep_electron_and_hole_rows(distributed_device, monkeypatch):
    from nqs_torch.local_energy import _polar, _values
    from nqs_torch.memory import _inference_workspace

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    torch.manual_seed(3241)
    space = _sz(9, 8, 0)
    x = space.index.unrank(torch.arange(11161, device=device))
    codes = (x << (2 * torch.arange(9, device=device))).sum(1).int()
    models = [
        SpinAdaptedNNBF(
            space,
            two_s=0,
            hidden_sizes=(16,),
            representation=rep,
            n_orbital_sets=2,
            memory_budget_bytes=88 << 20,
            decomposition="real_interpolation",
        ).to(device)
        for rep in ("hole", "electron")
    ]
    expected = torch.stack([head.amplitude(x) for head in models], 1)
    family = StateCollection(models)
    original, seen = SpinAdaptedNNBF._prepare_rows, []

    def record(self, batch, fast, deduplicate, budget, groups=None):
        if groups is not None:
            seen.append(self)
            assert len(groups[1]) == len(batch)
        return original(self, batch, fast, deduplicate, budget, groups)

    monkeypatch.setattr(SpinAdaptedNNBF, "_prepare_rows", record)
    with _inference_workspace(128 << 20):
        units, scales = _polar._packed_polar(family, codes, 1024, (9, 2))
    assert all(seen.count(head) >= 4 for head in models)
    torch.testing.assert_close(units * scales.exp(), expected, rtol=2e-10, atol=1e-12)
    seen.clear()
    logs, inverse = _values._evaluate_packed(models[1], codes[:1], codes[1:], 9, 2, 1024)
    assert len(seen) >= 4
    torch.testing.assert_close(logs[inverse].exp().real, expected[:, 1], rtol=2e-10, atol=1e-12)


@pytest.mark.gpu
@torch.no_grad()
def test_packed_single_state_restores_phases_and_cache_keys():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.hamiltonian.packed import pack_cuda
    from nqs_torch.local_energy._amplitudes import AmplitudeCache
    from nqs_torch.local_energy._values import _evaluate_packed, _packed_order

    torch.manual_seed(456)
    space = _sz(8, 6, 0)
    x = space.index.unrank(torch.arange(space.index.dimension, device="cuda"))
    codes = pack_cuda(x, 2)
    for spin in (0, 2):
        model = SpinAdaptedNNBF(
            space, two_s=spin, hidden_sizes=(12,), decomposition="real_interpolation"
        ).cuda()
        assert _packed_order(model, codes, 2, 1024, 64) is None
        with model.register_forward_hook(lambda *args: None):
            assert _packed_order(model, codes, 2, 1024, 1 << 23) is None
        (ordered, _, sign), _ = required(_packed_order(model, codes, 2, 1024, 1 << 23))
        assert sign is not None
        assert len(ordered) < len(codes) and (sign < 0).any()
        model.execution = "torch"
        expected = model.amplitude(x)
        model.execution = "auto"
        cache = AmplitudeCache(space, 1 << 20)
        for ids in (torch.arange(len(x), device=x.device), torch.randperm(len(x), device=x.device)):
            states = codes[ids]
            logs, inverse = _evaluate_packed(model, states[:10], states[10:], 8, 2, 1024, cache)
            actual = logs[inverse].exp()
            torch.testing.assert_close(actual.real, expected[ids], atol=1e-12, rtol=1e-10)
            torch.testing.assert_close(
                actual.imag, torch.zeros_like(actual.imag), atol=1e-12, rtol=0
            )
        assert cache.hits == len(codes)


@pytest.mark.distributed
@torch.no_grad()
def test_shared_spin_inputs_are_batch_and_convention_local(distributed_device, monkeypatch):
    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires a supported NVIDIA device")
    pytest.importorskip("triton")
    space = _sz(9, 10, 0)
    torch.manual_seed(714)
    states = [
        SpinAdaptedNNBF(
            space,
            two_s=s,
            hidden_sizes=(16,),
            n_orbital_sets=2,
            representation=rep,
            decomposition="real_interpolation",
        ).to(device)
        for s, rep in ((0, "hole"), (0, "hole"), (2, "hole"), (0, "electron"))
    ]
    family = StateCollection(states)
    x = space.index.unrank(torch.arange(1063, device=device))
    original, calls = SpinAdaptedNNBF._prepare_rows, []

    def count(self, batch, *args):
        calls.append(self)
        return original(self, batch, *args)

    monkeypatch.setattr(SpinAdaptedNNBF, "_prepare_rows", count)
    for batch in (x, x.flip(0)):
        expected = torch.stack([state(batch) for state in states], 1)
        calls.clear()
        torch.testing.assert_close(family(batch), expected, rtol=0, atol=0)
        assert calls == [states[0], *states[2:]]
        calls.clear()
        with states[1].register_forward_hook(output_hook(lambda out: out + 0.5)):
            expected[:, 1] += 0.5
            torch.testing.assert_close(family(batch), expected, rtol=0, atol=0)
            assert calls == states


@pytest.mark.distributed
@torch.no_grad()
def test_static_sampler_rows_replay_with_default_scale(distributed_device):
    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    space = _sz(11, 14, 0)
    torch.manual_seed(914)
    heads = [
        SpinAdaptedNNBF(
            space, two_s=0, hidden_sizes=(16,), n_orbital_sets=2, decomposition="singlet_quadrature"
        ).to(device)
        for _ in range(2)
    ]
    family = StateCollection(heads)
    x = space.index.unrank(torch.arange(129, device=device))
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            family.amplitude(x)
            heads[0].amplitude(x, log_scale=0.5)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values = family.amplitude(x)
            scaled = heads[0].amplitude(x, log_scale=0.5)
    torch.cuda.current_stream(device).wait_stream(stream)
    x.copy_(x.flip(0))
    graph.replay()
    expected = family.amplitude(x, log_scale=x.new_zeros((), dtype=torch.float64))
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    torch.testing.assert_close(scaled, expected[:, 0] * np.exp(-0.5), atol=1e-14, rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_spin_row_scan_preserves_original_fermionic_basis():
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models.occupations import spin_rows, spin_words

    for sites in (5, 16, 17, 32, 64):
        for ms, spin in ((0, 0), (0, 2), (2, 2)):
            x = torch.nn.functional.pad(_sector(_sz(5, 4, ms)), (sites - 5, 0))
            for holes in (False, True):
                rows = 3 - x if holes else x
                space = _sz(sites, 2 * sites - 4 if holes else 4, -ms if holes else ms)
                model = SpinAdaptedNNBF(space, two_s=spin, hidden_sizes=(8,)).cuda()
                batch = rows.cuda().T.contiguous().T
                expected = model._encode_rows(batch, False)
                args = batch, 4, holes, ms == 0, spin // 2, spin if abs(ms) < spin else 0
                charge, modes, phase = spin_rows(*args)
                torch.testing.assert_close((charge, modes), expected[:2], rtol=0, atol=0)
                sign = torch.ones_like(phase) if expected[2] is None else expected[2]
                torch.testing.assert_close(phase, sign, rtol=0, atol=0)
                if sites <= 32 and torch.cuda.get_device_capability(batch.device) in {
                    (7, 0),
                    (8, 9),
                }:
                    keys, rows, p = spin_words(*args)
                    offsets = 2 * torch.arange(sites, device=batch.device)
                    assert expected[0] is not None
                    packed = (expected[0] << offsets).sum(1).to(keys.dtype)
                    torch.testing.assert_close(
                        (keys, rows, p), (packed, modes, sign), rtol=0, atol=0
                    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("sites", [7, 37])
def test_frozen_charge_reuse_preserves_spin_and_row_scales(sites):
    pytest.importorskip("triton")
    torch.manual_seed(19)
    space = _sz(sites, 3, 1)
    configs = torch.nn.functional.pad(_sector(_sz(7, 3, 1)), (sites - 7, 0))
    configs = configs.repeat((11, 1)).cuda()
    scales = torch.linspace(-0.5, 0.5, len(configs), device=configs.device, dtype=torch.float64)
    for sets in (1, 3):
        model = SpinAdaptedNNBF(space, two_s=1, n_orbital_sets=sets, device=configs.device)
        backbone = model.backbone
        assert backbone is not None
        counts = []
        hook = backbone.register_forward_pre_hook(lambda _, inputs: counts.append(len(inputs[0])))
        with torch.no_grad():
            actual = model.amplitude(configs, log_scale=scales)
            reused = sum(counts)
            counts.clear()
            object.__setattr__(backbone, "rowwise_occupations", False)
            expected = model.amplitude(configs, log_scale=scales)
        hook.remove()
        assert reused < sum(counts) == len(configs)
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-10)


@pytest.mark.distributed
def test_spatial_tile_preserves_event_budget(distributed_device, monkeypatch):
    from types import SimpleNamespace

    from nqs_torch._backend import nvidia_arch
    from nqs_torch.memory import MemoryPolicy
    from nqs_torch.sampler import NESMetropolis
    from nqs_torch.vqs import MultiState, _multistate_memory

    arch = nvidia_arch(distributed_device)
    if arch not in {(7, 0), (8, 9)}:
        pytest.skip("Volta or Ada spatial tiling")
    space = _sz(16, 8, 0)
    model = StateCollection(
        [
            SpinAdaptedNNBF(
                space,
                two_s=0,
                n_orbital_sets=2,
                hidden_sizes=(384,),
                decomposition="singlet_quadrature",
            )
            for _ in range(2)
        ]
    ).to(distributed_device)
    h = SimpleNamespace(row_capacity=256, space=space)

    def plan(budget, chunk: int | Literal["auto"] = "auto"):
        state = MultiState(
            space,
            model=model,
            sampling=NESMetropolis(mode="born", n_chains=64),
            n_samples=128,
            action_method="systematic",
            action_threshold=0.01,
            chunk_size=chunk,
            memory=MemoryPolicy(budget_bytes=budget),
        )
        return required(state.prepare_memory_plan(h))

    large = (4 if arch == (7, 0) else 6) << 30
    for budget in (512 << 20, large):
        with monkeypatch.context() as patch:
            patch.setattr(_multistate_memory, "packed_spatial_order", lambda _: None)
            base = plan(budget)
        tuned = plan(budget)
        assert base["neighbor_workspace_bytes"] == tuned["neighbor_workspace_bytes"]
        assert tuned["stage_peaks_bytes"]["objective"] <= budget
        if budget == large:
            expected = 24576 if arch == (7, 0) else 32768
            assert base["neighbor_chunk_size"] < tuned["neighbor_chunk_size"] == expected
        else:
            assert base["neighbor_chunk_size"] == tuned["neighbor_chunk_size"]
    assert plan(4 << 30, 37)["neighbor_chunk_size"] == 37
    assert plan(4 << 30, 37)["neighbor_extra_bytes"] == 0
    if arch == (8, 9):
        h.row_capacity = 4096
        for gib, old_tile in ((6, 65536), (10, 98304)):
            tuned = plan(gib << 30)
            with monkeypatch.context() as patch:
                patch.setattr(
                    required(model.state_columns())[0], "_memory_ordered_workspace", lambda _: 0
                )
                fallback = plan(gib << 30)
                patch.setattr(_multistate_memory, "packed_spatial_order", lambda _: None)
                baseline = plan(gib << 30)
            assert tuned["neighbor_workspace_bytes"] == baseline["neighbor_workspace_bytes"]
            assert tuned["neighbor_extra_bytes"] > baseline["neighbor_extra_bytes"] == 0
            assert fallback["neighbor_chunk_size"] == old_tile
            assert old_tile < tuned["neighbor_chunk_size"] <= 196608
            assert tuned["neighbor_chunk_size"] % 32768 == 0
            assert tuned["neighbor_extra_bytes"] + tuned["neighbor_workspace_bytes"] >= (
                2
                * (tuned["workspace_bytes"] - tuned["chunk_size"] * tuned["hamiltonian_row_bytes"])
                // 3
            )
            assert tuned["stage_peaks_bytes"]["objective"] <= gib << 30


@pytest.mark.distributed
@torch.no_grad()
def test_charge_window_spans_bounded_determinant_tiles(distributed_device, monkeypatch):
    from nqs_torch._backend import nvidia_arch
    from nqs_torch.memory import _inference_workspace
    from nqs_torch.models import spin_adapted_nnbf as sa
    from nqs_torch.wavefunction import SpatialOrder

    device = distributed_device
    if nvidia_arch(device) != (8, 9):
        pytest.skip("Ada spatial inference")
    pytest.importorskip("triton")
    torch.manual_seed(765)
    space = _sz(12, 8, 0)
    budget = 12 << 20
    model = SpinAdaptedNNBF(
        space,
        two_s=0,
        hidden_sizes=(64,),
        n_orbital_sets=3,
        decomposition="singlet_quadrature",
        memory_budget_bytes=budget,
    ).to(device)
    ids = torch.randint(space.index.dimension, (4097,), device=device)
    shift = 2 * torch.arange(12, device=device)
    codes = (space.index.unrank(ids) << shift).sum(1)
    order = model.packed_spatial_order()
    assert order is not None
    ordered, _, _ = order(codes)
    rows = (ordered[:, None] >> shift) & 3
    scale = torch.linspace(-2, 2, len(rows), dtype=torch.float64, device=device)
    with monkeypatch.context() as patch:
        patch.setattr(model, "execution", "torch")
        expected = model.amplitude(rows, log_scale=scale)

    forwards, tiles = [], []
    original = sa.spatial_forward
    indexed = sa.indexed_spin_slater

    def record(module, x, *args, **kwargs):
        forwards.append(len(x))
        return original(module, x, *args, **kwargs)

    def fallback(spatial, occupied, *args, **kwargs):
        tiles.append(len(occupied))
        assert args[-1] == budget
        return None

    def probe(spatial, occupied, *args, **kwargs):
        tiles.append(len(occupied))
        assert args[-1] == budget
        return indexed(spatial, occupied, *args, **kwargs)

    groups = next(order.groups(ordered, len(rows)))
    monkeypatch.setattr(sa, "spatial_forward", record)
    monkeypatch.setattr(sa, "indexed_spin_slater", probe)
    with _inference_workspace(1 << 30):
        full = model._evaluate(rows, scale, row_cache={SpatialOrder: groups})
    torch.testing.assert_close(full, expected, rtol=2e-11, atol=1e-13)
    assert forwards == [len(groups[0])] and tiles[0] == len(rows)
    forwards.clear()
    tiles.clear()
    monkeypatch.setattr(sa, "indexed_spin_slater", fallback)
    with _inference_workspace(1 << 30):
        actual = model._evaluate(rows, scale, row_cache={SpatialOrder: groups})
    assert forwards == [len(groups[0])]
    assert tiles[0] == len(rows)
    assert len(tiles) > 2 and sum(tiles[1:]) == len(rows)
    torch.testing.assert_close(actual, expected, rtol=2e-11, atol=1e-13)


@pytest.mark.gpu
@torch.no_grad()
def test_ordered_spin_graph_updates_rows_and_parameters():
    from nqs_torch._dispatch import initial_moment_scope
    from nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph import (
        neighbor_graph_workspace,
    )
    from nqs_torch.local_energy._values import _ordered_reader
    from nqs_torch.memory import _inference_workspace

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(925)
    space = _sz(16, 8, 0)
    model = SpinAdaptedNNBF(
        space,
        two_s=0,
        hidden_sizes=(128,),
        spin_tree=Couple(Spin(4), Spin(4), 0),
        decomposition="real_interpolation",
        memory_budget_bytes=512 << 20,
    ).to(device)
    graph = neighbor_graph_workspace(None, model, device, 256 << 20)
    if graph is None:
        pytest.skip("ordered CUDA graph backend unavailable")

    chunk = 4096
    shift = 2 * torch.arange(16, device=device)
    ids = torch.randint(space.index.dimension, (2 * chunk + 17,), device=device)
    words = (space.index.unrank(ids) << shift).sum(1)
    plan = required(model.packed_spatial_order())
    ordered, _, _ = plan(words)
    # A dense tile, several tiles with repeats, and a short unaligned tail.
    split = chunk + chunk // 4
    codes = torch.cat(
        (
            ordered[:chunk],
            ordered[chunk:split].repeat_interleave(4),
            ordered[split:].repeat_interleave(3),
        )
    ).int()
    x = (codes.long()[:, None] >> shift) & 3

    def evaluate():
        with _inference_workspace(256 << 20):
            reader = required(_ordered_reader(model, codes, chunk, graph=graph))
            outputs = [reader(tile) for tile in x.split(chunk)]
            return torch.cat(outputs).exp()

    with initial_moment_scope(True):
        assert _ordered_reader(model, codes, chunk, graph=graph) is None
    with _inference_workspace(1024):
        read = required(_ordered_reader(model, codes, chunk, graph=graph))
        for tile in x.split(chunk)[:2]:
            read(tile)
        assert graph.capture is None
    for _ in range(2):
        result = evaluate()
        capture = graph.capture
        assert capture is not None and 0 < graph.charged_bytes <= graph.budget
        assert sorted(graph.spatial) == [1024, 2048]
        model.execution = "torch"
        expected = torch.cat([model.amplitude(rows) for rows in x.split(256)])
        model.execution = "auto"
        torch.testing.assert_close(result, expected.to(result.dtype), rtol=2e-10, atol=2e-13)
        linear = model.get_submodule("backbone.2")
        assert isinstance(linear, nn.Linear)
        linear.weight.add_(0.01)
        changed = evaluate()
        assert graph.capture is capture and not torch.equal(changed, result)
        linear.weight = nn.Parameter(linear.weight.clone())
        torch.testing.assert_close(evaluate(), changed, rtol=1e-12, atol=1e-14)
        assert graph.capture is not capture
    assert neighbor_graph_workspace(graph, model, device, (32 << 20) + 1) is graph
    assert graph.capture is None and not graph.spatial and graph.charged_bytes == 0
