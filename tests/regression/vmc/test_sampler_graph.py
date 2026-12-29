"""Match persistent CUDA Graph trajectories to eager mixed execution."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from nqs_torch._kernels.native.cuda import sampler_graph
from nqs_torch._native import native_operator
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF
from nqs_torch.sampler import MetropolisSampler, SamplerState
from nqs_torch.sampler.rules import CompositeRule, DoubleExcitationRule, FermionHopRule
from nqs_torch.vqs import MCState
from tests._fixtures import output_hook, required


@pytest.mark.gpu
def test_sampler_graph_replays_live_parameters_rng_and_owns_outputs():
    if torch.cuda.get_device_capability() != (8, 9) or not "2.14" <= torch.__version__ < "2.15":
        pytest.skip("CUDA Graph RNG qualification requires Ada and PyTorch 2.14")

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

        def forward(self, x):
            return self.layers(x.to(torch.float64)).squeeze(-1)

    def draw(state):
        return state._precision_call("value", state.sample)

    model = Model().double().cuda()
    space = Space([(Q(), Q())] * 8)
    sampler = MetropolisSampler(space, n_chains=64, n_discard=1)
    captured = MCState(model, sampler, n_samples=192, precision="mixed", seed=61)
    eager = MCState(deepcopy(model), sampler, n_samples=192, precision="mixed", seed=61)
    execution = captured._precision_execution
    held = None
    for step in range(7):
        if step == 5:
            sampler.n_rethermalize = 2
        if step:
            with torch.no_grad():
                layer = model.layers[0]
                assert isinstance(layer, nn.Linear)
                layer.weight.add_(0.01)
                if step == 3:
                    layer.weight.data = layer.weight.detach().clone()
            eager.model.load_state_dict(model.state_dict())
        assert execution is not None
        old_graph = execution.sampler_graph
        got = draw(captured)
        with patch.object(sampler_graph, "replay_trajectory", return_value=None):
            expected = draw(eager)
        torch.testing.assert_close(got.configurations, expected.configurations, rtol=0, atol=0)
        torch.testing.assert_close(got.log_psi, expected.log_psi, rtol=0, atol=0)
        actual_chains, eager_chains = captured.sampler_state, eager.sampler_state
        assert isinstance(actual_chains, SamplerState) and isinstance(eager_chains, SamplerState)
        torch.testing.assert_close(
            actual_chains.configurations,
            eager_chains.configurations,
            rtol=0,
            atol=0,
        )
        assert actual_chains.accepted == eager_chains.accepted
        assert (
            actual_chains.sweeps == eager_chains.sweeps == 1 + 3 * (step + 1) + 2 * max(0, step - 4)
        )
        assert torch.equal(captured.sampler_rng.get_state(), eager.sampler_rng.get_state())
        if step:
            assert execution is not None
            assert execution.sampler_graph is not None
        if step in (2, 4, 6):
            assert execution.sampler_graph is old_graph
        if step in (3, 5):
            assert execution.sampler_graph is not old_graph
        if step == 1:
            held = (got, got.configurations.clone(), got.log_psi.clone())
        if held is not None:
            batch, configurations, logs = held
            assert torch.equal(batch.configurations, configurations)
            assert torch.equal(batch.log_psi, logs)


@pytest.mark.gpu
def test_fp64_burn_in_graph_preserves_rng_samples_and_counters(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    if (
        not sampler_graph.use_modern_inference_graph(device)
        or native_operator(device, "cublas_lu") is None
    ):
        pytest.skip("FP64 burn-in graphs require the qualified Ampere or Ada runtime and native LU")
    # Exercise standalone burn-in even on Ada, where the short-block path takes precedence.
    monkeypatch.setattr("nqs_torch.sampler._metropolis.use_fp64_sampler_graph", lambda _: False)

    torch.manual_seed(92)
    empty, occupied = (Q(n, groups=("U1Fermi",)) for n in (0, 1))
    space = Space([(empty, occupied)] * 16, sector={0: 8})
    model = NNBF(space, hidden_sizes=(16,), device=device)
    rule = CompositeRule((FermionHopRule(), DoubleExcitationRule()), (0.75, 0.25))
    sampler = MetropolisSampler(space, rule=rule, n_chains=64, n_discard=259)
    captured = MCState(model, sampler, n_samples=151, seed=71)
    eager = MCState(deepcopy(model), sampler, n_samples=151, seed=71)

    for supplied_state in (False, True):
        if supplied_state:
            rows = space.random_states(64, generator=torch.Generator().manual_seed(918)).to(device)
            captured.sampler_state = eager.sampler_state = SamplerState(rows)
        with patch.object(sampler_graph, "_capture", wraps=sampler_graph._capture) as capture:
            got = captured.sample()
            assert capture.call_count == 1
        with patch.object(sampler_graph, "replay_burn_in", return_value=None):
            expected = eager.sample()
        assert torch.equal(got.configurations, expected.configurations)
        assert got.chain_ids is not None and expected.chain_ids is not None
        assert got.time_ids is not None and expected.time_ids is not None
        assert torch.equal(got.chain_ids, expected.chain_ids)
        assert torch.equal(got.time_ids, expected.time_ids)
        torch.testing.assert_close(got.log_psi, expected.log_psi, rtol=0, atol=1e-13)
        actual_state, expected_state = captured.sampler_state, eager.sampler_state
        assert isinstance(actual_state, SamplerState) and isinstance(expected_state, SamplerState)
        assert torch.equal(actual_state.configurations, expected_state.configurations)
        assert (actual_state.sweeps, actual_state.accepted, actual_state.attempts) == (
            expected_state.sweeps,
            expected_state.accepted,
            expected_state.attempts,
        )
        assert torch.equal(captured.sampler_rng.get_state(), eager.sampler_rng.get_state())


@pytest.mark.gpu
@torch.no_grad()
def test_native_precision_neighbor_graph_replays_live_parameters_on_caller_stream():
    from nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph import (
        neighbor_graph_workspace,
        replay_neighbors,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(762)
    empty, occupied = (Q(n, groups=("U1Fermi",)) for n in (0, 1))
    space = Space([(empty, occupied)] * 16, sector={0: 8})
    model = NNBF(space, hidden_sizes=(32,), device=device)
    workspace = neighbor_graph_workspace(None, model, device, 128 << 20)
    if workspace is None or native_operator(device, "cublas_lu") is None:
        pytest.skip("requires the qualified CUDA native inference graph backend")
    x = space.index.unrank(torch.arange(557)).to(device)
    stream = torch.cuda.Stream(device=device)
    caller = torch.cuda.current_stream(device)
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        held = replay_neighbors(model, x, 256, workspace=workspace)
        assert held is not None and workspace.capture is not None
        original = workspace.capture
        before = held.clone()
        torch.testing.assert_close(held, model(x), atol=2e-11, rtol=1e-10)
        model.orbitals.add_(0.01)
        after = replay_neighbors(model, x, 256, workspace=workspace)
        torch.testing.assert_close(after, model(x), atol=2e-11, rtol=1e-10)
        torch.testing.assert_close(held, before, atol=0, rtol=0)
        assert workspace.capture is original and workspace.charged_bytes > 0
        with model.register_forward_hook(lambda _model, _args, out: out):
            assert replay_neighbors(model, x, 256, workspace=workspace) is None
        assert workspace.capture is None and workspace.charged_bytes == 0
        with patch(
            "nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph.private_pool_bytes",
            return_value=workspace.budget,
        ):
            assert replay_neighbors(model, x, 256, workspace=workspace) is None
        assert workspace.capture is None and workspace.charged_bytes == 0
    caller.wait_stream(stream)


@pytest.mark.gpu
def test_fp64_short_block_sampler_graph_multistream_and_memory_policy():
    from nqs_torch._precision.failure import NumericalValueError
    from nqs_torch.memory import MemoryPolicy
    from nqs_torch.sampler.rules import ExchangeRule

    device = torch.device("cuda", torch.cuda.current_device())
    if not sampler_graph.use_fp64_sampler_graph(device):
        pytest.skip("FP64 short-block sampler graphs require Ada + PyTorch 2.12+ with Triton")

    torch.manual_seed(42)
    empty, occupied = (Q(n, groups=("U1Fermi",)) for n in (0, 1))
    space = Space([(empty, occupied)] * 16, sector={0: 4})
    base_model = NNBF(
        space, hidden_sizes=(32,), n_determinants=1, complex_phase=True, device=device
    )

    # 1. Exact parity on full block (sweep=12), remainder block (sweep=20), and in-place updates
    for n_chains, sweep_size, n_discard, n_samples in ((32, 12, 8, 128), (64, 20, 6, 300)):
        model = deepcopy(base_model)
        s_graph = MetropolisSampler(
            space,
            rule=ExchangeRule(),
            n_chains=n_chains,
            sweep_size=sweep_size,
            n_discard=n_discard,
        )
        s_eager = MetropolisSampler(
            space,
            rule=ExchangeRule(),
            n_chains=n_chains,
            sweep_size=sweep_size,
            n_discard=n_discard,
        )
        s_eager._fp64_graph_enabled = False
        g1 = torch.Generator(device=device).manual_seed(314)
        g2 = torch.Generator(device=device).manual_seed(314)
        b1, st1 = s_graph.sample(model, n_samples=n_samples, generator=g1)
        b2, st2 = s_eager.sample(model, n_samples=n_samples, generator=g2)
        assert st1 is not None and st2 is not None
        assert torch.equal(b1.configurations, b2.configurations)
        torch.testing.assert_close(b1.log_psi, b2.log_psi, rtol=0, atol=0)
        assert st1.accepted == st2.accepted and torch.equal(g1.get_state(), g2.get_state())

        held_x = b1.configurations.clone()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.01)
        b1_next, st1_next = s_graph.sample(model, n_samples=n_samples, generator=g1, state=st1)
        b2_next, st2_next = s_eager.sample(model, n_samples=n_samples, generator=g2, state=st2)
        assert st1_next is not None and st2_next is not None
        assert torch.equal(b1_next.configurations, b2_next.configurations)
        torch.testing.assert_close(b1_next.log_psi, b2_next.log_psi, rtol=0, atol=0)
        assert st1_next.accepted == st2_next.accepted
        assert torch.equal(b1.configurations, held_x)
        rep = s_graph.graph_report()
        assert rep is not None and rep["captures"] == 1 and rep["hits"] == 1

    # 2. Three interleaved RNG streams (production, measurement, shadow) without eviction
    model = deepcopy(base_model)
    sampler = MetropolisSampler(space, rule=ExchangeRule(), n_chains=64, sweep_size=12, n_discard=4)
    state = MCState(
        model, sampler, n_samples=256, seed=11, device=device, memory=MemoryPolicy("auto")
    )
    gens = [
        state.sampler_rng,
        torch.Generator(device=device).manual_seed(22),
        torch.Generator(device=device).manual_seed(33),
    ]
    states: list[SamplerState | None] = [None, None, None]
    for _ in range(2):
        for idx, gen in enumerate(gens):
            _, states[idx] = state._sample_stream(
                generator=gen, state=states[idx], update_diagnostics=False
            )
    mem_rep = state.memory_report()
    assert mem_rep is not None and mem_rep["sampler_graph"] is not None
    sg = mem_rep["sampler_graph"]
    assert sg["captures"] == 3 and sg["hits"] == 3 and sg["evictions"] == 0

    sg["last_decision"].clear()
    after = state.memory_report()
    assert (
        after is not None
        and after["sampler_graph"]["last_decision"]["path"] == "fp64_short_block_graph"
    )

    # 3. RNG rollback reproduces exact trajectory on replay
    snap_rng = gens[0].get_state().clone()
    snap_st = deepcopy(states[0])
    ba, _ = state._sample_stream(generator=gens[0], state=snap_st, update_diagnostics=False)
    gens[0].set_state(snap_rng)
    bb, _ = state._sample_stream(generator=gens[0], state=snap_st, update_diagnostics=False)
    assert torch.equal(ba.configurations, bb.configurations)

    cache = state._sampler_graph
    assert isinstance(cache, sampler_graph.SamplerGraphCache)
    pools = {entry.graph.pool() for entry in cache.entries.values()}
    assert len(pools) == 1
    if torch.cuda.get_allocator_backend() == "native":
        pool_bytes = sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot(include_traces=False)
            if seg["device"] == device.index and seg["segment_pool_id"] in pools
        )
        fixed = sum(
            x.nbytes
            for entry in cache.entries.values()
            for x in (entry.static_x, entry.static_logs, entry.static_counters)
        )
        assert pool_bytes > 0 and cache.reserved_growth == pool_bytes + fixed
    cache.set_budget(1)
    assert not cache.entries
    assert cache.reserved_growth == cache.charged_bytes == 0

    # 4. Forward hooks invalidate graph; NaN fails cleanly; tight MemoryPolicy disables cache
    hook_hits = [0]
    with model.register_forward_hook(lambda _m, _i, _o: hook_hits.__setitem__(0, hook_hits[0] + 1)):
        state.sample()
    assert hook_hits[0] > 0

    with torch.no_grad():
        assert model.phase is not None
        model.phase.weight.fill_(float("nan"))
    with pytest.raises(NumericalValueError):
        state.sample()

    tight_model = deepcopy(base_model)
    tight_sampler = MetropolisSampler(space, rule=ExchangeRule(), n_chains=64, n_discard=256)
    tight_state = MCState(
        tight_model,
        tight_sampler,
        n_samples=128,
        seed=5,
        device=device,
        memory=MemoryPolicy(budget_bytes=4 << 20),
    )
    with (
        patch("nqs_torch.sampler._metropolis.use_fp64_sampler_graph", return_value=False),
        patch.object(sampler_graph, "replay_burn_in") as burn_in,
    ):
        tight_state.sample()
        burn_in.assert_not_called()
    assert tight_state._sampler_graph is None and tight_sampler.graph_report() is None


@pytest.mark.gpu
@torch.no_grad()
def test_graph_only_captures_the_proposed_logs():
    if torch.cuda.get_device_capability() not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada proposal replay")
    device = torch.device("cuda", torch.cuda.current_device())

    class Lookup(nn.Module):
        cuda_graph_safe = True
        values: torch.Tensor

        def __init__(self):
            super().__init__()
            self.register_buffer("values", torch.arange(2, device=device, dtype=torch.float64))

        def forward(self, x):
            return torch.complex(self.values[x[:, 0]], self.values[x[:, 1]])

    empty, occupied = (Q(n, groups=("U1Fermi",)) for n in (0, 1))
    space = Space([(empty, occupied)] * 8, sector={0: 4})
    samples = [
        MetropolisSampler(space, rule=FermionHopRule(), n_chains=73, sweep_size=3, n_discard=2)
        for _ in range(2)
    ]
    samples[1]._fp64_graph_enabled = False
    model = Lookup()
    generators = [torch.Generator(device=device).manual_seed(117) for _ in samples]

    def compare():
        (a, u), (b, v) = [
            sampler.sample(model, n_samples=203, generator=g)
            for sampler, g in zip(samples, generators, strict=True)
        ]
        torch.testing.assert_close(a.log_psi, b.log_psi, rtol=0, atol=0)
        assert torch.equal(a.configurations, b.configurations)
        assert isinstance(u, SamplerState) and isinstance(v, SamplerState)
        assert u.accepted == v.accepted and torch.equal(u.configurations, v.configurations)
        assert torch.equal(generators[0].get_state(), generators[1].get_state())
        return a.log_psi

    first = compare()
    assert first is not None
    saved = first.clone()
    model.values.mul_(0.25)
    compare()
    assert torch.equal(first, saved)
    assert required(samples[0].graph_report())["captures"] == 1
    model.values = -model.values
    compare()
    report = samples[0].graph_report()
    assert report is not None
    assert report["captures"] == 2 and report["replays"] == 45
    with model.register_forward_hook(output_hook(lambda y: y * 2)):
        compare()
    assert required(samples[0].graph_report())["entries"] == 0
    if sampler_graph.use_fp64_sampler_graph(device):
        bounded = sampler_graph.SamplerGraphCache(budget=8 << 20)
        samples[0]._graph_cache = bounded
        compare()
        assert samples[0]._graph_cache is bounded and not bounded.entries

        from nqs_torch.memory import MemoryPolicy

        def state(limit, *, tune=True):
            sampler = MetropolisSampler(
                space, rule=FermionHopRule(), n_chains=320, sweep_size=2, n_discard=2
            )
            return MCState(
                model,
                sampler,
                n_samples=640,
                seed=12,
                device=device,
                memory=MemoryPolicy(limit, tune=tune),
            )

        managed, eager = state(1 << 30), state(1 << 30, tune=False)
        for _ in range(2):
            a, b = managed.sample(), eager.sample()
            assert torch.equal(a.configurations, b.configurations)
            assert a.log_psi is not None and b.log_psi is not None
            assert torch.equal(a.log_psi, b.log_psi)
            assert isinstance(managed.sampler_state, SamplerState) and isinstance(
                eager.sampler_state, SamplerState
            )
            assert managed.sampler_state.accepted == eager.sampler_state.accepted
            assert torch.equal(managed.sampler_rng.get_state(), eager.sampler_rng.get_state())
            model.values.mul_(0.75)
            managed._plan_memory(None)
        info = managed.memory_report()
        assert info is not None
        graph = info["sampler_graph"]
        assert graph["captures"] == 1 and graph["replays"] > 0
        assert 0 < graph["charged_bytes"] == info["plan"]["sampler_graph_budget_bytes"]
        assert graph["reserved_growth_bytes"] <= graph["planned_bytes"]
        assert managed.sampler.graph_report() is None
        assert required(eager.memory_report())["sampler_graph"] is None
        managed.memory = MemoryPolicy(128 << 20)
        managed._plan_memory(None)
        assert required(managed.memory_report())["sampler_graph"] is None
