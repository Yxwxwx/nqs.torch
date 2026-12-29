"""Born proposals, retries, device graph replay and restart."""

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.checkpoint import load_tuple_configurations, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import (
    NESMetropolis,
    TupleSamplerState,
)
from nqs_torch.sampler.rules import (
    CompositeRule,
    IndependentRule,
    SpinExchangeRule,
    UniformExcitationRule,
)
from nqs_torch.vqs import MultiState
from tests._fixtures.dense import _DenseOp, _TableState


def test_immutable_model_proposal_and_fresh_checkpoint_starts(tmp_path):
    space = Space([[Q(groups=())] * 4])
    h = _DenseOp(space, np.ones((4, 4)))
    values = torch.tensor([[1, 1j], [2, 3], [-1, 1], [0, 2]], dtype=torch.complex128)
    family = StateCollection([_TableState(space, col.real, col.imag) for col in values.T])
    rows = torch.arange(4)[:, None]
    # Enumerate all ordered two-row minors. Column scales cancel in the normalized law.
    i, j = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
    mass = torch.linalg.det(values[torch.stack([i, j], dim=-1)]).abs().square().sum(1)
    manual = IndependentRule(space, rows, mass)
    learned = IndependentRule.from_model(
        space, rows, lambda x: family(x) + x.new_tensor([1000, -1000]), chunk_size=1
    )

    def draw(rule):
        return rule(space, rows.repeat(16, 1), generator=torch.Generator().manual_seed(93))

    torch.testing.assert_close(draw(learned), draw(manual))
    # Sum the ordered minor probabilities of all pairs containing each row.
    inclusion = 2 * mass / mass.sum()
    assert learned.expected_distinct_rows(3) == pytest.approx(
        float((1 - (1 - inclusion) ** 3).sum())
    )
    with pytest.raises(ValueError, match="from_model"):
        manual.expected_distinct_rows(3)
    single = IndependentRule.from_model(space, rows, lambda x: -1000.0 * x[:, 0].double())
    assert single.expected_distinct_rows(100) == 1.0
    with pytest.raises(ValueError, match="rank"):
        IndependentRule.from_model(space, rows, lambda x: torch.zeros(len(x), 2))
    sampler = NESMetropolis(mode="born", n_chains=3, n_discard=0, guide_jump_prob=0.0)
    state = MultiState(space, model=family, sampling=sampler, n_samples=6)
    engine = ExcitedVMC(
        h, state=state, objective=NES(), optimizer=torch.optim.SGD(family.parameters(), lr=0.01)
    )
    starts = rows[torch.tensor([[0, 1], [2, 3], [2, 0]])]
    state.sampler_state = TupleSamplerState(
        starts, sweeps=12, accepted=2, attempts=4, guide_identity="old"
    )
    src = tmp_path / "seed.chk"
    save_checkpoint(engine, src, fingerprint="previous")
    assert torch.equal(load_tuple_configurations(src), starts)


def test_born_retries_balance_all_table_and_sector_paths(monkeypatch):
    # Hold row 0 fixed. Row 3 is reachable only through the uniform sector branch.
    space = Space([[Q(groups=())] * 4])
    rows = torch.arange(4)[:, None]
    weights = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    rule = IndependentRule(space, rows[:3], weights, retry_occupied=True)
    assert rule.fingerprint() != IndependentRule(space, rows[:3], weights).fingerprint()
    # Integrate over both mixture branches, every sector draw and every retry sequence.
    paths = torch.cartesian_prod(torch.arange(2), torch.arange(4), *[torch.arange(3)] * 4)
    gate, sector, picks = paths[:, :1], paths[:, 1:2], paths[:, 2:]
    prob = weights[picks].prod(1) / 8
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: next(uniforms))
    monkeypatch.setattr(rule, "_draw_table", lambda count, generator: picks.flatten())
    # Three nonzero two-row determinant weights from the same two-column family.
    psi = torch.tensor([[1, 0], [1, 2], [2, 1], [0, 3]], dtype=torch.float64)
    pi = torch.linalg.det(
        psi[torch.stack((torch.zeros(4, dtype=torch.long), torch.arange(4)), 1)]
    ).square()
    flow = torch.zeros((4, 4), dtype=torch.float64)
    for i in range(1, 4):
        uniforms = iter([(sector.T + 0.5) / 4, (gate + 0.5) / 2])
        x = rows[i].expand(len(paths), 1)
        tuples = torch.stack((torch.zeros_like(x), x), 1)
        y, ratio = rule.propose_born(space, x, tuples, generator=torch.Generator())
        j = y[:, 0]
        assert (j != 0).all()
        flow[i].scatter_add_(0, j, prob * torch.minimum(pi[i], pi[j] * ratio.exp()))
        assert (flow[i, 1:] > 0).all()
        assert (ratio[j == i] == 0).all()
    torch.testing.assert_close(flow, flow.T, rtol=1e-13, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_born_graph_replays_live_parameters_scales_and_preserves_rng():
    from nqs_torch.memory import MemoryPolicy

    class Head(torch.nn.Module):
        def __init__(self, sign):
            super().__init__()
            self.register_buffer("offset", torch.tensor(0.03, device="cuda", dtype=torch.float64))
            self.slope = torch.nn.Parameter(torch.tensor(sign, device="cuda", dtype=torch.float64))

        def forward(self, x):
            return self.slope * (x[:, 0].double() + self.offset)

    space = Space([[Q(groups=())] * 5])
    h = _DenseOp(space, np.ones((5, 5)))
    model = StateCollection([Head(-0.3), Head(0.6)])
    sampler = NESMetropolis(mode="born", n_chains=8, n_discard=1, guide_jump_prob=0.0)
    state = MultiState(
        space,
        model=model,
        sampling=sampler,
        n_samples=32,
        seed=45,
        device="cuda",
        memory=MemoryPolicy(budget_bytes=1 << 30),
    )
    model.cuda_graph_safe = True
    plan = state.plan_memory(h)
    assert plan is not None and plan["sampler_graph_bytes"] > 0
    graph = state._row_graph
    assert graph is not None and graph.budget == plan["sampler_graph_bytes"]

    def compare():
        rng = state.sampler_rng.get_state()
        old = state.sampler_state
        assert old is None or isinstance(old, TupleSamplerState)
        batch = state.draw_tuple_batch()
        if old is not None:
            changed = (batch.configurations[-8:] != old.configurations).any(-1)
            assert sampler.diagnostics["replica_slots_changed_local"] == int(changed.sum())
            assert sampler.diagnostics["chains_changed_local"] == int(changed.any(-1).sum())
        after = state.sampler_rng.get_state()
        reference_rng = torch.Generator(device="cuda").set_state(rng)
        ref, _ = sampler.sample_tuples(
            space, model, n_tuples=32, generator=reference_rng, state=old
        )
        assert torch.equal(batch.configurations, ref.configurations)
        torch.testing.assert_close(batch.log_measure, ref.log_measure, rtol=1e-13, atol=1e-13)
        assert torch.equal(after, reference_rng.get_state())
        return batch

    first = compare()
    values = first.log_measure.clone()
    with torch.no_grad():
        next(model.parameters()).mul_(2)
        next(model.buffers()).add_(0.4)
    compare()
    assert graph.captures == 1 and graph.replays > 1
    report = state.memory_report()
    assert report is not None and report["sampler_graph"] == graph.report()
    assert 0 < graph.reserved_growth <= graph.budget
    assert torch.equal(first.log_measure, values)
    model.states[0] = Head(-0.8)
    compare()
    assert graph.captures == 2
    model.cuda_graph_safe = False
    state.plan_memory(h)
    assert state._row_graph is None


class Orbital(nn.Module):
    real_amplitudes = True

    def __init__(self, i, device, zeros):
        super().__init__()
        self.layer = nn.Linear(4, 1, device=device, dtype=torch.float64)
        self.zeros = zeros

    def amplitude(self, x, *, log_scale=0.0):
        a = (self.layer(x.double())[:, 0] - log_scale).exp()
        return a.masked_fill(x[:, 0] == 3, 0) if self.zeros else a

    def forward(self, x):
        return self.amplitude(x).log()


@pytest.mark.distributed
def test_born_step_preserves_retries_and_accepted_nulls(distributed_device):
    from nqs_torch._dispatch import use_triton_born_step

    n, k, sites = 19, 5, 37
    device = distributed_device
    x = torch.zeros((n, k, sites), device=device, dtype=torch.int64)
    if not use_triton_born_step(x):
        pytest.skip("requires Volta or Ada with Triton")
    from nqs_torch._kernels.triton.sampler.metropolis import advance_born

    replica = torch.arange(n, device=device) % k
    row = x.new_ones(n, sites)
    row[0].zero_()
    phi = x.new_ones((n, k, k), dtype=torch.float64)
    trial = 2 * phi
    trial[2, -1, -1] = 0
    lu = phi.new_zeros(n)
    logdet = lu.clone()
    logdet[2:4] = -torch.inf
    new_lu = logdet.clone()
    new_lu[4:7] = lu.new_tensor([torch.nan, torch.inf, -torch.inf])
    peak = phi.new_ones(n)
    peak[7:10] = lu.new_tensor([0, torch.inf, torch.nan])
    legal = x.new_ones(n, dtype=torch.bool)
    legal[9] = False
    u = phi.new_full((n,), 0.5)
    u[10] = 0
    correction = lu.clone()
    correction[10:12] = lu.new_tensor([-701, -2])
    accepted = legal & new_lu.isfinite() & (u.clamp_min(1e-300).log() < new_lu + correction)
    tally = x.new_full((3, n), 3)
    advance_born(x, lu, phi, replica, row, new_lu, trial, logdet, peak, legal, correction, u, tally)
    expected = torch.zeros_like(x)
    expected[accepted, replica[accepted]] = row[accepted]
    assert torch.equal(x, expected)
    assert torch.equal(lu, torch.where(accepted, new_lu, 0))
    assert torch.equal(phi, torch.where(accepted[:, None, None], trial, 1))
    assert torch.equal(tally[0] - 3, accepted.long())
    assert torch.equal(tally[1] - 3, expected.any((1, 2)).long())
    assert (tally[2] != 3).nonzero().flatten().tolist() == [2, 4, 5, 7, 8]


@pytest.mark.distributed
def test_born_trial_matrix_matches_signed_node_checks(distributed_device):
    from nqs_torch._dispatch import use_triton_born_step

    device = distributed_device
    if not use_triton_born_step(torch.empty((1, 2, 5), device=device)):
        pytest.skip("requires Volta or Ada with Triton")
    from nqs_torch._kernels.triton.sampler.metropolis import prepare_born

    n = 37
    generator = torch.Generator(device=device).manual_seed(393)
    for k in (2, 3, 4, 5, 8):
        phi = torch.randn(n, k, k, generator=generator, device=device, dtype=torch.float64)
        rows = torch.randn(k, n, generator=generator, device=device, dtype=torch.float64).T
        selected = torch.arange(n, device=device) % k
        rows[0] = -phi[0, 1]
        rows[1] = phi[1, 0]
        rows[2, 0] = torch.nan
        rows[3, 0] = torch.inf
        rows[4].zero_()
        if k > 2:
            phi[5, (5 + 1) % k] = -phi[5, (5 + 2) % k]
        peak = rows.abs().amax(1)
        expected = phi.clone()
        expected[torch.arange(n, device=device), selected] = torch.where(
            peak.isfinite()[:, None], rows, 0
        )
        det = torch.linalg.slogdet(expected).logabsdet
        for i in range(k):
            for j in range(i):
                for sign in (-1, 1):
                    det[(expected[:, i] == sign * expected[:, j]).all(1)] = -torch.inf
        actual = prepare_born(phi, rows, selected)
        torch.testing.assert_close(actual, (expected, peak, det), atol=0, rtol=0, equal_nan=True)
        with pytest.raises(ValueError, match="one amplitude"):
            prepare_born(phi, rows[:, :-1], selected)


@pytest.mark.distributed
def test_replay_random_born(distributed_device):
    from nqs_torch._kernels.native.cuda.sampler_graph import RowAmplitudeGraph

    device = distributed_device
    if device.type != "cuda":
        pytest.skip("CUDA graph")
    parallel = SampleParallel(dist.group.WORLD)
    space = Space([(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * 4, target=Q(4, 0, 0))
    torch.manual_seed(321)
    for k, zeros in ((2, False), (3, False), (2, True)):
        model = StateCollection([Orbital(i, device, zeros) for i in range(k)])
        model.cuda_graph_safe = True
        rule = UniformExcitationRule(include_doubles=False)
        if k > 2:
            rule = CompositeRule((rule, SpinExchangeRule()), probabilities=(0.8, 0.2))
        sampler = NESMetropolis(
            mode="born",
            replica_order="random",
            guide_jump_prob=0.0,
            rule=rule,
            n_chains=32,
            n_discard=5,
            n_rethermalize=4,
        )
        graph = RowAmplitudeGraph()
        rng = torch.Generator(device=device).manual_seed(401 + parallel.rank)
        prev = None
        bounded = RowAmplitudeGraph(
            budget=1 << 20 if torch.cuda.get_allocator_backend() == "native" else 1
        )
        for cache in (graph, graph, bounded):
            old = rng.get_state()
            batch, st = sampler.sample_tuples(
                space,
                model,
                generator=rng,
                _row_graph=cache,
                n_tuples=32,
                state=prev,
                parallel=parallel,
            )
            info = sampler.diagnostics.copy()
            other = torch.Generator(device=device).set_state(old)
            ref, expected = sampler.sample_tuples(
                space, model, generator=other, n_tuples=32, state=prev, parallel=parallel
            )
            assert info.pop("trajectory_graph") == (cache is graph and not zeros)
            expected_info = sampler.diagnostics.copy()
            assert not expected_info.pop("trajectory_graph")
            assert info == expected_info
            torch.testing.assert_close(batch.configurations, ref.configurations, atol=0, rtol=0)
            torch.testing.assert_close(batch.log_measure, ref.log_measure, atol=1e-12, rtol=1e-12)
            assert st is not None and expected is not None
            assert st.accepted == expected.accepted and st.attempts == expected.attempts
            assert torch.equal(rng.get_state(), other.get_state())
            prev = st
            with torch.no_grad():
                next(model.parameters()).mul_(1.35)
        assert bounded.entry is None and bounded.charged_bytes == 0
        if not zeros:
            assert graph.captures == 1
