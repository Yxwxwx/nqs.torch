"""Born marginals, proposal support and motion of replica chains."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from nqs_torch.checkpoint import load_tuple_configurations, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import (
    GuidedMixture,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
    born_log_marginal_bound,
)
from nqs_torch.sampler.rules import IndependentRule
from nqs_torch.vqs import MultiState

from ._dense import _DenseOp, _TableState


def test_fixed_measure_checks_density_and_stale_state():
    space = Space([[Q(groups=())] * 4])
    values = torch.tensor([[2, 0], [1j, 0], [0, -3], [0, 4j]], dtype=torch.complex128)
    family = StateCollection([_TableState(space, col.real, col.imag) for col in values.T])
    rows = torch.arange(4)[:, None]
    sampler = GuidedMixture(
        guide=space.constrained_proposal,
        guide_strength=0.2,
        fixed_component_log_scales=[0.0, np.log(2.0)],
        component_weights=[0.25, 0.75],
    )
    mass = values.abs().square() @ torch.tensor([0.25, 0.75 / 4], dtype=torch.float64) + 0.2 / 4
    torch.testing.assert_close(sampler.fixed_log_measure(space, family, rows), mass.log())
    with pytest.raises(ValueError, match="fixed_component_log_scales"):
        GuidedMixture().fixed_log_measure(space, family, rows)
    guide = sampler.guide
    sampler.guide = Space([[Q(groups=())] * 4]).constrained_proposal
    with pytest.raises(ValueError, match="stale"):
        sampler.sample_measure(
            space, family, n_samples=0, generator=torch.Generator().manual_seed(82)
        )
    sampler.guide = guide
    with torch.no_grad():
        next(family.parameters()).add_(0.1)
    with pytest.raises(ValueError, match="stale"):
        sampler.fixed_log_measure(space, family, rows)


def test_born_row_bounds_match_ordered_minors_and_keep_small_marginals():
    rows = torch.arange(5)[:, None]
    values = torch.tensor([[1, 1j], [2, 3], [-1, 1], [0, 2], [0, 0]], dtype=torch.complex128)

    def model(x):
        return values[x[:, 0]].log() + x.new_tensor([1000, -1000])

    i, j = torch.meshgrid(rows[:, 0], rows[:, 0], indexing="ij")
    mass = torch.linalg.det(values[torch.stack((i, j), -1)]).abs().square().sum(1)
    probability = mass / mass.sum()
    full = born_log_marginal_bound(model, rows, chunk_size=2)
    torch.testing.assert_close(full.exp(), probability)
    assert torch.isneginf(full[-1])
    # Repetitions affect the count of visits, not the Gram sum.
    ids = torch.tensor([[1, 0], [2, 1], [1, 0]])
    partial = born_log_marginal_bound(model, rows[ids], chunk_size=1)
    assert (partial.exp() >= probability[ids] - 1e-12).all()
    distinct = born_log_marginal_bound(model, rows[:3])
    torch.testing.assert_close(partial, distinct[ids])

    logs = torch.tensor([[0, -torch.inf], [-torch.inf, 0], [-1000, -1000]], dtype=torch.float64)
    tiny = born_log_marginal_bound(lambda x: logs[x[:, 0]], rows[:3])
    assert float(tiny[2]) == pytest.approx(-2000.0)
    single = born_log_marginal_bound(lambda x: logs[x[:, 0], 0], rows[[2, 0, 2]])
    torch.testing.assert_close(single, logs[[2, 0, 2], 0] * 2)
    with pytest.raises(ValueError, match="rank"):
        born_log_marginal_bound(lambda x: torch.ones(len(x), 2), rows)
    with pytest.raises(ValueError, match="tuple size"):
        born_log_marginal_bound(model, rows[:3].reshape(1, 3, 1))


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


def test_replica_motion_ignores_single_observations_and_zero_weights():
    rows = torch.tensor([[[0], [1]], [[2], [3]], [[0], [1]], [[0], [2]]])
    batch = TupleBatch(rows, torch.zeros(4, dtype=torch.float64))
    # Chain 7 moves only at the second position, 9 swaps two rows,
    # 13 has no repeat and the final observation has zero weight.
    ordered = TupleBatch(
        rows[torch.tensor([0, 1, 3, 1, 2, 1])].clone(),
        batch.log_measure.new_zeros(6),
        chain_ids=torch.tensor([7, 9, 7, 9, 13, 7]),
        weights=torch.tensor([1, 1, 1, 1, 1, 0]),
    )
    ordered.configurations[3] = rows[1].flip(0)
    motion = ordered.local_support_counts()
    assert motion["n_replica_slots_with_multiple_draws_local"] == 4
    assert motion["n_static_replica_slots_local"] == 1

    empty = replace(ordered, weights=torch.zeros(6)).local_support_counts()
    assert not any(empty.values())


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
    assert graph is not None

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
    assert torch.equal(first.log_measure, values)
    model.states[0] = Head(-0.8)
    compare()
    assert graph.captures == 2
    model.cuda_graph_safe = False
    state.plan_memory(h)
    assert state._row_graph is None
