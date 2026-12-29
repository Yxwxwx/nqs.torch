"""Live storage and bounded solver workspaces."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nqs_torch import memory
from nqs_torch.hilbert import Q, Space
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR
from nqs_torch.sampler import (
    ExactSampler,
    ExactSum,
    MeasureBatch,
    TupleBatch,
)
from nqs_torch.vqs import MCState, MultiState
from tests._fixtures import required
from tests._fixtures.dense import _DenseOp, _TableState


@pytest.mark.parametrize("multi", [False, True])
def test_live_optimizer_and_gradient_storage(monkeypatch, multi):
    space = Space([[Q(groups=())] * 4])
    op = _DenseOp(space, np.eye(4))
    head = _TableState(space, [1.0, 2.0, 3.0, 4.0])
    net = StateCollection([head, _TableState(space, [4.0, 3.0, 2.0, 1.0])]) if multi else head
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for p in net.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    # The live gradient occupies a small view into an already-accounted backing buffer.
    pool = torch.ones(128, dtype=head.re.dtype)
    head.register_buffer("pool", pool)
    head.re.grad = pool[:4]
    live = pool.nbytes + sum(p.nbytes for p in net.parameters())
    if multi:
        live += head.re.nbytes
    for state in opt.state.values():
        live += sum(t.nbytes for t in state.values() if isinstance(t, torch.Tensor))
    # Histories may share existing storage and retain a larger buffer via small views.
    history = torch.zeros(256, dtype=pool.dtype)
    opt.state[head.re]["history"] = [(history[:4], {"previous": history[4:8]})]
    opt.state[head.re]["alias"] = pool[:1]
    live += history.nbytes
    free = 8 << 20
    monkeypatch.setattr(memory, "available_memory", lambda *_: free)
    for cap in (free * 2, free // 2):
        policy = memory.MemoryPolicy(cap)
        if multi:
            plan = MultiState(
                space, model=net, sampling=ExactSum(), memory=policy
            ).prepare_memory_plan(op, optimizer=opt)
        else:
            state = MCState(net, ExactSampler(space), n_samples=4, memory=policy)
            state._plan_memory(op, optimizer=opt)
            plan = state._memory_plan
        assert plan is not None
        assert plan["effective_budget_bytes"] == min(cap, free + live)
        model_bytes = sum(p.nbytes for p in net.parameters()) + pool.nbytes
        extra = live - model_bytes - (head.re.nbytes if multi else 0)
        assert plan["optimizer_bytes"] == extra
        if multi:
            # The independent rollback copy must still own the aliased optimizer buffer.
            assert plan["snapshot_bytes"] == model_bytes + 2 * head.re.nbytes + extra + pool.nbytes


def test_external_sampler_and_fixed_batch_workspace():
    from nqs_torch.objective import JointPenalty

    space = Space([[Q(groups=())] * 4])
    model = StateCollection([_TableState(space, [1.0] * 4), _TableState(space, [1.0, 2, 3, 4])])
    op = _DenseOp(space, np.diag([0.0, -1.0, 2.0, 3.0]))
    pairs = torch.combinations(torch.arange(4))
    bank = pairs[:, :, None].repeat(64, 1, 1)
    weights = (pairs[:, 1] - pairs[:, 0]).double().square()
    batch = TupleBatch(bank[:6], weights.log(), weights=weights)

    class External:
        mode = "born"

        def sample_tuples(self, space, family, *, n_tuples, **kwargs):
            assert n_tuples == 6
            return batch, None

        def sample_measure(self, space, family, **kwargs):
            return MeasureBatch(bank[:6, 0], weights.log()), None

    state = MultiState(
        space, model=model, sampling=External(), n_samples=6, memory=MemoryPolicy(1 << 24)
    )
    objective = NES(born_estimator="marginal")
    for real, rows in [(False, 48), (True, 24)]:
        for column in model.states:
            assert isinstance(column, _TableState)
            column.real_amplitudes = real
        plan = state.plan_memory(op, objective=objective, preconditioner=MinSR(), need_tangent=True)
        assert plan is not None
        assert plan["physical_eval_rows_local"] == 12 and plan["design_rows_local"] == rows
        assert plan["solver_extra_bytes"] == 24 * rows**2
        ev = objective.evaluate(op, state, need_tangent=True)
        assert ev.tangent is not None
        assert ev.tangent.design_matrix().shape[0] == rows
    physical = state.plan_memory(op, objective=JointPenalty())
    assert physical is not None
    assert physical["physical_eval_rows_local"] == 6
    state.set_fixed_batch(batch)
    frozen = state.prepare_memory_plan(op, n_samples=1, objective=objective)
    assert frozen is not None
    assert frozen["physical_eval_rows_local"] == 12
    assert frozen["resident_bytes"] - plan["resident_bytes"] == bank.nbytes + 2 * weights.nbytes
    state.set_fixed_batch(MeasureBatch(bank[:5, 0], weights[:5], weights=weights[:5]))
    fixed = state.plan_memory(op, objective=JointPenalty())
    assert fixed is not None
    assert fixed["physical_eval_rows_local"] == 5
    assert fixed["resident_bytes"] - plan["resident_bytes"] == bank.nbytes + weights.nbytes


def test_inherited_solver_workspace_and_dense_limit():
    class Direct(SR):
        pass

    class Dual(MinSR):
        pass

    class Iterative(MatrixFreeSR):
        pass

    space = Space([[Q(groups=())] * 4])
    model = StateCollection([_TableState(space, range(4)), _TableState(space, range(1, 5))])
    for column in model.states:
        assert isinstance(column, _TableState)
        column.real_amplitudes = True
    op = _DenseOp(space, np.eye(4))
    state = MultiState(
        space, model=model, sampling=ExactSum(), chunk_size=4, memory=MemoryPolicy(1 << 20)
    )

    def plan(solver):
        return required(
            state.plan_memory(op, objective=NES(), preconditioner=solver, need_tangent=True)
        )

    dense = plan(Direct())
    assert dense["solver_extra_bytes"] == 24 * 8**2
    assert plan(Direct(solver="lsmr"))["solver_extra_bytes"] == 8 * (18 * 8 + 6 * 8)
    grouped = plan(Direct(layer_groups=((0,), (1,))))
    assert grouped["solver_extra_bytes"] == 64 * 16 + 8 * 8 * 4 + 24 * 4**2
    assert plan(Dual())["solver_extra_bytes"] == 24 * 8**2
    assert plan(Iterative())["estimated_design_bytes"] == 0
    state.memory = MemoryPolicy(budget_bytes=dense["planned_peak_bytes"] - 1)
    with pytest.raises(MemoryError, match="Direct design construction"):
        plan(Direct())
    assert plan(Dual())["minsr_bounded_planning"]
