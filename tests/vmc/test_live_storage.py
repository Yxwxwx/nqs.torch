"""Available workspace counts active storage once across optimizer steps."""

import numpy as np
import pytest
import torch

from nqs_torch import memory
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.sampler import ExactSampler, ExactSum
from nqs_torch.vqs import MCState, MultiState

from ._dense import _DenseOp, _TableState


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
