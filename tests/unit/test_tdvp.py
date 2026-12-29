"""Time-dependent operator identity and derivative cache invalidation."""

import pytest
import torch

from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, operators, solvers
from nqs_torch.vqs import FullSumState
from tests._fixtures.tdvp import (
    LogStateVector,
    _build_single_spin_op,
)


def test_time_dependent_operator_distinguishes_reused_addresses(monkeypatch):
    from weakref import ref

    # Emulate immediate allocator reuse without depending on the interpreter's free lists.
    monkeypatch.setattr(operators, "id", lambda op: 5, raising=False)
    schedule = operators.TimeDependentOperator(lambda t: _build_single_spin_op(1.0, 0, t))
    previous = ref(schedule.operator_at(0))
    assert previous() is None
    schedule.operator_at(1)

    fixed = object()  # Non-weak-referenceable operators still need mutation checks.
    constant = operators.TimeDependentOperator(lambda t: fixed)
    assert constant.operator_at(0) is fixed
    with pytest.raises(ValueError, match="revision"):
        constant.operator_at(1)
    constant.reset_tracking()
    assert constant.operator_at(1) is fixed


def test_fsal_uses_endpoint_revision_from_schedule():
    h = _build_single_spin_op(1, 0, 0.1)
    state = FullSumState(h.space, LogStateVector(h.space, torch.tensor([0.6, 0.8])))
    calls = []
    epoch = 0

    def at(t):
        calls.append(t)
        return h

    schedule = operators.TimeDependentOperator(at, revision_fn=lambda op: (epoch, calls[-1]))
    driver = TDVP(
        state=state,
        operator=[operators.QuenchSegment(0.0, 0.1, schedule)],
        integrator=integrators.RK23(dt=0.01, adaptive=False),
        solver=solvers.Spectral(hard_cutoff=1e-12),
    )
    assert driver.step().rhs_evals == 4
    assert len(calls) == 4
    assert driver.step().rhs_evals == 3
    epoch += 1
    assert driver.step().rhs_evals == 4
