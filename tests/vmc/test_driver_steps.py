"""Update safety and observation scheduling for variational drivers."""

from types import SimpleNamespace

import pytest
import torch

from nqs_torch.driver import VMC, ExcitedVMC
from nqs_torch.driver._loop import run_steps
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.optimizer.solver import SolveResult
from nqs_torch.sampler import ExactSampler, ExactSum
from nqs_torch.vqs import MCState, MultiState

from ._dense import _TableState


def test_fp64_vmc_rejects_invalid_direction_before_step():
    space = Space([[Q(), Q()]])

    class LogValues(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.slope = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))

        def forward(self, x):
            return self.slope * x[:, 0]

    model = LogValues()
    state = MCState(model, ExactSampler(space), n_samples=16, seed=58)
    bad = SimpleNamespace(
        direction=lambda *args, **kwargs: SolveResult(
            torch.tensor([torch.nan], dtype=torch.float64), 0.0, 1
        )
    )
    engine = VMC(
        None,
        state=state,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        estimator=lambda h, m, x, *, generator: x[:, 0].double(),
        preconditioner=bad,
    )
    with pytest.raises(FloatingPointError, match="direction"):
        engine.step(diagnostics=False)
    assert engine.iteration == 0 and model.slope.item() == 0.1 and model.slope.grad is None
    engine.preconditioner = None

    def inject_nonfinite(*_):
        model.slope.detach().fill_(torch.inf)

    engine.optimizer.register_step_post_hook(inject_nonfinite)
    with pytest.raises(FloatingPointError, match="nonfinite parameters"):
        engine.step(diagnostics=False)
    assert engine.iteration == 0


def test_excited_update_checks_cast_and_optimizer_before_commit():
    from nqs_torch.gradient import RealParameterLayout
    from nqs_torch.objective import ObjectiveEvaluation

    space = Space([[Q(), Q()]])
    model = StateCollection([_TableState(space, [1, 2])]).float()
    state = MultiState(space, model=model, sampling=ExactSum())
    layout = RealParameterLayout(model)
    (param,) = layout.parameters
    saved = param.detach().clone()
    gradient = torch.full_like(param, 1e80, dtype=torch.float64)

    def evaluate(h, state, *, need_tangent):
        zero = gradient.new_zeros(())
        return ObjectiveEvaluation(zero, zero, zero, gradient, layout)

    opt = torch.optim.Adam(model.parameters())
    engine = ExcitedVMC(
        None, state=state, objective=SimpleNamespace(evaluate=evaluate), optimizer=opt
    )
    calls = []

    def poison(optimizer, args, kwargs):
        calls.append(1)
        optimizer.state[param]["exp_avg"].fill_(torch.nan)

    hook = opt.register_step_post_hook(poison)
    with pytest.raises(FloatingPointError, match="update direction"):
        engine.step()
    assert not calls
    gradient.fill_(1.0)
    with pytest.raises(FloatingPointError, match="optimizer state 'exp_avg'"):
        engine.step()
    assert calls == [1] and engine.iteration == 0 and not opt.state
    assert param.grad is None and torch.equal(param, saved)
    hook.remove()
    result = engine.run(2)
    assert result is not None and result.iteration == 2 and result.stage_seconds


def test_vmc_reports_only_observed_steps():
    calls = []
    records = []

    def step(*, diagnostics):
        driver.iteration += 1
        calls.append(diagnostics)
        return driver.iteration

    driver = SimpleNamespace(iteration=0, state=SimpleNamespace(), step=step)
    assert run_steps(driver, 3, None, 1) == 3
    assert calls == [False, False, True]
    calls.clear()
    run_steps(driver, 4, callback=records.append, log_every=2)
    assert calls == [False, True, False, True] and records == [5, 7]
    calls.clear()
    run_steps(driver, 2, None, 1, log=())
    assert calls == [False, True]
