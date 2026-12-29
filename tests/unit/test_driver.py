"""Precision policies and rejection of invalid updates before commit."""

from types import SimpleNamespace

import pytest
import torch

from nqs_torch._precision import runtime
from nqs_torch.driver import VMC, ExcitedVMC
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF, StateCollection
from nqs_torch.optimizer.solver import SolveResult
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope
from nqs_torch.sampler import ExactSampler, ExactSum
from nqs_torch.vqs import MCState, MultiState
from tests._fixtures.dense import _TableState
from tests._fixtures.precision import External, fp32_policy


def test_policy_rules_fallback_and_serialization(monkeypatch):
    model = External()
    x = torch.tensor([[0, 1, 0]])
    policy = fp32_policy().with_module("layers.4", forward_dtype="reference")
    assert PrecisionPolicy.from_dict(policy.to_dict()) == policy
    torch.testing.assert_close(evaluate(model, x, precision="mixed"), model(x))
    with pytest.raises(ValueError, match="unknown precision module path"):
        evaluate(model, x, precision=policy.with_module("missing", forward_dtype="reference"))
    with pytest.raises(ValueError, match="conflicting precision for tied parameter"):
        evaluate(model, x, precision=policy.with_module("layers.2", forward_dtype="reference"))
    with pytest.raises(ValueError, match="derivative_dtype"):
        PrecisionPolicy.mixed(derivative_dtype=torch.float16)

    certified = PrecisionPolicy.certified_projection()
    assert PrecisionPolicy.from_dict(certified.to_dict()) == certified
    with pytest.raises(ValueError, match="version"):
        PrecisionPolicy.from_dict({**policy.to_dict(), "version": True})
    with pytest.raises(ValueError, match="certified"):
        PrecisionPolicy.from_dict({**certified.to_dict(), "version": 1})
    with precision_scope(model, certified) as report:
        assert report["effective"] == {} and report["fallback"]
        torch.testing.assert_close(model(x), evaluate(model, x), atol=0, rtol=0)
    with pytest.raises(ValueError, match="certified Slater projection is unavailable"):
        evaluate(model, x, precision=PrecisionPolicy.certified_projection(on_unsupported="error"))

    monkeypatch.setattr(runtime, "use_certified_projection_runtime", lambda device: True)
    groups = ("U1Fermi",)
    basis = [(Q(0, groups=groups), Q(1, groups=groups))] * 100
    for order, dtype, eligible in (
        (48, torch.float64, True),
        (47, torch.float64, False),
        (65, torch.float64, False),
        (48, torch.float32, False),
    ):
        space = Space(basis, sector={0: order})
        nnbf = NNBF(space, hidden_sizes=(128,), dtype=dtype)
        with precision_scope(nnbf, certified) as report:
            if eligible:
                assert report["effective"]["backflow"] == ["certified_projection", "reference"]
            else:
                assert report["effective"] == {} and report["fallback"]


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
