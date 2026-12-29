"""Joint overlap penalties compared to normalized vectors in the physical Hilbert space."""

from typing import Literal

import pytest
import torch
import torch.distributed as dist

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import StateCollection
from nqs_torch.objective import (
    AdaptiveAlpha,
    JointPenalty,
)
from nqs_torch.optimizer import SR, MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture
from nqs_torch.vqs import MultiState
from tests._fixtures.excited import Dense, Head, fixture
from tests._fixtures.objectives import _oracle


@pytest.mark.distributed
def test_joint_distributed(distributed_device):
    _oracle(distributed_device, SampleParallel(dist.group.WORLD))


def _engine(obj, sample, prec=None):
    space, h, f = fixture("cpu")
    family = StateCollection([Head(v) for v in f.T])
    state = MultiState(space, model=family, sampling=sample, n_samples=24, seed=21)
    return ExcitedVMC(
        Dense(space, h),
        state=state,
        objective=obj,
        optimizer=torch.optim.SGD(family.parameters(), lr=0.001),
        preconditioner=prec,
    )


def test_joint_updates():
    for sampling in ("common", "independent"):
        for sides in ("one", "both"):
            for exact in (True, False):
                for solver in (SR, MinSR):
                    policy = (
                        ExactSum()
                        if exact
                        else GuidedMixture(
                            guide_strength=0.0, mode="metropolis", n_chains=4, n_discard=2
                        )
                    )
                    obj = JointPenalty(sampling=sampling, sides=sides, alpha=lambda step: 1 + step)
                    engine = _engine(obj, policy, solver(diag_shift=0.03))
                    params = tuple(engine.state.model.parameters())
                    old = [p.detach().clone() for p in params]
                    engine.step(diagnostics=False)
                    assert all(not torch.equal(a, b) for a, b in zip(old, params, strict=True))
                    assert engine.step().diagnostics["alpha"][0][1] == 2
                    if not exact:
                        assert engine.state.sampler_state is not None
                        assert len(engine.state.sampler_state.configurations) == (
                            4 if sampling == "common" else 8
                        )


class SpinRamp:
    def __call__(self, step):
        return 0.1 * (step + 1)

    def checkpoint_config(self):
        return {"increment": 0.1}


def test_joint_checkpoint_and_rollback(tmp_path, monkeypatch):
    space, h, f = fixture("cpu")

    def create(sides: Literal["one", "both"] = "both"):
        obj = JointPenalty(
            alpha=AdaptiveAlpha(alpha_init=1.5),
            beta=SpinRamp(),
            spin_operator=Dense(space, h @ h),
            mixing="ritz",
            sides=sides,
        )
        return _engine(obj, ExactSum())

    engine = create()
    first = engine.step()
    assert first.diagnostics["alpha"][0][1] == 1.5
    assert engine.objective.mixing_matrix is not None
    basis = f @ engine.objective.mixing_matrix
    q = basis / basis.norm(dim=0)
    torch.testing.assert_close(q.mH @ q, torch.eye(2, dtype=f.dtype))
    torch.testing.assert_close(
        (q.mH @ h @ q).real, torch.diag(h.real.new_tensor(first.diagnostics["ritz_energies"]))
    )
    saved = engine.objective.state_dict()
    assert saved["ema"] is not None
    energy, std, alpha = saved["ema"]
    for invalid in (
        {"ema": (energy, None, alpha)},
        {"ema": (energy * 1j, std, alpha)},
        {"mix": torch.eye(3)},
        {"mix": torch.eye(2, dtype=torch.int64)},
    ):
        with pytest.raises(ValueError):
            engine.objective.load_state_dict({**saved, **invalid})
        assert engine.objective.mixing_matrix is saved["mix"]
    path = tmp_path / "joint.chk"
    save_checkpoint(engine, path, fingerprint="joint")
    replay = create()
    load_checkpoint(replay, path, fingerprint="joint")
    with pytest.raises(ValueError):
        load_checkpoint(create("one"), path, fingerprint="joint")

    def fail():
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(engine.optimizer, "step", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            engine.step()
    assert engine.objective.state_dict()["step"] == engine.iteration == 1
    assert replay.step().diagnostics["beta"] == engine.step().diagnostics["beta"] == 0.2
    torch.testing.assert_close(replay.objective.state_dict(), engine.objective.state_dict())
    torch.testing.assert_close(replay.state.model.state_dict(), engine.state.model.state_dict())


def test_joint_adaptation_and_restart(tmp_path):
    ctrl = AdaptiveAlpha()
    state = None
    for i, expected in enumerate([4.0, 4.2, 4.39]):
        energy = torch.tensor([0.0, 1.0 if i == 0 else 2.0], dtype=torch.float64)
        state = ctrl.update(energy, energy.new_tensor([0.1, 10.0]), state)
        assert state[-1][0, 1].item() == pytest.approx(expected)

    def create():
        return _engine(
            JointPenalty(sampling="independent", alpha=AdaptiveAlpha()),
            GuidedMixture(mode="metropolis", guide_strength=0.0, n_chains=4, n_discard=1),
        )

    engine = create()
    for _ in range(7):
        engine.step()
    path = tmp_path / "chains.chk"
    save_checkpoint(engine, path, fingerprint="chains")
    replay = create()
    load_checkpoint(replay, path, fingerprint="chains")
    for _ in range(13):
        engine.step()
        replay.step()
    assert replay.iteration == engine.iteration == 20
    torch.testing.assert_close(replay.objective.state_dict(), engine.objective.state_dict())
    torch.testing.assert_close(replay.state.model.state_dict(), engine.state.model.state_dict())
    assert replay.state.sampler_state is not None and engine.state.sampler_state is not None
    torch.testing.assert_close(
        replay.state.sampler_state.configurations, engine.state.sampler_state.configurations
    )
    torch.testing.assert_close(
        replay.state.sampler_rng.get_state(), engine.state.sampler_rng.get_state()
    )


def test_joint_node_fallback():
    obj = JointPenalty(sampling="independent")
    policy = GuidedMixture(mode="metropolis", guide_strength=0.0, n_chains=16, n_discard=1)
    engine = _engine(obj, policy)
    assert isinstance(engine.state.model, StateCollection)
    left, right = engine.state.model.states
    assert isinstance(left, Head) and isinstance(right, Head)
    with torch.no_grad():
        left.table[:2].zero_()
        right.table[2:].zero_()
    with pytest.warns(RuntimeWarning, match="resampling"):
        record = engine.step()
    assert record.diagnostics["node_fallback"]
    assert record.diagnostics["sampling"] == "common"
    assert policy.guide_strength == 0.0


@pytest.mark.distributed
def test_real_joint_shared_updates(distributed_device):
    from nqs_torch.models import SharedBackboneStates

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    space, h, _ = fixture(device)
    h = h.real.contiguous()
    generator = torch.Generator().manual_seed(7)
    table = torch.randn(4, 3, dtype=h.dtype, generator=generator).to(device) * 0.3

    class Shared(torch.nn.Module):
        real_amplitudes = True

        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Parameter(h.new_zeros((4, 1)))
            self.heads = torch.nn.Parameter(table.clone())

        def forward(self, x):
            return (self.trunk + self.heads)[x[:, 0]]

    for sampling in ("common", "independent"):
        for sides in ("one", "both"):
            for exact in (True, False):
                outputs = []
                for solver in (SR, MinSR):
                    op = Dense(space, h)
                    shared = Shared()
                    model = SharedBackboneStates(shared, n_states=3)
                    obj = JointPenalty(sampling=sampling, sides=sides, alpha=1.7)
                    policy = (
                        ExactSum()
                        if exact
                        else GuidedMixture(
                            mode="metropolis", guide_strength=0.0, n_chains=4, n_discard=2
                        )
                    )
                    state = MultiState(
                        space,
                        model=model,
                        sampling=policy,
                        seed=23,
                        n_samples=24,
                        parallel=parallel,
                    )
                    if exact:
                        f = (shared.trunk + shared.heads).exp()
                        u = f / f.norm(dim=0)
                        value = torch.trace(u.T @ h @ u)
                        lower = u.detach() if sides == "one" else u
                        value = value + 1.7 * torch.triu(lower.T @ u, 1).square().sum()
                        ref = torch.cat(
                            [
                                g.flatten()
                                for g in torch.autograd.grad(value, tuple(model.parameters()))
                            ]
                        )
                        ev = obj.evaluate(op, state, need_tangent=True)
                        torch.testing.assert_close(ev.force, ref, atol=1e-10, rtol=1e-10)
                        assert ev.tangent is not None
                        x = ev.tangent.design_matrix()
                        torch.testing.assert_close(
                            ev.tangent.matvec(ref),
                            parallel.sum_(x.T @ (x @ ref)),
                            atol=1e-10,
                            rtol=1e-10,
                        )
                    engine = ExcitedVMC(
                        op,
                        state=state,
                        objective=obj,
                        optimizer=torch.optim.SGD(model.parameters(), lr=0.002),
                        preconditioner=solver(diag_shift=0.1),
                    )
                    engine.step()
                    assert not torch.equal(shared.heads, table)
                    assert shared.trunk.norm() > 0
                    outputs.append(model.state_dict())
                torch.testing.assert_close(outputs[0], outputs[1], atol=1e-10, rtol=1e-10)
