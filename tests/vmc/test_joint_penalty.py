"""Joint overlap penalties compared to normalized vectors in the physical Hilbert space."""

import numpy as np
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
    wheeler_lambda_c,
    wheeler_weights_from_lambda_c,
)
from nqs_torch.optimizer import SR, MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch
from nqs_torch.vqs import MultiState

from .test_weighted_nes import Dense, Head, fixture


def _oracle(device, parallel):
    space, h, f = fixture(device)
    f[1, 0] = 0
    spin = h @ h
    ids = torch.arange(4, device=device)
    for sides, subspace in (("one", False), ("both", False), ("both", True)):
        family = StateCollection([Head(v) for v in f.T])
        table = family.amplitude(ids[:, None])
        frozen = f[:, 0] / f[:, 0].norm()

        def reference(t):
            u = t / t.norm(dim=0)
            lower = frozen if sides == "one" else u[:, 0]
            ov = torch.vdot(lower, u[:, 1]).abs().square()
            if subspace:
                q = torch.linalg.qr(t).Q
                energy = torch.trace(q.mH @ h @ q).real
            else:
                energy = (u.mH @ h @ u).diagonal().real @ h.real.new_tensor([1.7, 0.6])
            return energy + 2.3 * ov + 0.2 * torch.trace(u.mH @ spin @ u).real

        value = reference(table)
        force = torch.cat(
            [g.flatten() for g in torch.autograd.grad(value, tuple(family.parameters()))]
        )
        delta = h[:, :2]
        fd = (reference(f + 1e-6 * delta) - reference(f - 1e-6 * delta)) / 2e-6
        direction = torch.view_as_real(delta.T).flatten()
        torch.testing.assert_close(force @ direction, fd, atol=1e-7, rtol=1e-7)
        obj = JointPenalty(
            energy_weights=None if subspace else [1.7, 0.6],
            alpha=2.3,
            beta=0.2,
            spin_operator=Dense(space, spin),
            energy_mode="subspace" if subspace else "diagonal",
            sides=sides,
        )
        for exact in (True, False):
            state = MultiState(
                space,
                model=family,
                sampling=ExactSum() if exact else GuidedMixture(),
                n_samples=4,
                parallel=parallel,
            )
            if not exact:
                rows = ids[:0] if parallel.rank else ids
                mass = 1.0 + rows.double()
                state.set_fixed_batch(MeasureBatch(rows[:, None], mass.log(), weights=mass))
            ev = obj.evaluate(Dense(space, h), state, need_tangent=True)
            torch.testing.assert_close(ev.loss, value, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(ev.force, force, atol=1e-10, rtol=1e-10)
            x = ev.tangent.design_matrix()
            torch.testing.assert_close(
                parallel.sum_(x.T @ ev.target), force, atol=1e-10, rtol=1e-10
            )


def test_joint_penalty():
    _oracle("cpu", SampleParallel())
    # Deliberately tilted physical measure to distinguish finite-batch conventions.
    space, h, f = fixture("cpu")
    family = StateCollection([Head(v) for v in f.T])
    state = MultiState(space, model=family, sampling=GuidedMixture(), n_samples=4)
    ids = torch.arange(4)[:, None]
    mass = ids + 1.0
    mass = mass.double()
    state.set_fixed_batch(
        MeasureBatch(ids, torch.zeros(4, dtype=torch.float64), weights=mass[:, 0])
    )
    gram = f.mH @ (mass * f)
    action = f.mH @ (mass * (h @ f))
    for hermitian in (False, True):
        obj = JointPenalty(alpha=0.0, energy_mode="subspace", subspace_hermitian=hermitian)
        ev = obj.evaluate(Dense(space, h), state)
        a = (action + action.mH) / 2 if hermitian else action
        source = (h @ f - f @ torch.linalg.solve(gram, a)) @ torch.linalg.inv(gram)
        source -= f * ((mass * f.conj() * source).sum(0) / gram.diagonal())
        value = 2 * (family.amplitude(ids).conj() * mass * source).sum().real
        ref = torch.cat(
            [g.flatten() for g in torch.autograd.grad(value, tuple(family.parameters()))]
        )
        torch.testing.assert_close(ev.force, ref, atol=1e-10, rtol=1e-10)
    obj = JointPenalty(mixing="projected")
    ev = obj.evaluate(Dense(space, h), state)
    obj.commit()
    obj.validate_state_dict(obj.state_dict(), n_states=2, iteration=1)
    c = obj.mixing_matrix
    roots = f.real.new_tensor(ev.diagnostics["ritz_energies"]) + 1j * f.real.new_tensor(
        ev.diagnostics["projected_energies_imag"]
    )
    torch.testing.assert_close(action @ c, (gram @ c) * roots, atol=1e-10, rtol=1e-10)

    class BornQuadrature(GuidedMixture):
        def sample_measure(self, space, target, **kw):
            p = f[:, target.column].abs().square()
            return MeasureBatch(ids, p.log(), weights=p), None

    separate = MultiState(
        space, model=family, sampling=BornQuadrature(guide_strength=0.0), n_samples=4
    )
    exact = MultiState(space, model=family, sampling=ExactSum())
    for mode, mix in (
        ("subspace", None),
        ("subspace", "ritz"),
        ("diagonal", "ritz"),
        ("diagonal", "projected"),
    ):
        options = dict(energy_mode=mode, mixing=mix)
        ref = JointPenalty(**options).evaluate(Dense(space, h), exact)
        obj = JointPenalty(**options, sampling="independent")
        ev = obj.evaluate(Dense(space, h), separate)
        torch.testing.assert_close(ev.loss, ref.loss, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(ev.force, ref.force, atol=1e-10, rtol=1e-10)
        obj.commit()
        if mix:
            columns = f @ obj.mixing_matrix
            roots = f.real.new_tensor(ev.diagnostics["ritz_energies"])
            torch.testing.assert_close(
                f.mH @ h @ columns, (f.mH @ columns) * roots, atol=1e-10, rtol=1e-10
            )

    # The symmetric physical H below projects to a real skew matrix under the tilted batch.
    from .test_excited_states import _TableState

    real = torch.float64
    wave = torch.eye(2, dtype=real).repeat(2, 1)
    heads = [_TableState(space, col) for col in wave.T]
    for head in heads:
        head.real_amplitudes = True
    models = StateCollection(heads)
    skew = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=real)
    a = torch.zeros(4, 4, dtype=real)
    a[:2, 2:] = skew
    a[2:, :2] = skew.T
    op = Dense(space, a)
    sampled = MultiState(space, model=models, sampling=GuidedMixture(), n_samples=4)
    sampled.set_fixed_batch(
        MeasureBatch(ids, torch.zeros(4, dtype=real), weights=a.new_tensor([3.0, 3.0, 1.0, 1.0]))
    )
    with pytest.raises(ValueError, match="complex projected eigenvectors"):
        JointPenalty(mixing="projected").evaluate(op, sampled)
    ref = JointPenalty().evaluate(op, sampled)
    keep = JointPenalty(mixing="projected", complex_mixing="keep")
    with pytest.warns(RuntimeWarning, match="keeping the current basis"):
        ev = keep.evaluate(op, sampled, diagnostics=False)
    assert not ev.diagnostics["mixing_applied"]
    assert ev.diagnostics["mixing_skip_reason"] == "complex_projected_eigenvectors"
    torch.testing.assert_close(ev.force, ref.force)
    keep.commit()
    torch.testing.assert_close(keep.mixing_matrix, torch.eye(2, dtype=real))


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

    def create(sides="both"):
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
    basis = f @ engine.objective.mixing_matrix
    q = basis / basis.norm(dim=0)
    torch.testing.assert_close(q.mH @ q, torch.eye(2, dtype=f.dtype))
    torch.testing.assert_close(
        (q.mH @ h @ q).real, torch.diag(h.real.new_tensor(first.diagnostics["ritz_energies"]))
    )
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


def test_wheeler():
    e = [-1.0, 0.0, 1.0]
    assert wheeler_lambda_c(e, [3, 2, 1]) == 6.0
    w = wheeler_weights_from_lambda_c(e, 1.3)
    assert sum(w) == pytest.approx(1.0)
    assert wheeler_lambda_c(e, w) == pytest.approx(1.3)
    with pytest.raises(ValueError):
        wheeler_lambda_c(e, [1, 1, 1])


def test_joint_spin():
    from nqs_torch import HamiltonianDriver
    from nqs_torch.estimator import SpinSquaredOperator

    from .test_excited_states import _independent_spin_square, _TableState

    for ms2 in (0, 2):
        builder = HamiltonianDriver()
        builder.set_symmetry_groups("U1Fermi", "U1")
        builder.initialize_system(3, target=builder.Q(2, ms2))
        h = builder.get_qc_hamiltonian(h1e=np.eye(3), g2e=np.zeros((3,) * 4))
        space = h.space
        x = space.index.unrank(torch.arange(space.index.dimension))
        s2 = torch.tensor(_independent_spin_square(x, 3))
        _, eig = torch.linalg.eigh(s2)
        raw = [eig[:, 0], eig[:, -1], eig[:, 0] + 0.4 * eig[:, -1]]
        family = StateCollection([_TableState(space, col) for col in raw])
        state = MultiState(space, model=family, sampling=ExactSum())
        obj = JointPenalty(alpha=0.0, beta=0.6, spin_operator=SpinSquaredOperator(space))
        ev = obj.evaluate(h, state)
        f = torch.stack(tuple(family.parameters()), dim=1)
        u = f / f.norm(dim=0)
        expected = torch.diagonal(u.T @ s2 @ u)
        assert ev.diagnostics["spin_squared"] == pytest.approx(expected.tolist(), abs=1e-12)
        assert expected[0].item() == pytest.approx(0.0 if ms2 == 0 else 2.0, abs=1e-12)
        assert expected[1].item() == pytest.approx(2.0, abs=1e-12)
        force = torch.cat(torch.autograd.grad(0.6 * expected.sum(), tuple(family.parameters())))
        torch.testing.assert_close(ev.force, force, atol=1e-10, rtol=1e-10)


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
    with torch.no_grad():
        engine.state.model.states[0].table[:2].zero_()
        engine.state.model.states[1].table[2:].zero_()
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
                    model = SharedBackboneStates(Shared(), n_states=3)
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
                        f = (model.module.trunk + model.module.heads).exp()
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
                    assert not torch.equal(model.module.heads, table)
                    assert model.module.trunk.norm() > 0
                    outputs.append(model.state_dict())
                torch.testing.assert_close(outputs[0], outputs[1], atol=1e-10, rtol=1e-10)
