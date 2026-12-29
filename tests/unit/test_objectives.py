"""Ordered Ritz weights and joint penalties against dense complex vectors."""

from typing import Literal

import numpy as np
import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.models import StateCollection
from nqs_torch.objective import (
    NES,
    JointPenalty,
    wheeler_lambda_c,
    wheeler_weights_from_lambda_c,
)
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch
from nqs_torch.vqs import MultiState
from tests._fixtures.dense import _independent_spin_square, _TableState
from tests._fixtures.excited import Dense, Head, fixture
from tests._fixtures.objectives import _oracle, check


def test_weighted_nes():
    check(torch.device("cpu"), SampleParallel())


def test_ordered_root_contract():
    for bad in [(), (0,), (-1,), (True,), (1j,), (float("nan"),)]:
        with pytest.raises(ValueError):
            NES(root_weights=bad)
    space, h, f = fixture("cpu")

    def run(weights, table=f, op=h):
        state = MultiState(
            space, model=StateCollection([Head(v) for v in table.T]), sampling=ExactSum()
        )
        return NES(root_weights=weights).evaluate(Dense(space, op), state)

    with pytest.raises(ValueError, match="one entry"):
        run((1.0,))
    torch.testing.assert_close(run(None).force, run((1, 1)).force, atol=0, rtol=0)
    weights = (2.0, 0.75)
    a = run(weights)
    transform = h.new_tensor([[2.0, 1j], [-0.3, 0.7]])
    torch.testing.assert_close(run(weights, f @ transform).loss, a.loss)
    shifted = run(weights, op=h + 3 * torch.eye(4, dtype=h.dtype))
    torch.testing.assert_close(shifted.loss, a.loss + 3 * sum(weights))
    torch.testing.assert_close(shifted.force, a.force)
    with pytest.raises(ValueError, match="unresolved"):
        run(weights, op=h * 1e-14)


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
    assert c is not None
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
    modes: list[tuple[Literal["subspace", "diagonal"], Literal["ritz", "projected"] | None]] = [
        ("subspace", None),
        ("subspace", "ritz"),
        ("diagonal", "ritz"),
        ("diagonal", "projected"),
    ]
    for mode, mix in modes:
        ref = JointPenalty(energy_mode=mode, mixing=mix).evaluate(Dense(space, h), exact)
        obj = JointPenalty(energy_mode=mode, mixing=mix, sampling="independent")
        ev = obj.evaluate(Dense(space, h), separate)
        torch.testing.assert_close(ev.loss, ref.loss, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(ev.force, ref.force, atol=1e-10, rtol=1e-10)
        obj.commit()
        if mix:
            assert obj.mixing_matrix is not None
            columns = f @ obj.mixing_matrix
            roots = f.real.new_tensor(ev.diagnostics["ritz_energies"])
            torch.testing.assert_close(
                f.mH @ h @ columns, (f.mH @ columns) * roots, atol=1e-10, rtol=1e-10
            )

    # The symmetric physical H below projects to a real skew matrix under the tilted batch.
    real = torch.float64
    wave = torch.eye(2, dtype=real).repeat(2, 1)

    class RealTable(_TableState):
        real_amplitudes = True

    models = StateCollection([RealTable(space, col) for col in wave.T])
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
