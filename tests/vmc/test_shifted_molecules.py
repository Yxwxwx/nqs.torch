"""Checks on the blind study without optional molecular dependencies."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import MinSR

from .test_shifted_target import _system


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools" / "validation"))
    return importlib.import_module("shifted_molecules")


def test_projected_spin_and_action(study):
    sp = importlib.import_module("_spectral")
    h = sp.problem(
        dict(
            orb=np.zeros(3, dtype=int),
            ne=2,
            core=3.0,
            h=np.array([[-2.0, 0.25, 0], [0.25, 0.1, 0.5], [0, 0.5, 1.0]]),
            g=np.zeros((3,) * 4),
        ),
        10,
    )
    x = sp.states(h)
    s = sp.spin_matrix(h, x)
    basis = sp.singlets(s, (x[:, 2] == 0).numpy())
    dense = h.to_scipy_csr().toarray()
    np.testing.assert_allclose(sp.apply_columns(h, x, basis), dense @ basis, atol=1e-14)
    p, y = sp.projected(h, x, basis, 1, 1, 5)
    assert p["external_matvecs"] == 2 and p["dimension"] == 5
    np.testing.assert_allclose(s @ y, 0, atol=1e-12)
    np.testing.assert_allclose(y.T @ dense @ y, np.diag(p["levels"][:2]), atol=1e-12)
    assert sp.projected(h, x, basis, 3, 1, 5)[0]["unavailable"]


def test_no_training_label_access(study, tmp_path, monkeypatch):
    sp = importlib.import_module("_spectral")
    root = tmp_path / "inputs"
    root.mkdir()
    np.savez(
        root / "integrals.npz",
        orb=np.zeros(3, dtype=int),
        ne=2,
        core=0.0,
        h=np.diag([-1.0, 0.25, 0.5]),
        g=np.zeros((3,) * 4),
    )
    case = {"roots": [1]}
    sp.save(
        root / "prepared.json",
        dict(case=case, manifest="test", integrals=sp.digest(root / "integrals.npz")),
    )
    np.savez(root / "priors.npz")
    rr = dict(omega=-1.2, gap=0.8, seconds=0.0)
    sp.save(
        root / "proposed.json",
        dict(
            prepared=sp.digest(root / "prepared.json"),
            manifest="test",
            vectors=sp.digest(root / "priors.npz"),
            priors={"1": {"rr": rr, "extend": rr}},
            setup_s=0.0,
        ),
    )
    config = dict(
        methods=["rr", "bt", "extend_bt"],
        primary=[],
        cases={"n": case},
        seeds=[73],
        max_dimension=10,
        budget_s=120,
        steps=2,
        snapshot=1,
        width=8,
        ridge=0.001,
        lr=0.1,
        st_factor=0.09,
        draws=64,
    )
    monkeypatch.setitem(sys.modules, "_molecular_score", None)
    values = []
    for repetition in range(2):
        out = tmp_path / str(repetition)
        run = out / "k1-73"
        if repetition:
            (out.parent / "reference.json").write_text("not a label")
        study.train(root, run, config, "test", "n", 1, 73)
        row = json.loads((run / "bt.json").read_text())
        assert row["error"] is None
        with np.load(run / "bt.npz") as data:
            values.append((np.array(row["stages"][0]["trace"])[:, :3], data["s0_i2"]))
        if not repetition:
            study.freeze(root, out, config, "test", "n")
        else:
            (run / "bt.npz").write_bytes(b"changed vector")
            with pytest.raises(ValueError, match="columns changed"):
                study.freeze(root, out, config, "test", "n")
    for a, b in zip(*values, strict=True):
        np.testing.assert_array_equal(a, b)


def test_rejected_probe_rolls_back(study, monkeypatch):
    steps = importlib.import_module("_shifted_steps")
    h, m, s = _system(False)
    obj = study.ObservedShift(ShiftedTarget(-0.5))
    opt = study.MonotoneSGD(h, s, obj, 0.05, adaptive=True)
    driver = ExcitedVMC(h, state=s, objective=obj, preconditioner=MinSR(), optimizer=opt)
    params = [p.clone() for p in m.parameters()]
    gen = s.sampler_rng.get_state()

    def reject(*args, **kwargs):
        torch.rand(1, generator=s.sampler_rng)
        return SimpleNamespace(loss=float(obj.initial) + 1)

    monkeypatch.setattr(steps, "estimate_shifted_target", reject)
    with pytest.raises(ArithmeticError, match="12 halvings"):
        driver.step()
    assert len(opt.history[0]) == 13 and driver.iteration == 0
    assert opt.param_groups[0]["lr"] == 0.05
    assert torch.equal(s.sampler_rng.get_state(), gen)
    for p, b in zip(m.parameters(), params, strict=True):
        assert torch.equal(p, b) and p.grad is None


def test_explicit_refinement(study):
    from nqs_torch.optimizer import QGT

    x = torch.tensor(
        [
            [-3761.451764142931, -803.6736752022855],
            [-3677.7158320914596, -5658.108282140271],
            [5202.845910422507, 1363.715350029826],
            [2236.321685811884, 5098.066607312728],
        ],
        dtype=torch.float64,
    )
    y = torch.tensor(
        [1.7616098745136384, -0.7179265803716424, -0.7876182344278679, -0.25606505971412785],
        dtype=torch.float64,
    )
    qgt = QGT.from_design(x, complex_rows=False)
    result = study.RefinedMinSR(1e-3).solve_target(qgt, y, euclidean=True)
    rhs = x.T @ y
    residual = x.T @ (x @ result.direction) + 1e-3 * result.direction - rhs
    assert residual.norm() < 1e-8 * rhs.norm()
    torch.testing.assert_close(
        result.direction,
        torch.linalg.solve(x.T @ x + 0.001 * torch.eye(2, dtype=x.dtype), rhs),
        rtol=1e-7,
        atol=1e-12,
    )


def test_guarded_window_and_negative_identity(study):
    score = importlib.import_module("_molecular_score")
    omega, distance = study.guarded_window(
        dict(levels=[0.0, 1.0, 1.02], gap=1.0, residual_norms=[0.0, 0.01]), 1
    )
    assert omega == pytest.approx(0.98) and distance == pytest.approx(0.02)
    e = np.array([0.0, 1.0, 1.0001, 2.0])
    ref = (e, np.eye(4), np.diag(e), np.zeros((4, 4)), {})
    wrong = score.level_metrics(ref, np.eye(4)[2], 1)
    assert wrong["sigma_mEh"] == 0 and abs(wrong["delta_mEh"]) < 1.6 and not wrong["hit"]
    e[2] = e[1]
    assert score.level_metrics((e, np.eye(4), np.diag(e), *ref[3:]), np.eye(4)[2], 1)["hit"]


def test_vertical_energy_gates(study):
    costs = importlib.import_module("shifted_costs")
    ground = dict(hit=True, delta_mEh=0.1)
    target = dict(hit=True, delta_mEh=-1.55)
    assert not costs.gap_ok(target, ground)
    assert not costs.gap_ok(dict(hit=True, delta_mEh=0.1, mc_delta=1.59, radius=0.3), ground)
    assert not costs.gap_ok(target, dict(ground, hit=False))
    assert costs.interval(20, 20) == pytest.approx([0.831566529, 1])


def test_action_does_not_read_reference(study):
    sp = importlib.import_module("_spectral")
    h = sp.problem(
        dict(
            orb=np.zeros(3, dtype=int),
            ne=2,
            core=0.0,
            h=np.diag([-1.0, 0.0, 1.0]),
            g=np.zeros((3,) * 4),
        ),
        10,
    )
    x = sp.states(h)
    head = study.model(h, 11, 8)
    target = head.amplitude(x).detach().real.numpy().ravel()
    result = study.fit_prior(head, x, target, action=(h, -1.0, 0.1))
    assert result["action_ratios"] == pytest.approx([0.0], abs=1e-10)
