"""Stationarity, sample support and matched residual coordinates for Block ST."""

from dataclasses import replace
from typing import Literal

import pytest
import torch

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective._block_shifted import BlockShiftedTarget, _trace
from nqs_torch.optimizer import MatrixFreeSR, MinSR
from nqs_torch.sampler import MeasureBatch
from tools.validation._st_block import objective, paired_change, physical_defect

from .test_block_shifted import C, R, _check, _solve, _system


def _target(metric: Literal["shifted", "physical"] = "shifted"):
    return BlockShiftedTarget(0.27, metric, force_estimator="horizontal_zv")


def test_horizontal_force_and_normal_equations():
    for dtype in (R, C):
        for m in (1, 2, 3):
            h, s = _system(dtype, m=m)
            theta = torch.cat([p.detach() for p in s.model.parameters()]).requires_grad_()
            a = 0.27 * torch.eye(6, dtype=R) - h._mat

            def values(v):
                table = v.reshape(m, -1, 6)
                u = torch.complex(table[:, 0], table[:, 1]) if dtype == C else table[:, 0]
                return u.T, a @ u.T

            x, y = values(theta)
            loss = torch.linalg.solve(y.mH @ y, y.mH @ x).trace().real
            force = torch.autograd.grad(loss, theta)[0]
            full = _target().evaluate(h, s)
            _check(full.force, force)
            _check(full.loss, loss.detach())
            ids = torch.tensor([1, 0, 3, 1, 2, 5])
            counts = torch.tensor([2, 3, 1, 1, 4, 2])
            log_q = torch.linspace(-1, 1, len(ids), dtype=R)
            s.set_fixed_batch(MeasureBatch(ids[:, None], log_q, counts=counts))
            w = (counts * (-log_q).exp()).sqrt()[:, None]
            x, y = [v[ids] * w for v in values(theta)]
            k = torch.linalg.inv(y.mH @ y)
            gy = 2 * (x - y @ (k @ (y.mH @ x))) @ k
            expected = torch.autograd.grad(y, theta, gy.detach())[0]
            ev = _target().evaluate(h, s, need_tangent=True)
            _check(ev.force, expected)
            physical = _target("physical").evaluate(h, s, need_tangent=True)
            _check(physical.force, expected)
            assert physical.tangent is not None and ev.tangent is not None and ev.target is not None
            assert physical.tangent.general_rhs and physical.target is None
            assert ev.diagnostics["positive_support"] == 5
            assert not ev.tangent.general_rhs
            t = ev.tangent.design_matrix()
            _check(t.T @ ev.target, expected)
            mat = t.T @ t + 0.2 * torch.eye(t.shape[1], dtype=R)
            d = torch.linalg.solve(mat, expected)
            legacy = replace(ev, target=None, tangent=replace(ev.tangent, general_rhs=True))
            for solver, e in [
                (MinSR(diag_shift=0.2), ev),
                (MinSR(diag_shift=0.2), legacy),
                (MatrixFreeSR(diag_shift=0.2, tolerance=1e-11), ev),
            ]:
                r = _solve(solver, e)
                _check(r.direction, d)
                assert (mat @ r.direction - expected).norm() <= 1e-8 * expected.norm()
            u = expected / expected.norm()

            def step(t):
                return tuple(v[ids] * w for v in values(theta + t * u))

            eps = 1e-5

            def diff(t):
                return paired_change((x, y), step(t))[1]

            def slope(t):
                return (diff(t) - diff(-t)) / (2 * t)

            _check((4 * slope(eps / 2) - slope(eps)) / 3, expected.norm(), 1e-8)


def test_invariant_blocks_and_alignment():
    gen = torch.Generator().manual_seed(888)
    for dtype in (R, C):

        def draw(n, m):
            return torch.randn(n, m, dtype=dtype, generator=gen)

        u = torch.linalg.qr(draw(10, 10)).Q
        spectrum = torch.tensor([-2.0, -1.0, -1.0, 0.2, 0.5, 0.9, 1.0, 2.0, 4.0, 7.0], dtype=R)
        a = (u * spectrum) @ u.mH
        for ids in ([0, 1, 2], [5, 8, 9]):
            x = u[:, ids] @ draw(3, 3)
            y = a @ x
            w = torch.linspace(0.1, 2, 10, dtype=R)[:, None]
            _, pair, _, metric, _, e = _trace(w * x, w * y, None, horizontal=True)
            assert e is not None
            assert e.norm() < 1e-10 * (w * x @ metric.z).norm()
            assert pair.norm() < 1e-10
            mapping, ls, skew, res = physical_defect(w * x, w * y)
            assert (y - x @ mapping).norm() < 1e-10 and ls.norm() < 1e-20
            _check(ls + skew, res)
        x = draw(10, 3)
        y = a @ x
        v = draw(10, 3)
        new = (v, a @ v)
        raw, delta, _ = paired_change((x, y), new)
        _check(raw, delta)
        _check(delta, -paired_change(new, (x, y))[1])
        r = draw(3, 3)
        z = draw(3, 3)
        old = tuple(w * p for p in (x, y))
        trial = tuple(w * p for p in new)
        _check(
            paired_change(old, trial)[1],
            paired_change(tuple(t @ r for t in old), tuple(t @ z for t in trial))[1],
        )
        pair = _trace(old[0], old[1], None, horizontal=True)[1]
        _check(pair, objective(old[0], old[1], horizontal=True).cotangent)
        with pytest.raises(ArithmeticError, match="alignment_unresolved"):
            paired_change((u[:, :3], u[:, :3]), (u[:, 3:6], u[:, 3:6]))


def test_horizontal_refines_the_original_parameter_equation(monkeypatch):
    h, state = _system(R)
    evaluation = _target().evaluate(h, state, need_tangent=True)
    assert evaluation.tangent is not None
    t = evaluation.tangent.design_matrix()
    mat = t.T @ t + 0.2 * torch.eye(t.shape[1], dtype=R)
    force = evaluation.force
    solve = MinSR.solve_target

    def inaccurate_lift(*args, **kwargs):
        result = solve(*args, **kwargs)
        return replace(result, direction=result.direction * 1.001)

    monkeypatch.setattr(MinSR, "solve_target", inaccurate_lift)
    result = _solve(MinSR(diag_shift=0.2), evaluation)
    assert result.residual_check_reason == "target_refinement:woodbury"
    assert (mat @ result.direction - force).norm() <= 1e-8 * force.norm()
    _check(result.direction, torch.linalg.solve(mat, force))


def test_saturation_rollback_and_restart(tmp_path, monkeypatch):
    h, s = _system(C)

    def driver(obj):
        return ExcitedVMC(
            h,
            state=s,
            objective=obj,
            optimizer=torch.optim.SGD(s.model.parameters(), lr=0.001),
            preconditioner=MinSR(diag_shift=0.2),
        )

    engine = driver(_target())
    s.set_fixed_batch(MeasureBatch(torch.tensor([[1], [1], [2]]), torch.ones(3, dtype=R)))
    start = [p.detach().clone() for p in s.model.parameters()]
    with pytest.raises(ValueError, match="support_saturated"):
        engine.step()
    assert engine.iteration == 0
    assert all(torch.equal(p, t) for p, t in zip(s.model.parameters(), start, strict=True))
    s.set_fixed_batch(None)
    engine.step()
    path = tmp_path / "zv.chk"
    save_checkpoint(engine, path, fingerprint="v1")
    engine.step()
    expected = [p.detach().clone() for p in s.model.parameters()]
    load_checkpoint(engine, path, fingerprint="v1")
    engine.step()
    assert all(torch.equal(p, t) for p, t in zip(s.model.parameters(), expected, strict=True))
    old = driver(BlockShiftedTarget(0.27))
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(old, path, fingerprint="v1")
    original = BlockShiftedTarget.checkpoint_metadata

    def previous(obj):
        data = original(obj)
        data.pop("force_estimator")
        return data

    legacy = tmp_path / "legacy.chk"
    with monkeypatch.context() as ctx:
        ctx.setattr(BlockShiftedTarget, "checkpoint_metadata", previous)
        save_checkpoint(old, legacy, fingerprint="v1")
    load_checkpoint(old, legacy, fingerprint="v1")
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(engine, legacy, fingerprint="v1")
