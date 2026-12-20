"""Constrained physical motion, paired acceptance and segment persistence."""

from dataclasses import replace

import pytest
import torch

from nqs_torch.driver import IPIPolicy
from nqs_torch.driver._ipi_paired import PairedTransport, assess
from nqs_torch.driver._ipi_path import _shell_mixing
from nqs_torch.driver._ipi_trial import physical_frame
from nqs_torch.gradient._ipi import IPILinearSystem, real_rows
from nqs_torch.gradient._ipi_guard import GuardDesign
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.optimizer._ipi_lift import guarded_lift
from nqs_torch.sampler import MeasureBatch

from .test_block_shifted import C, R, _system
from .test_ipi_transport import _branch, _equation


def test_lift_kkt_and_signed_kernel():
    rng = torch.Generator().manual_seed(505)
    t = torch.randn(6, 13, generator=rng, dtype=R)
    t[-1] = t[0]
    j = torch.randn(18, 13, generator=rng, dtype=R)
    u, s, vh = torch.linalg.svd(t, full_matrices=False)
    s, u, v = s[:5], u[:, :5], vh[:5].T
    mu = t.norm() * 0.03 / len(t) ** 0.5
    c = s[:, None] * v.T
    a = torch.linalg.solve(j.T @ j + mu.square() * torch.eye(13, dtype=R), c.T)
    oracle = a @ torch.linalg.inv(c @ a)
    direct = guarded_lift(v, s, j, mu, {})
    torch.testing.assert_close(direct, oracle, atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(guarded_lift(v, s, torch.eye(13, dtype=R), mu, {}), v / s)
    signs = t.new_tensor([-2.0, -1.0, 0.5, 1.0, 3.0])
    b = (u * signs) @ c
    r = u @ torch.ones_like(s)
    step = IPISolver(lift="ket", guard_ridge_rel=0.03).solve(
        IPILinearSystem(t, b, r, True, guard=j)
    )
    assert step.diagnostics["negative_curvatures"] >= 2
    assert step.diagnostics["guard_constraint"] < 1e-10
    torch.testing.assert_close(
        step.direction,
        oracle @ torch.linalg.pinv(torch.diag(signs)) @ torch.ones_like(s),
        atol=1e-10,
        rtol=1e-9,
    )
    zero = IPISolver(lift="ket").solve(IPILinearSystem(0 * t, b, r, True, guard=j))
    assert zero.diagnostics["status"] == "zero_tangent" and not torch.count_nonzero(zero.direction)


def test_complex_guard_on_unseen_kets_and_degenerate_rotations():
    rng = torch.Generator().manual_seed(506)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=C)

    x = rand(8, 2)
    h = torch.linalg.qr(rand(8, 8)).Q
    h = (h * h.real.new_tensor([-2, -1, -1, 0, 0, 0, 2, 3])) @ h.mH
    jac = rand(8, 2, 23)
    w = h.real.new_tensor([1.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0])

    def direction(h, x, jac):
        eq = _equation(h, x, jac, w)
        assert eq.whitening is not None and eq.vertical is not None
        d = jac.movedim(-1, 0) @ eq.whitening - (x @ eq.whitening) @ eq.vertical
        sys = replace(eq, guard=real_rows(d.movedim(0, -1)))
        return IPISolver(lift="ket", guard_ridge_rel=0.03).solve(sys).direction

    ref = direction(h, x, jac)
    u = torch.linalg.qr(rand(2, 2)).Q
    actual = direction(h + 7 * torch.eye(8, dtype=C), x @ u, torch.einsum("ijp,jk->ikp", jac, u))
    torch.testing.assert_close(actual, ref, atol=1e-9, rtol=1e-8)


def test_cached_and_matrix_free_normals_include_cross_terms():
    for dtype in (R, C):
        h, state = _system(dtype)
        idx = torch.tensor([4, 2, 1, 2])
        state.set_fixed_batch(MeasureBatch(idx[:, None], idx.double()))
        eq = BlockIPI().evaluate(h, state).ipi
        assert eq is not None and callable(eq.guard)
        for limit in (None, 1):
            g = eq.guard(limit, None)
            assert isinstance(g, GuardDesign)
            j = g.direct()
            assert j is not None
            assert g.stats["center_kets"] == 3
            assert g.stats["guard_kets"] == (6 if limit is None else 4)
            v = torch.arange(j.shape[1] * 3, dtype=R).reshape(-1, 3)
            torch.testing.assert_close(g.normal(v), j.T @ (j @ v), atol=1e-10, rtol=1e-10)
            if limit is None:
                direct = IPISolver(lift="ket").solve(eq)
                g.direct = lambda: None
                it = IPISolver(lift="ket").solve(replace(eq, guard=g))
                torch.testing.assert_close(it.direction, direct.direction, rtol=1e-7, atol=1e-9)


def test_nonzero_shell_mixing_and_unresolved_guard():
    v = torch.tensor([[0.0, 1.0], [3.0, -4.0]], dtype=R)
    u = torch.eye(2, dtype=R)
    z = torch.tensor([[1.0], [2.0]], dtype=R)
    slopes = torch.tensor([-1.0, 2.0], dtype=R)
    a = _shell_mixing(v, u, slopes, [0], z)
    torch.testing.assert_close(a, torch.tensor([[0.0], [7.0 / 3]], dtype=R))
    with pytest.raises(ValueError, match="slope boundary"):
        _shell_mixing(v, u, 0 * slopes, [0], z)


def test_pooled_ritz_rotation_and_unseen_bridge():
    x = torch.tensor([[1.0, 1.0j], [1.0j, 1.0], [0.0, 0.0]], dtype=C)
    h = torch.diag(x.new_tensor([-3.0, -2.0, 1.0]))
    frames = [physical_frame(x * (i + 1), h @ x * (i + 1), 10.0) for i in range(8)]
    crosses = [f.normalized.mH @ f.normalized for f in frames]
    for seen in (True, False):
        info, z = assess(frames, [1.0] * 8, crosses, seen)
        assert ("phase_unresolved" in info["flags"]) != seen
        y = torch.cat([f.x for f in frames]) @ z / 8**0.5
        torch.testing.assert_close(y.mH @ y, torch.eye(2, dtype=C))
        torch.testing.assert_close(torch.tensor(info["energies"]), torch.tensor([7.0, 8.0]))
        torch.testing.assert_close(
            torch.cat([f.hx for f in frames]) @ z / 8**0.5, y * x.new_tensor([-3.0, -2.0])
        )


def _runner(support):
    return support.driver(
        support.sampling(5, first=2, capacity=3), seed=14, width=4, sets=1, lift="ket"
    )


def test_nonzero_checkpoint_crosses_segment(tmp_path):
    a = _branch()
    kwargs: dict = dict(
        path=a.path, target=a.target, policy=IPIPolicy(segments=16, acceptance="paired")
    )
    events = []

    def collect(row, net):
        events.append((row["event"], row["attempt"], row.get("outcome"), row["coordinate"]))

    target = _runner(a).transport(**kwargs, callback=collect, max_attempts=18)
    expected = events.copy()
    events.clear()
    opts: dict = dict(**kwargs, checkpoint=tmp_path / "progress.chk", callback=collect)
    first = _runner(a).transport(**opts, max_attempts=4)
    assert first.accepted > 0 and first.status == "paused"
    with pytest.raises(ValueError, match="fingerprint"):
        _runner(a).transport(**{**opts, "policy": IPIPolicy(segments=16)}, resume=True)
    replay = _runner(a).transport(**opts, resume=True, max_attempts=14)
    assert expected == events
    assert replay.coordinate == target.coordinate and replay.coordinate >= 0.125
    for p, q in zip(replay.model.parameters(), target.model.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_zero_hits_and_final_segment_cannot_force_progress(monkeypatch):
    a = _branch()
    d = _runner(a)
    initial = [p.clone() for p in d.state.model.parameters()]

    def reject(self):
        self.p["attempts"] += 1
        self.p["segment"]["tries"] += 1
        with torch.no_grad():
            next(self.model.parameters()).add_(1e-7)

    monkeypatch.setattr(PairedTransport, "step", reject)
    result = d.transport(
        path=a.path, target=a.target, policy=IPIPolicy(segments=1, acceptance="paired")
    )
    assert result.coordinate == result.accepted == 0
    assert result.reason == "transport_unresolved" and result.attempts == 4 * 128
    for p, q in zip(initial, result.model.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
