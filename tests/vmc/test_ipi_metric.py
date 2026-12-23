import pytest
import torch

from nqs_torch.optimizer._projected_correction import signed_step
from nqs_torch.optimizer._transport_metric import MetricBudget, SpeedEstimate, path_response


def test_signed_metric_residual_and_path():
    h = torch.tensor([[3.0, 0.1, 0], [0.1, 1.0, 0.2], [0.0, 0.4, 5.0]], dtype=torch.float64)
    v = torch.tensor([1.0, 0.0, 2.0], dtype=h.dtype)
    for phase in (1.0, 1j):
        b = torch.eye(3, dtype=h.dtype) * phase * 2
        s = b.mH @ b
        k = b.mH @ h.to(b.dtype) @ b
        for herm in (True, False):
            r = path_response(s, k, 4 * v.to(b.dtype), hermitian=herm, damping=0)
            reference = signed_step(s, k, hermitian=herm, damping=0)
            torch.testing.assert_close(r.correction, reference.displacement)
            m = (h + h.T) / 2 if herm else h
            exact = torch.linalg.solve(m[1:, 1:] - 3 * torch.eye(2), -v[1:])
            torch.testing.assert_close(r.speed(s), exact.norm())
            directions = b @ torch.stack((r.base, r.velocity), 1)
            torch.testing.assert_close(r.speed_from_columns(directions), r.speed(s))
            assert not r.unresolved and r.defects.max() < 1e-13
            with pytest.raises(ArithmeticError):
                r.speed(s * 0)
    assert path_response(s, s, s[:, 0]).unresolved


def test_offcenter_avoided_crossing_is_not_certified_by_local_probes():
    budget = MetricBudget()

    def diagonal(t):
        return torch.linalg.eigh(
            torch.tensor([[t - 0.25, 1e-4], [1e-4, 0.25 - t]], dtype=torch.float64)
        )

    def response(t, *, pencil=False):
        _, w = diagonal(t)
        h = torch.diag(diagonal(t)[0])
        dh = w.T @ torch.diag(w.new_tensor([1.0, -1.0])) @ w
        s = torch.eye(2, dtype=w.dtype)
        r = path_response(s, h, dh if pencil else dh[:, 0], damping=0)
        speed = float(r.speed(s))
        return SpeedEstimate(
            speed,
            (speed, speed),
            pencil_rate=float(r.pencil_rate) if r.pencil_rate is not None else 0.0,
        )

    def track(q, t):
        w = diagonal(t)[1]
        return w[:, (q @ w).abs().argmax()]

    q = diagonal(0)[1][:, 0]
    full = track(q, 1.0)
    fine = track(track(q, 0.5), 1.0)
    assert (full @ fine) ** 2 > 1 - 1e-14
    assert not budget.veto(1.0, *(response(t) for t in (0, 0.5, 1.0)))
    assert (fine @ diagonal(1.0)[1][:, 0]) ** 2 < 1e-20
    peak = response(0.25)
    assert peak.fit == pytest.approx(5000.0)
    assert budget.veto(1.0, peak)
    left = response(0.0, pencil=True)
    assert budget.veto(1.0, left)
    assert 0 < budget.propose(1.0, left) < 0.25
    assert budget.propose(1.0, peak) == pytest.approx(2e-5)
    assert budget.veto(1.0, SpeedEstimate(0.0, (0.0, 0.0), True))


def test_trust_real_coordinates_and_repeated_nodes():
    from tools.validation.ipi_phase6.ipi_trust import residual_trial

    # At a node H psi is nonzero. Duplicating that row preserves both
    # the action and the gauge when each copy has half weight.
    b = torch.tensor([[1, 1j, 0], [0, 1, 1], [0, 0, 0]], dtype=torch.complex128)
    h = b.new_tensor([[2, 1, 0], [1, 4, 0], [0, 0, 6]]) @ b
    trial = residual_trial(b, h, torch.ones(3, dtype=torch.float64), radius=0.1)
    assert trial.rank == 1
    assert float(trial.size) == pytest.approx(0.1)
    assert float(trial.predicted) == pytest.approx(0.8)
    torch.testing.assert_close(b @ trial.target, b.new_tensor([1, -0.1, 0]))
    idx = [0, 1, 1, 2]
    weight = torch.tensor([1, 0.5, 0.5, 1], dtype=torch.float64)
    other = residual_trial(b[idx] * 1j, h[idx] * 1j, weight, radius=0.1)
    torch.testing.assert_close(other.target, trial.target)
    exact = residual_trial(b, h, torch.ones(3, dtype=torch.float64), radius=1)
    assert exact.predicted < 1e-12 and exact.shift == 0
    assert residual_trial(b[idx], h[idx], weight, radius=0).size == 0
    with pytest.raises(ArithmeticError):
        residual_trial(b[idx], h[idx], weight * 0)


@torch.no_grad()
def test_conditional_metric_uses_disjoint_panels_and_preserves_cursor():
    from tools.validation.ipi_phase6.bath_path import PolePanel, Trial, _metric_cursor
    from tools.validation.ipi_phase6.bath_response import BathResponse
    from tools.validation.ipi_phase6.systems import pyrazine

    b = BathResponse(pyrazine(4, 4), 1, poles=4, depth=2, relaxed=True, enriched=True)
    t = Trial.__new__(Trial)
    t.b, t.probe, t.count = b, PolePanel(b), 512
    t.cursor, t.seed = 37, 8137
    t.mat = torch.eye(b.width, dtype=torch.double)[:, [0, 1, 2, len(b.protected)]]
    old = (0.0, b.energy, t.mat[:, 0].expand(b.levels, -1))
    key = _metric_cursor(0, 0)
    assert (
        len(
            {
                (_metric_cursor(i, j) + k) % 2**32
                for i in range(2)
                for j in range(3)
                for k in range(1, 5)
            }
            | set(range(1, 25))
        )
        == 48
    )

    def draw(cursor):
        gen = torch.Generator().manual_seed(t.seed + 1000003 * (cursor + 1))
        return b.law.draw(512, gen)

    assert not torch.equal(draw(0), draw(key))
    with pytest.raises(ValueError):
        t.metric(old, 1 << 32)
    estimate = t.metric(old, key)
    assert t.cursor == 37 and not estimate.unresolved
    assert 0 < estimate.upper < float("inf") and len(estimate.holdout) == 3
    assert t.metric(old, key) == estimate and t.cursor == 37


def test_forward_pencil_bound_uses_signs_and_remaining_path():
    s = torch.eye(3, dtype=torch.float64)
    k = torch.diag(s.new_tensor([0.0, -2.0, 1.0]))
    # Both gaps grow in the positive path direction.
    v = torch.diag(s.new_tensor([0.0, -12.0, 10.0]))
    for hermitian in (False, True):
        forward = path_response(s, k, v, hermitian=hermitian)
        backward = path_response(s, k, -v, hermitian=hermitian)
        assert forward.pencil_rate is not None and float(forward.pencil_rate) == 0
        assert backward.pencil_rate is not None and float(backward.pencil_rate) == pytest.approx(
            10.0
        )
    budget = MetricBudget()
    estimate = SpeedEstimate(0.5, (0.5, 0.5), pencil_rate=10.0)
    assert budget.veto(0.08, estimate)
    assert not budget.veto(0.08, estimate, remaining=0.04)
    assert budget.veto(0.3, estimate, remaining=0.0)
    with pytest.raises(ValueError):
        budget.veto(0.3, estimate, remaining=0.5)
