"""A positive row law must recover nodal forces as well as off-node energies."""

from dataclasses import replace

import pytest
import torch

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.models import KramersPairedStates
from nqs_torch.sampler import PairPilot, PositivePairMetropolis, TupleBatch
from nqs_torch.vqs import MultiState

from .test_pair_budgets import _check_warmup_streams, _loop, _sampler
from .test_paired_nes import _objective, _Probe, _problem


def test_raw_node_force_and_poor_guide_integrate_the_same_operator():
    H, model, _, _ = _problem(0.0)
    x = torch.eye(4, dtype=torch.int64).reshape(2, 2, 4)
    h = torch.kron(torch.tensor([[0.0, 0.25], [0.25, 1.0]], dtype=torch.complex128), torch.eye(2))

    def dense(theta):
        y = torch.cat([torch.eye(2, dtype=h.dtype), theta * torch.eye(2, dtype=h.dtype)])
        return torch.linalg.solve(y.mH @ y, y.mH @ h @ y).trace().real / 2

    u = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    reference = torch.autograd.grad(dense(u), u)[0].item()
    assert reference == pytest.approx(float((dense(1.0e-6) - dense(-1.0e-6)) / 2.0e-6), abs=1.0e-11)
    for policy in (
        PositivePairMetropolis(row_offset=1.0e-8),
        PositivePairMetropolis(pilot=PairPilot(samples=0, epsilon=100.0)),
        PositivePairMetropolis(pilot=PairPilot(samples=32)),
    ):
        state = MultiState(H.space, model=model, sampling=policy, n_samples=12)
        guide = state.draw_tuple_batch().positive
        assert guide is not None
        with torch.no_grad():
            q = guide.log_density(state.model(x[:, 0]))
            assert q.isfinite().all()
            torch.testing.assert_close(q, guide.log_density(state.model(x[:, 1])))
        batch = TupleBatch(
            x,
            q,
            weights=q.softmax(0),
            positive=guide,
            guide_identity=guide.identity,
            model_revision=state.model.version_signature(),
        )
        state.set_fixed_batch(batch)
        v = _objective().evaluate(H, state, need_tangent=True)
        assert v.loss.item() == pytest.approx(0.0, abs=1.0e-14)
        assert v.force.item() == pytest.approx(reference, abs=1.0e-12)
        assert v.tangent is not None and v.target is not None
        A = v.tangent.design_matrix()
        assert (A.T @ A).item() == pytest.approx(1.0, abs=1.0e-12)
        assert (A.T @ v.target).item() == pytest.approx(reference, abs=1.0e-12)
        state.set_fixed_batch(replace(batch, log_measure=q + 1))
        with pytest.raises(ValueError, match="stale"):
            _objective().evaluate(H, state)
    logs = KramersPairedStates(H.space, _Probe(0.0), forward_returns="log")
    invalid = MultiState(
        H.space, model=logs, sampling=PositivePairMetropolis(row_offset=0.01), n_samples=4
    )
    with pytest.raises(ValueError, match="raw amplitude"):
        _objective().evaluate(H, invalid)


def test_frozen_conditional_guide_shared_by_audit_groups_and_replayed(tmp_path):
    def policy():
        return PositivePairMetropolis(pilot=PairPilot(samples=35), n_chains=8, n_discard=4)

    with pytest.raises(ValueError, match="either"):
        PositivePairMetropolis(pilot=PairPilot(), row_offset=0.01)
    _check_warmup_streams(_loop(policy()), 1 << 29)
    driver = _loop(policy())
    driver.step()
    path = tmp_path / "positive.h5"
    save_checkpoint(driver, path, fingerprint="pilot")
    clone = _loop(policy())
    load_checkpoint(clone, path, fingerprint="pilot")
    for loop in (driver, clone):
        loop.step()
    for a, b in zip(driver.state.model.parameters(), clone.state.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1.0e-12, rtol=1.0e-11)
    for loop in (driver, _loop(_sampler())):
        with pytest.raises(ValueError, match="exclude Tyler"):
            loop.audit_kramers(seed=21, sampling=policy(), fit_multiplier=1)
        out = loop.audit_kramers(
            seed=1234,
            sampling=policy(),
            groups=4,
            n_chains=24,
            n_discard=4,
            sweeps=4,
            retain_observations=True,
        )
        assert out.complete and out.observations
        assert out.diagnostics["n_fit_tuples"] == 0
        guide = out.observations[0].batch.positive
        assert guide is not None and guide.factor is not None
        for group in out.observations:
            assert group.batch.positive is guide and group.log_t is None
        # Independent slots may coincide. A volume sampler would forbid this event.
        x = torch.cat([g.batch.configurations for g in out.observations])
        assert (x[:, 0] == x[:, 2]).all(1).any()
        # A repeated slot is another integral sample, but only one inclusion.
        distinct = x.flatten(0, 1).unique(dim=0)
        inclusion = (x[:, :, None] == distinct).all(-1).any(1).double().mean(0)
        assert out.diagnostics["marginal_max_inclusion"] == pytest.approx(float(inclusion.max()))
        assert torch.isfinite(out.covariance).all()

    cluster = driver.audit_kramers(
        seed=231,
        groups=3,
        n_chains=16,
        sweeps=2,
        n_discard=3,
        batch_groups=True,
        degeneracy_gap_tol=1.0e3,
        cluster_replicates=8,
    )
    assert not cluster.complete and cluster.standard_errors.isnan().all()
    report = cluster.diagnostics["cluster_bootstrap"]
    assert isinstance(report, dict) and report["valid"] == 8
    assert report["members"] == [[0, 1]] and max(report["max_angle_rad_quantiles"][0]) < 1.0e-6
