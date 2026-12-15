"""Phase II validation contracts without molecular files or a PySCF dependency."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .test_shifted_target import _system


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools" / "validation"))
    return SimpleNamespace(
        **{
            name: importlib.import_module("_st_" + name)
            for name in ("prior", "tracking", "policy", "paired", "training")
        },
        sp=importlib.import_module("_spectral"),
        joint=importlib.import_module("shifted_joint"),
    )


def test_competing_roots_and_cluster(study):
    t = study.tracking
    q = np.eye(4, dtype=complex)
    y = q[:, [1, 0, 2, 3]] * np.exp(1j * np.arange(4))
    allow = [True] * 4
    assert t.compete(q[:, :1], y, allow).selected == 1
    fixed = t.compete(q[:, :1], y, allow, ordinal=0)
    assert fixed.selected == 0 and fixed.status == "anchor_conflict"
    assert t.compete(q[:, :1], y, allow, uncertainty=[0.5] * 4).selected is None
    mixed = y[:, :2] @ np.array([[1, 2j, 1], [2, 1, 2]])
    a = t.compete(mixed, q, allow)
    assert a.rank == 2 and a.selected is None
    np.testing.assert_allclose(t.principal(mixed, q[:, :2])["cosines"], 1, atol=1e-14)
    h = np.diag([0.0, 0.0, 1.0, 3.0])
    e, _, r, _ = t.ritz(mixed, h @ mixed)
    assert len(e) == 2 and max(abs(e)) + max(r) < 1e-13
    # Missing the first excitation leaves the projected residual exactly zero.
    h = np.diag(np.arange(4))
    e, _, r, _ = t.ritz(q[:, [0, 2, 3]], h @ q[:, [0, 2, 3]])
    assert max(r) == 0 and e[1] == 2


def test_guard_rejects_invalid_evidence(study):
    m = study.policy
    assert m.Guard(1, 1.1, 0.1).interval() is None
    assert m.conditional_bound(1, 0.1, 0.4, 0.3) is None
    assert m.conditional_bound(1, 0.1, 1, 0.5) == pytest.approx(0.9)
    kw = dict(
        accepted=10,
        attempts=0,
        last_change=0,
        consecutive=2,
        identity="consistent",
        energy=1.0,
        sigma_hi=0.01,
        radius=0.01,
        gap=1.0,
    )

    def decision(**overrides):
        return m.decide(0.3, m.Guard(0, 1, 0.05), **(kw | overrides))

    assert 0.3 < decision().omega <= 0.48
    for rejected in (
        dict(attempts=2),
        dict(last_change=8),
        dict(consecutive=1),
        dict(healthy=False),
        dict(identity="suspect"),
    ):
        assert decision(**rejected).omega is None
    assert decision(identity="confirmed_wrong").action == "relocate"


def test_sparse_budget_and_no_sector_materialization(study, monkeypatch):
    p, sp = study.prior, study.sp
    h = sp.problem(
        dict(
            orb=np.zeros(7, dtype=int),
            ne=4,
            core=1.0,
            h=np.diag(np.arange(7.0) ** 2),
            g=np.zeros((7,) * 4),
        ),
        1000,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("full-space path reached")

    for obj, name in (
        (sp, "states"),
        (sp, "spin_matrix"),
        (type(h.index), "iter_chunks"),
        (type(h), "to_scipy_csr"),
    ):
        monkeypatch.setattr(obj, name, forbidden)
    original = type(h.index)._unrank

    def sample_only(self, ranks):
        assert len(ranks) < self.dimension
        return original(self, ranks)

    monkeypatch.setattr(type(h.index), "_unrank", sample_only)
    x = p.seeds(h, np.arange(7.0))
    req = p.TargetRequest(root=1)
    assert p.resolve(h, req, x, p.PriorBudget(memory=32)).status == "memory"
    assert p.resolve(h, req, x, p.PriorBudget(edges=1)).status == "edge_workspace"
    trial = p.resolve(h, req, x, p.PriorBudget())
    assert trial.costs["support"] < h.index.dimension
    assert trial.vectors is not None and trial.history[0]["sigma"][1] < 1e-10
    guide = study.paired.Guide(h.space)
    state = study.joint.MultiState(
        h.space,
        model=study.joint.model(h, 1, 16),
        sampling=study.joint.GuidedMixture(mode="importance", guide=guide),
    )
    with torch.no_grad():
        for stream in ("V", "F"):
            batch = study.paired.draw(guide, 128, 780, 0, 1, stream)
            row = study.paired.rows(h, state, batch, 0.1)
            assert np.isfinite(study.paired.monitor(row, 0.1)["sigma"])


def test_request_and_bra_scatter(study):
    p = study.prior
    for kwargs in (
        {},
        {"root": -1},
        {"omega": 0.1, "root": 0},
        {"window": (2, 1)},
        {"root": 1, "unit": "eV"},
        {"reference": {b"a": 0}},
    ):
        with pytest.raises(ValueError):
            p.TargetRequest(**kwargs)
    assert p.resolve(None, p.TargetRequest(omega=0.12), [], p.PriorBudget()).omega == 0.12
    assert (
        p.resolve(None, p.TargetRequest(root=0), [], p.PriorBudget()).status == "use_ground_state"
    )
    for window in ((0.1, 0.2), (0.2, 2.3)):
        with pytest.raises(p.Exhausted, match="ambiguous_window"):
            p._choose(p.TargetRequest(window=window), np.arange(4), np.eye(4), None)
    assert len(p.closure(bytes([1] * 4), 0, 6)) == 6
    with pytest.raises(p.Exhausted):
        p.closure(bytes([1] * 4), 0, 5)
    out = np.zeros((3, 1), complex)
    p.scatter(out, [0, 1, 0], [2, 2, 1], np.array([1j, -1j, 2j]), np.ones((2, 1)))
    np.testing.assert_allclose(out.ravel(), [0, -2j, 0])


def test_paired_complex_node_and_weights(study):
    m = study.paired
    h, net, state = _system()
    guide = m.Guide(h.space, 0.5)
    batch = m.draw(guide, 256, 44, 2, 5, "B1")
    with torch.no_grad():
        a = m.rows(h, state, batch, 0.2)
        assert (a.f == 0).any() and torch.any(a.a[a.f == 0] != 0)
        net.re[1] += 0.21
        b = m.rows(h, state, batch, 0.2)
        other = m.rows(h, state, m.draw(guide, 256, 44, 2, 5, "B2"), 0.2)
        with pytest.raises(ValueError):
            m.paired(a, other, 1, 2.49)
        result = m.paired(a, b, 0, 2.49)
        assert result["delta"] == pytest.approx(float((b.z / b.d - a.z / a.d).real), abs=1e-13)
        part = m.contributions(a.f.numpy(), a.a.numpy(), b.f.numpy(), b.a.numpy())
        block = part.reshape(16, 16, 6).sum(1)

        def change(t):
            n, d, e, dn, dd, c = t.sum(0)
            return (dn + c - n / d * dd) / e

        expected = np.std([change(np.delete(block, i, 0)) for i in range(16)]) * np.sqrt(15)
        assert m.jackknife(block, 1)[1] == pytest.approx(expected)
        with pytest.raises(ValueError):
            m.monitor(m.rows(h, state, m.compressed(batch)[0], 0.2), 0.2)


def test_attempt_streams_and_rollback(study, tmp_path, monkeypatch):
    h, net, _ = _system()
    m = study.training
    guide = study.paired.Guide(h.space)

    def reject(*args):
        return {"decision": "unresolved"}

    monkeypatch.setattr(m, "paired", reject)
    before = m.fingerprint(net)
    config = dict(attempts=2, B=[64, 128], T_retry=256, V=128, ridge=0.001, stop_sigma=0)
    outcome = m.train_mc(
        h, net, guide, 17, config, ("adaptive", 128, 1, 2), 0.2, 0.01, tmp_path, float("inf")
    )
    assert outcome["accepted"] == 0 and before == m.fingerprint(net)
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert all(len(event["checks"]) == 2 for event in events)
    a, b, c = [m.draw(guide, 128, 17, 0, i, "T").configurations for i in (1, 2, 1)]
    assert torch.equal(a, c) and not torch.equal(a, b)


def test_seal_rejects_tampering_and_missing_runs(study, tmp_path):
    m = study.joint
    manifest = tmp_path / "cfg.json"
    manifest.write_text(json.dumps(dict(tasks=[["case", 1]], seeds=[8], arms=["D1"])))
    path = tmp_path / "0"
    path.mkdir()
    with pytest.raises(FileNotFoundError):
        m.freeze(manifest, tmp_path, tmp_path)
    (path / "trained.json").write_text(
        json.dumps(dict(case="case", k=1, seed=8, arm="D1", manifest=m.digest(manifest)))
    )
    m.freeze(manifest, tmp_path, tmp_path)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="changed input"):
        m.evaluate(manifest, tmp_path, tmp_path)


def test_paired_gap_and_failure_accounting(study):
    m = importlib.import_module("shifted_summary")
    result = dict(qualified=True, energy=-1.0)
    r = dict(
        levels=[dict(qualified=True, energy=-2.0), result],
        exact=result,
        k=1,
        truth=[-2.0, -1.0],
        integrals="a",
        seed=12,
        hit=True,
        F=dict(healthy=True, energies=[-2.0, -1.0], radii=[0.0012, 0.0012], gap_radii=[0.0003]),
    )
    assert m.gap_test(r, r)["hit"]
    independent = m.gap_test(r, dict(r))
    assert not independent["hit"] and independent["radius_mEh"] == pytest.approx(np.sqrt(2) * 1.2)

    def trial(i, arm, hit):
        return dict(
            case="c",
            seed=i,
            k=1,
            arm=arm,
            hit=hit,
            actual_s=2.0,
            charged_s=2.0 if hit else 120.0,
            window=True,
            failure="" if hit else "statistical_or_numeric",
        )

    lines = [
        trial(1, "D1", True),
        trial(2, "D1", False),
        trial(1, "nes", False),
        trial(2, "nes", False),
    ]
    summary, pairs = m.statistics(lines, 120)
    assert summary[0]["capped_mean"] == 61 and summary[1]["median"] is None
    assert (pairs[0]["first_only"], pairs[0]["neither"]) == (1, 1)
    with pytest.raises(ValueError, match="unmatched"):
        m.statistics(lines[:-1], 120)


def test_trial_epoch_restores_model_and_keeps_attempt_cost(study, tmp_path, monkeypatch):
    h, net, _ = _system()
    m = study.training
    guide = study.paired.Guide(h.space)

    class Anchor:
        trusted = dynamic = True
        gap = estimate = 1.0
        guard = study.policy.Guard(0.0, 1.0, 0.05)

        def __call__(self, batch):
            return None

    sigmas = iter([0.02, 0.02, 0.4, 0.4])

    def observation(*args):
        return dict(
            energy=1.0,
            healthy=True,
            energy_radius=0.001,
            sigma=next(sigmas),
            sigma_radius=0.001,
            overlap=0.999,
            overlap_radius=0.001,
        )

    monkeypatch.setattr(m, "monitor", observation)
    monkeypatch.setattr(m, "paired", lambda *args: dict(decision="accept"))
    cfg = dict(attempts=20, B=[128], V=128, ridge=0.1, stop_sigma=0.0001)
    r = m.train_mc(
        h,
        net,
        guide,
        17,
        cfg,
        ("fixed", 128, 1, 1),
        0.3,
        0.001,
        tmp_path,
        float("inf"),
        reference=Anchor(),
        method="D4",
    )
    events = [json.loads(s) for s in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[9]["shift"]["action"] == "trial"
    assert events[10]["omega"] != 0.3 and events[-1]["action"] == "rollback"
    assert events[9]["after"] == events[-1]["restored"] == m.fingerprint(net)
    assert (r["attempts"], r["accepted"], r["shifts"], r["epoch"], r["final_omega"]) == (
        20,
        10,
        1,
        2,
        0.3,
    )
