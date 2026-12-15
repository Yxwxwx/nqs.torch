"""Independent checks for the validation-only ground, identity and IID paths."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nqs_torch.objective import NES

from .test_shifted_target import _system


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools" / "validation"))
    return SimpleNamespace(
        **{
            name: importlib.import_module("_st_" + name)
            for name in ("active", "prior", "ground", "paired", "strata", "training", "policy")
        },
        sp=importlib.import_module("_spectral"),
        gap=importlib.import_module("shifted_gap"),
    )


def molecular(study):
    h = np.diag(np.arange(4.0))
    h[0, 2] = h[2, 0] = 0.3
    return study.sp.problem(
        dict(h=h, g=np.zeros((4,) * 4), core=1.0, ne=4, orb=np.zeros(4, dtype=int)), 256
    )


def test_one_state_complex_physical_gradient_at_node():
    h, m, s = _system()
    v = m._raw(torch.arange(5)[:, None])
    loss = ((v.conj() @ (h._mat @ v)) / (v.conj() @ v)).real
    grad = torch.cat(torch.autograd.grad(loss, tuple(m.parameters())))
    ev = NES().evaluate(h, s, need_tangent=True)
    torch.testing.assert_close(ev.force, grad)
    assert v[0] == 0 and abs(float(grad[0])) > 1e-5


def test_external_ground_and_budget(study, monkeypatch):
    h = molecular(study)
    dense = h.to_scipy_csr().toarray()

    def forbidden(*a, **kw):
        raise AssertionError("full space path")

    monkeypatch.setattr(type(h.index), "iter_chunks", forbidden)
    monkeypatch.setattr(type(h), "to_scipy_csr", forbidden)
    budget = study.prior.PriorBudget
    solve = study.ground.solve_ground
    assert solve(h, budget(memory=32)).status == "memory"
    assert solve(h, budget(edges=1)).status == "edge_workspace"
    r = solve(h, budget(columns=1))
    proof = study.ground.exact_sparse(h, r.configurations, r.vectors, budget())
    assert proof["sigma"][0] > 0.1 and proof["full_action"]
    assert proof["sigma"] == pytest.approx(r.history[-1]["external_sigma"])
    r = solve(h, budget())
    assert r.history[-1]["levels"][0] == pytest.approx(np.linalg.eigvalsh(dense)[0], abs=1e-10)
    with pytest.raises(ValueError):
        solve(h, budget(), joint_root=0)


def test_open_shell_frame(study):
    a = study.active
    parent = dict(
        h1e=np.diag([-2.0, -1.0, 0.0, 1.0]),
        g2e=np.zeros(55),
        mo_occ=np.array([2, 1, 1, 0]),
        mo_coeff=np.eye(4),
        mo_energy=np.arange(4.0),
        ecore=2.0,
    )
    with pytest.raises(ValueError):
        a.active_space(parent, [0, 1, 3])
    data = a.active_space(parent, [1, 2, 3])
    sha = a.orbital_hash(data)
    h, start = a.electron_problem(data, two_s=2, order_sha=sha, hf_energy=-3.0)
    assert start == bytes([1, 1, 0])
    with pytest.raises(ValueError):
        study.ground.solve_ground(h, study.prior.PriorBudget(), two_s=2)
    with pytest.raises(ValueError):
        a.electron_problem(data, two_s=0, order_sha=sha, hf_energy=-3.0)
    data["coeff"] = data["coeff"][:, ::-1]
    with pytest.raises(ValueError):
        a.electron_problem(data, two_s=2, order_sha=sha, hf_energy=-3.0)


def test_gap_measure_and_time(study, tmp_path):
    g = dict(physics="a", root=0, stream="F", qualified=True, radius=0.0003, energy=-2.0, F=-2.0)
    t = dict(g, root=1, stream="F2", radius=0.0004, energy=-1.0, F=-1.0)
    gap = study.gap.gap_metrics
    assert gap(g, t, 1.0)["radius_mEh"] == pytest.approx(0.5)
    assert not gap(g, dict(t, qualified=False), 1.0)["both"]
    with pytest.raises(ValueError):
        gap(g, dict(t, stream="F"), 1.0)
    with pytest.raises(ValueError):
        gap(g, dict(t, physics="b"), 1.0)
    assert not gap(g, dict(t, stream="F"), 1.0, paired_radius=0.002)["both"]
    assert study.gap.train_endpoint(
        None, None, None, dict(prior_s=1), 1, 1, "G2", tmp_path / "G2", 0
    ) == dict(status="timeout")
    path = tmp_path / "cert.json"
    study.sp.save(path, dict(g, radius=0, original_s=0.2))
    receipt = dict(path=path, sha=study.sp.digest(path))
    assert study.gap.cached_endpoint(receipt, "a")["qualified"]
    path.write_text("{}")
    with pytest.raises(ValueError):
        study.gap.cached_endpoint(receipt, "a")


def test_weak_and_wrong_window_cannot_pass(study):
    ref = SimpleNamespace(trusted=False, competitors=(), checks=())
    verify = study.training.online_identity
    assert verify(ref, None, 0, {}) == "weak_anchor"
    ref.trusted = True
    assert verify(ref, None, 0, {}) == "missing_guard"
    ref.guard = study.policy.Guard(-1.0, 1.0, 0.1)
    ref.competitors = ({}, {})
    ref.checks = ((-1.0, 1.0, 0.01),) * 2
    assert verify(ref, None, -0.91, dict(healthy=True)) == "edge_or_conflict"
    ref.checks = ((-1.0, 1.0, 0.01), (0.1, 1.0, 0.01))
    assert verify(ref, None, 0, dict(healthy=True)) == "edge_or_conflict"


def test_core_complex_control_and_every_deletion(study):
    h, m, s = _system()
    p = study.paired
    x = torch.arange(5)[:, None]
    omega = 0.31
    b = p.draw(study.strata.CoreGuide(s.space, x[:2]), 162, 73, 0, 1, "B1")
    ids = b.configurations[:, 0].numpy()
    assert min(ids[2:]) >= 2
    first = p.rows(h, s, b, omega)
    f = m._raw(x).detach().numpy()
    with torch.no_grad():
        m.re.add_(torch.arange(5) * 0.13)
    second = p.rows(h, s, b, omega)
    g = m._raw(x).detach().numpy()
    op = omega * np.eye(5) - h._mat.numpy()
    a, z = op @ f, op @ g
    terms = p.contributions(f, a, g, z)
    assert abs(terms[:2, 5].sum()) > 1e-4 and abs(terms[:, 5].sum()) < 1e-13
    blocks = terms[ids[2:]].reshape(16, 10, 6).sum(1) * 3 / 160
    sums = study.strata.delete_blocks(blocks, terms[:2].sum(0))
    values = []
    for j in range(17):
        tail = ids[2:] if not j else np.delete(ids[2:], np.s_[10 * (j - 1) : 10 * j])
        expected = terms[:2].sum(0) + 3 * terms[tail].mean(0)
        np.testing.assert_allclose(sums[j], expected, atol=2e-13)
        n, d, e, dn, dd, c = expected
        values.append((dn + c - (n / d) * dd) / e)
    result = p.paired(first, second, 1, 2.48988)
    assert result["delta"] == pytest.approx(values[0], abs=1e-13)
    assert result["se"] == pytest.approx(np.std(values[1:]) * np.sqrt(15), abs=1e-13)
    full = p.draw(study.strata.CoreGuide(s.space, x), 256, 1, 0, 1, "F")
    exact = p.monitor(p.rows(h, s, full, omega), omega)
    assert exact["energy_radius"] == 0 and exact["stats"]["exact_core_only"]
    assert exact["energy"] == pytest.approx(
        np.vdot(g, h._mat.numpy() @ g).real / np.vdot(g, g).real
    )
    single = p.draw(study.strata.CoreGuide(s.space, x[1:]), 36, 1, 0, 1, "V")
    assert (single.configurations[4:] == 0).all()
    with pytest.raises(ValueError):
        p.compressed(b)


def test_shell_marginal_and_replay(study, tmp_path):
    h = molecular(study)
    x = study.sp.states(h)
    source = {bytes(row.tolist()): float(i + 1) for i, row in enumerate(x[:3])}
    cfg = dict(proposals=dict(T=dict(kind="shell", uniform=0.2, source=0.3)))
    p = study.paired
    p.freeze_source(tmp_path, cfg, SimpleNamespace(coefficients=source))
    q = p.frozen_guide(tmp_path, h.space, cfg, study.gap.files(tmp_path), stream="T")
    mass = q.log_probability(x).exp()
    expected = torch.full_like(mass, 0.2 / len(x))
    for i, w in enumerate((1.0, 4.0, 9.0)):
        centers = x[i].expand(q.degree, -1)
        nbr = q.decode(centers, torch.arange(q.degree))
        ids = h.index.rank(nbr)
        assert len(ids.unique()) == q.degree and (ids != i).all()
        expected[i] += 0.3 * w / 14
        expected[ids] += 0.5 * w / (14 * q.degree)
    torch.testing.assert_close(mass, expected)
    b = p.draw(q, 8192, 34, 0, 7, "T")
    counts = torch.bincount(h.index.rank(b.configurations), minlength=len(x))
    assert (counts.double() / 8192 - mass).abs().max() < 0.02
    assert torch.equal(b.configurations, p.draw(q, 8192, 34, 0, 7, "T").configurations)
    for epoch, attempt, role in ((0, 8, "T"), (1, 7, "T"), (0, 7, "V")):
        assert not torch.equal(
            b.configurations, p.draw(q, 8192, 34, epoch, attempt, role).configurations
        )
    c, inv = p.compressed(b)
    torch.testing.assert_close(c.log_measure[inv], b.log_measure)
    torch.testing.assert_close(c.configurations[inv], b.configurations)


def test_single_bounded_retry_preserves_parameters(study, tmp_path, monkeypatch):
    import json

    h, net, _ = _system()
    m = study.training
    guide = study.paired.Guide(h.space)
    monkeypatch.setattr(m, "paired", lambda *args: {"decision": "rise"})
    cfg = dict(
        attempts=12,
        B=[64, 128],
        T_retry=256,
        V=128,
        ridge=0.001,
        stop_sigma=0,
        retry_grid=True,
        repropose=True,
        screen_all=True,
        persist=True,
    )
    old = m.fingerprint(net)
    result = m.train_mc(
        h, net, guide, 71, cfg, ("adaptive", 128, 1, 2), 0.2, 0.01, tmp_path, float("inf")
    )
    assert result["accepted"] == 0 and result["attempts"] == 7
    events = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["attempt"] for e in events] == list(range(1, 8))
    assert [len(e["probes"]) for e in events] == [3, 3, 3, 5, 5, 5, 5]
    assert all(e["before"] == old == e["after"] for e in events)
    assert len({e["draw"]["draw_sha"] for e in events}) == 7
    assert sum(bool(e.get("repropose")) for e in events) == 1
    assert result["online_identity"] == "identity_unresolved"


def test_nonuniform_proposal_and_strict_health(study):
    h, _, s = _system()
    p = study.paired
    x = torch.arange(5)[:, None]
    q = p.Guide.sparse(s.space, x[:2], torch.tensor([1.0, 2.0]), 0.2)
    prob = q.log_probability(x).exp()
    torch.testing.assert_close(
        prob, 0.2 / 5 + 0.8 * torch.tensor([1.0, 2.0, 0.0, 0.0, 0.0], dtype=torch.float64) / 3
    )
    b = p.draw(q, 1024, 48, 0, 4, "T")
    c, _ = p.compressed(b)
    a = p.rows(h, s, b, 0.5)
    compressed = p.rows(h, s, c, 0.5)
    torch.testing.assert_close(a.z / a.d, compressed.z / compressed.d)
    with pytest.raises(ValueError):
        p.monitor(compressed, 0.5)
    a.diagnostics["near_pole"] = True
    assert not p.monitor(a, 0.5)["healthy"]
    guide = study.strata.CoreGuide(s.space, x[:1])
    stratified = p.draw(guide, 65, 9, 0, 3, "T")
    assert stratified.core_size == 1 and not (stratified.configurations[1:] == 0).any()
    with pytest.raises(ValueError):
        p.compressed(stratified)
    with pytest.raises(ValueError):
        p.draw(guide, 65, 9, 0, 3, "fit")
