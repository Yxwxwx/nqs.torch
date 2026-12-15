"""Regression checks for the validation-only sparse full-space solver."""

import importlib
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nqs_torch.objective import ShiftedTarget
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

from .test_shifted_target import _system


@pytest.fixture
def st4(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools" / "validation"))
    return SimpleNamespace(
        full=importlib.import_module("shifted_full"),
        **{
            name: importlib.import_module("_st_" + name)
            for name in ("paired", "location", "training", "tracking", "strata")
        },
    )


def test_guard_requires_independent_count_and_full_rank(st4):
    check = st4.location.local_evidence
    columns = np.eye(7, dtype=np.complex128)
    assert check(columns, columns * 1j, 3, count_supported=True)["supported"]
    missing = check(columns[:, 1:], columns[:, 1:], 3)
    assert missing["geometric_match"] and not missing["supported"]
    assert not check(columns, columns[:, :4], 3, count_supported=True)["supported"]
    for j in (2, 4):
        wrong = columns.copy()
        wrong[:, [3, j]] = wrong[:, [j, 3]]
        assert not check(columns, wrong, 3, count_supported=True)["supported"]
    repeated = columns.copy()
    repeated[:, 4] = columns[:, 0]
    assert check(repeated, repeated, 3, count_supported=True)["status"] == "missing_rank"
    weak = columns.copy()
    weak[:, 3] = 100 * (columns[:, 3] + columns[:, 5])
    assert not check(columns, weak, 3, count_supported=True)["supported"]
    rotated = columns[:, 2:4] @ np.array([[1, 1], [-1, 1]]) / np.sqrt(2)
    angles = st4.tracking.principal(rotated, columns[:, 2:4])
    np.testing.assert_allclose(angles["cosines"], 1, atol=1e-14)
    with pytest.raises(ValueError):
        st4.location.widths([0, 1, 2], [0, np.nan, 0], 1)


def test_core_table_and_complex_force(st4):
    h, _, state = _system(size=6)
    source = {bytes([i]): float(6 - i) for i in range(6)}
    guide = st4.paired.make_guide(
        state.space, dict(proposals={"T": dict(kind="table_core", size=2, uniform=0.2)}), source
    )
    batch = st4.paired.draw(guide, 66, 1024, 0, 2, "T")
    other = st4.paired.draw(guide, 66, 1024, 0, 2, "B1")
    assert not torch.equal(batch.configurations, other.configurations)
    idx = batch.configurations[2:, 0]
    assert idx.min() >= 2
    prob = 0.2 / 4 + 0.8 * (6 - idx).double().square() / 30
    torch.testing.assert_close(batch.log_measure[2:].exp(), prob)
    compact = st4.paired.training_batch(batch, compress_tail=True)
    assert compact.counts.tolist()[:2] == [1, 1] and compact.counts.sum() == 66

    def evaluate(b):
        state.set_fixed_batch(b)
        ev = ShiftedTarget(0.173).evaluate(h, state, need_tangent=True)
        assert ev.tangent is not None
        design = ev.tangent.design_matrix()
        return ev.force, design.T @ design

    torch.testing.assert_close(evaluate(batch), evaluate(compact), rtol=1e-10, atol=1e-11)
    with pytest.raises(ValueError):
        st4.paired.compressed(batch)


def test_non_enumerating_action_matches_shifted_rows(st4, tmp_path):
    rng = np.random.default_rng(43)
    a = rng.normal(size=(4, 4))
    file = tmp_path / "sample.npz"
    np.savez(file, h1e=a + a.T, g2e=rng.normal(size=55), ecore=2.0)
    spec = dict(
        case="sample",
        n_sites=4,
        n_electrons=4,
        two_sz=0,
        two_s=0,
        ecore=2.0,
        npz_sha256=sha256(file.read_bytes()).hexdigest(),
    )
    (tmp_path / "sample.json").write_text(json.dumps(spec))
    h, _ = st4.full.molecular_problem(tmp_path, "sample")
    head = st4.full.localized_head(h, 17, 4, "cpu", torch.tensor([3, 1, 2, 0]))
    prior = h.space.index.unrank(torch.arange(8))
    ref = head.amplitude(prior).detach()
    law = st4.full.sparse_guide(h, head, prior, ref, 4)
    assert st4.full.sparse_guide(h, head, prior, ref, 4).fingerprint() == law.fingerprint()
    g = st4.strata.CoreGuide(h.space, h.space.index.unrank(torch.arange(4)))
    b = st4.paired.draw(g, 36, 842, 0, 2, "T")
    action = st4.full.Action(h, b, -0.3)
    _, x, y = action.design(head)
    state = MultiState(h.space, model=head, sampling=ExactSum(), memory=None)
    state.set_fixed_batch(b)
    ev = ShiftedTarget(-0.3).evaluate(h, state, need_tangent=True)
    assert ev.tangent is not None
    torch.testing.assert_close(x, ev.tangent.design_matrix(), rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(x.T @ y, ev.force, rtol=1e-9, atol=1e-10)
    u, rel, _ = st4.full.step_direction(x, y, 0.01)
    assert rel <= 1e-8
    torch.testing.assert_close(x.T @ (x @ u) + 0.01 * u, ev.force, rtol=1e-8, atol=1e-9)
    # Ridge is rounded away in the 2x2 dual Gram, but the primal solution is unique.
    col = torch.full((2, 1), 1e6, dtype=torch.float64)
    u, rel, _ = st4.full.step_direction(col, col[:, 0], 1e-9)
    assert rel <= 1e-8
    torch.testing.assert_close(u, torch.ones_like(u))
    with pytest.raises(ValueError):
        st4.full.step_direction(col.to(torch.complex128), col[:, 0], 1.0)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="physical input"):
        st4.full.molecular_problem(tmp_path, "sample")


def test_solver_caps_and_independent_windows(st4):
    cfg = dict(ridge=0.001, solver_bytes=1234567)
    assert st4.training.training_solver(cfg).memory_budget_bytes == 1234567
    assert (
        st4.training.training_solver(dict(cfg, solver="implicit")).linearization_budget_bytes
        == 1234567
    )
    with pytest.raises(ValueError):
        st4.training.training_solver(dict(cfg, solver="missing"))
    levels = [0.0, 1.0, 1.00001, 2.0, 3.0]
    err = [0.01] * 5
    one, two, three = [st4.location.widths(levels, err, k) for k in (1, 2, 3)]
    assert one["below"] > 0 and one["above"] < 0
    assert two["below"] < 0 and two["above"] > 0
    assert min(three["below"], three["above"]) > 0
    assert st4.location.priority(np.array(levels), np.array(err), "adaptive", 2) == [1, 2]


def test_common_row_endpoint_rewhitens_clusters(st4):
    endpoint = importlib.import_module("_st_endpoint")
    rng = np.random.default_rng(251)
    # Each column lives on distinct rows, with a protected degenerate pair.
    ref = np.tile(np.eye(4, dtype=complex), (17, 1))
    ref *= rng.uniform(0.2, 2.0, size=(len(ref), 1))
    e = np.array([0.0, 1.0, 1.0, 3.0])
    mix = np.eye(4, dtype=complex)
    mix[1:3, 1:3] = [[1.0, 2j], [3j, 1.0]]
    x = ref @ mix
    data = np.stack([x, (ref * e) @ mix, x * 2])
    cfg = dict(reference=ref, clusters={"pair": ([1, 2], [1, 2])})
    with pytest.raises(ValueError, match="distinct"):
        endpoint.evaluate(data, 4, reference=ref, clusters={"bad": ([1], [-1])})
    result = endpoint.evaluate(data, 4, **cfg)
    assert result["stable"]
    out = result["estimates"]
    np.testing.assert_allclose(out["ritz"]["value"], e, atol=1e-12)
    np.testing.assert_allclose(out["ritz_gap"]["joint"], 0, atol=1e-12)
    for prefix in ("raw", "rotated"):
        np.testing.assert_allclose(out[f"pair_{prefix}_weakest"]["value"], 1.0, atol=1e-12)
        np.testing.assert_allclose(out[f"pair_{prefix}_residual"]["value"], 0.0, atol=1e-12)
    data[:, :, 2] = data[:, :, 1]
    repeated = endpoint.evaluate(data, 4, **cfg)
    assert not repeated["stable"] and repeated["ranks"] == [3] * 17


def test_failed_confirmation_restores_parameters(st4, tmp_path, monkeypatch):
    rng = np.random.default_rng(59)
    a = rng.normal(size=(4, 4))
    p = tmp_path / "trial.npz"
    np.savez(p, h1e=a + a.T, g2e=rng.normal(size=55), ecore=0.75)
    (tmp_path / "trial.json").write_text(
        json.dumps(
            dict(
                case="trial",
                n_sites=4,
                n_electrons=4,
                two_s=0,
                two_sz=0,
                ecore=0.75,
                npz_sha256=sha256(p.read_bytes()).hexdigest(),
            )
        )
    )
    h, _ = st4.full.molecular_problem(tmp_path, "trial")
    net = st4.full.network(h, 11, 4, "cpu")
    guide = st4.strata.CoreGuide(h.space, h.space.index.unrank(torch.arange(4)))
    before = [(p.data_ptr(), p.detach().clone()) for p in net.parameters()]

    def fault(old, new, *args):
        assert old.batch is new.batch and not torch.equal(old.f, new.f)
        raise RuntimeError("independent confirmation failed")

    monkeypatch.setattr(st4.paired, "paired", fault)
    with pytest.raises(RuntimeError, match="independent confirmation"):
        st4.full.confirmed_step(h, net, guide, 0.2, seed=71, attempt=1, count=36, rate=0.001)
    for p, (address, value) in zip(net.parameters(), before, strict=True):
        assert p.data_ptr() == address and torch.equal(p, value)
