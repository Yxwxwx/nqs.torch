"""Small independent oracles. No archived molecular inputs or endpoint data needed."""

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from tools.validation.ipi_phase4.common import Record, verify
from tools.validation.ipi_phase4.dimer import Anchored, Panel, draw
from tools.validation.ipi_phase4.pyrazine import inertia, integrate


def test_uniform_tail_without_enumerating_complement():
    dims = (4, 3)
    ids, w = draw(dims, 2, 6, np.random.default_rng(21))
    assert sorted(ids) == list(range(12))
    np.testing.assert_array_equal(w, np.ones(12))
    ids, w = draw(dims, 2, 3, np.random.default_rng(21))
    assert len(set(ids)) == 9
    assert sum(w) == 12
    n = np.array(np.unravel_index(ids, dims)).sum(0)
    np.testing.assert_array_equal(n <= 2, w == 1)


def test_signed_dimer_nodes_and_hellmann_feynman():
    dims = (4, 3)
    omega, g = np.array([0.184, 0.062]), np.array([0.14, 0.07])
    hop, tau = 0.33, 0.75
    model = Anchored(dims, 3, 33, [0, 0], 0.36)
    p = model.theta.detach().numpy()
    ids, w = draw(dims, 1, 5, np.random.default_rng(401))
    panel = Panel(dims, (omega, g), -1, tau, hop, ids, w)
    one = np.eye(4)
    two = np.eye(3)

    def ladder(n):
        b = np.diag(np.sqrt(np.arange(1, n)), 1)
        return b + b.T

    num = np.indices(dims).reshape(2, -1)
    h = np.diag(omega @ num + hop * (-1) ** num.sum(0))
    h += tau / np.sqrt(2) * (g[0] * np.kron(ladder(4), two) + g[1] * np.kron(one, ladder(3)))
    x = torch.tensor(num.T)
    values, j = model.evaluate(x, p, True)
    assert np.count_nonzero(values) == 1
    assert np.linalg.norm(j[1:]) > 0
    direct = torch.func.jacrev(lambda param: model.raw(x, param))(model.theta).detach().numpy()
    np.testing.assert_allclose(j, direct, atol=1e-14)
    t, b, r = panel.state(model, p, True)
    tangent = j - np.outer(values, values @ j)
    np.testing.assert_allclose(t, np.sqrt(w)[:, None] * tangent[ids], atol=1e-13)
    np.testing.assert_allclose(
        b, np.sqrt(w)[:, None] * ((h - hop * np.eye(12)) @ tangent)[ids], atol=1e-13
    )
    np.testing.assert_allclose(r, (h @ values)[ids] * np.sqrt(w) - hop * values[ids], atol=1.0e-14)
    v = np.linspace(-0.3, 0.1, len(p))
    fd = (
        panel.state(model, p + 1.0e-6 * v)[1] ** 2 - panel.state(model, p - 1.0e-6 * v)[1] ** 2
    ) / 2.0e-6
    assert fd == pytest.approx(2 * r @ (b @ v), abs=1e-10)


def test_projected_inertia_is_shift_invariant():
    rng = np.random.default_rng(109)
    W = rng.normal(size=(19, 6))
    h = rng.normal(size=(19, 19))
    h += h.T.copy()
    core = np.arange(19) < 6
    L, F, _ = integrate(csr_matrix(h), W, core, 1.5, None, None)
    q = W @ np.linalg.inv(L)
    np.testing.assert_allclose(q.T @ h @ q, F, atol=2e-14)
    e, x = np.linalg.eigh(F)
    for k in (0, 2, 5):
        for c in [0.0, -6.0]:
            count, margin = inertia(x[:, k], F + c * np.eye(6), e[k] + c)
            assert count == k and margin > 1e-5


def test_frame_is_part_of_seal(tmp_path, monkeypatch):
    from tools.validation.ipi_phase4 import common

    monkeypatch.setattr(common, "PACK", tmp_path)
    (tmp_path / "SHA256SUMS").write_text("test fixture")
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    record = Record(tmp_path, "ppp", 1, "test", "gs")
    path = record.path / "frame.npy"
    np.save(path, np.eye(2))
    record.snapshot(q=np.array([1.0, 0.0]))
    record.finish(1.0)
    assert verify(record.path)["endpoint"]
    np.save(path, -np.eye(2))
    with pytest.raises(ValueError, match="invalid seal"):
        verify(record.path)
