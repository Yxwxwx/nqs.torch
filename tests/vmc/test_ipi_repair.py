"""Small independent derivative, rank, action and sampling regressions."""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

from tools.validation.ipi_phase5.path import Panel
from tools.validation.ipi_repair.dense import projected_step
from tools.validation.ipi_repair.factors import surfaces
from tools.validation.ipi_repair.features import displacements, image
from tools.validation.ipi_repair.frame import initial
from tools.validation.ipi_repair.network import Head, State, determinants
from tools.validation.ipi_repair.sampling import draw, entries, mixture
from tools.validation.ipi_repair.surfaces import SurfaceRows
from tools.validation.ipi_repair.tangent import Compressed, Tangent, correction


def test_neural_jvp_vjp_nodes():
    rng = np.random.default_rng(23)
    system = SimpleNamespace(u=np.ones(5), path=SimpleNamespace(Z=rng.normal(size=(400, 5))))
    model = Head(system, rng)
    p = model.init + rng.normal(size=len(model.init)) * 0.01
    a = rng.normal(size=len(p))
    y = rng.normal(size=5)
    _, jac = model.raw(p)
    fd = (model.raw(p + 1e-6 * a)[0] - model.raw(p - 1e-6 * a)[0]) / 2e-6
    np.testing.assert_allclose(fd, jac @ a, atol=1e-7)
    np.testing.assert_allclose(fd @ y, a @ (jac.T @ y), atol=1e-7)
    m = np.diag([1.0, 2.0, 0.0])[None]
    val, grad = determinants(m)
    assert val[0] == 0 and grad[0, 2, 2] == 2


def test_signed_step_on_reachable_product_jacobian():
    rng = np.random.default_rng(912)
    u = np.eye(4)[:, :1]
    v = np.eye(3)[:, :1]
    H = rng.normal(size=(12, 12))
    H = (H + H.T) / 2
    q = np.outer(u, v).ravel()
    e = q @ H @ q
    r = (H @ q - e * q).reshape(4, 3)

    class Operator:
        calls = 0

        def __call__(self, x):
            self.calls += 1
            return (H @ x.ravel()).reshape(4, 3)

    for J in (np.eye(4), np.eye(4)[:, :2]):
        state = State([], [1], u, v, [J])
        sys = SimpleNamespace(electronic={1: np.eye(4)})
        P = Tangent(sys, SimpleNamespace(cap=1), state, np.eye(3), np.ones(3), r)
        j = np.column_stack([np.kron(J, v), np.kron(u, np.eye(3))])
        U = image(j - np.outer(q, q @ j))
        assert P.rank == U.shape[1]
        assert P.full == (J.shape[1] == 4)
        np.testing.assert_allclose(P.project(r).ravel(), U @ (U.T @ r.ravel()), atol=1e-12)
        d, err, _ = correction(P, Operator(), r, e, lambda z: z)
        assert err < 1e-8
        np.testing.assert_allclose(d.ravel(), projected_step(q, j, H), atol=1e-8)


def test_real_differential_for_complex_gauge():
    rng = np.random.default_rng(54)
    a = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
    h = (a + a.T.conj()) / 2
    q = a[:, 0] / np.linalg.norm(a[:, 0])
    j = a[:, 1:5]
    x = j - np.outer(q, q.conj() @ j)
    b = h - np.vdot(q, h @ q).real * np.eye(7)
    expected = -x @ np.linalg.solve((x.conj().T @ b @ x).real, (x.conj().T @ b @ q).real)
    phase = np.exp(0.49j)
    actual = projected_step(q * phase, np.column_stack([j, q, 1j * q]) * phase, h + 830 * np.eye(7))
    np.testing.assert_allclose(actual, phase * expected, atol=1e-10)


def test_anchor_commutator_does_not_assume_eigenvector():
    h = sp.diags([0.1, 0.3, 0.8])
    f = np.array([0.8, 0.0, 0.6])
    d, k, defect = displacements(f, h, 1, 3)
    b = np.diag(np.sqrt([1.0, 2.0]) / 2, 1)
    b += b.T.copy()
    assert defect > 0.1
    np.testing.assert_allclose(d[:, 2], b @ b @ f)
    np.testing.assert_allclose(k[:, 0], h @ (b @ f) - b @ (h @ f))
    assert np.linalg.norm(k[:, 0] - (h @ d[:, 1] - (f @ (h @ f)) * d[:, 1])) > 0.01


def test_surface_bra_rows_and_compressed_action():
    n = np.arange(6)[:, None]
    h = np.diag(np.arange(6.0))
    v = np.diag(np.ones(5), 1)
    v += v.T.copy()
    sys = surfaces(n, sp.csr_matrix(h), sp.csr_matrix(v), (-1) ** n[:, 0], 0, 0, 0.001)
    path = SurfaceRows(sys)
    panel = Panel(path, np.arange(12), np.ones(12), "cpu").connect(0.3)
    x = np.arange(6.0) + 1
    x /= np.linalg.norm(x)
    y = (h + 0.3 * v) @ x
    got = panel.action(torch.from_numpy(x[panel.union % 6])).numpy()
    np.testing.assert_allclose(got, y[panel.ids % 6])
    V, signs = initial(sys, 42)
    X = np.stack([x * (n[:, 0] % 2 == s) for s in (0, 1)])
    op = Compressed(sys, V, 0.3)
    np.testing.assert_allclose((op(X @ V) @ V.T).sum(0), y, atol=1e-11)
    u, s, w = np.linalg.svd(X, full_matrices=False)
    e, rho, _, _ = sys.observe(u * s, w.T, 0.3)
    np.testing.assert_allclose([e, rho], [x @ y, np.linalg.norm(y - x * (x @ y))])


def test_mixture_keeps_all_support_and_repetitions():
    rng = np.random.default_rng(1422)
    path = SimpleNamespace(u=np.array([1.0, 0]), f=np.array([1.0, 0, 0]))
    a = np.eye(2)
    b = np.array([[1.0, 0], [1.0, 0], [0.0, 2]])
    parts = mixture(path, a, b, rng, "balanced")
    prob = np.sum([w * np.outer(p, q) for w, p, q in parts], axis=0)
    assert np.isclose(prob.sum(), 1) and np.min(prob) >= 0.1 / 6
    rows = draw(parts, 128, rng)
    np.testing.assert_allclose(128 * rows.w * prob[rows.i, rows.j], 1)
    np.testing.assert_allclose(entries(a, b, rows.i, rows.j), (a @ b.T)[rows.i, rows.j])


def test_confirmation_detects_zero_support_but_allows_zero_residual():
    import pytest

    from tools.validation.ipi_repair.sampling import Draw

    i = np.zeros(16, dtype=int)
    valid = Draw(i, i, np.ones(16))
    x = (np.ones((2, 1)), np.eye(2, 1))
    metrics = valid.check(x, x, 1.0)
    assert metrics["upper"] == 0 and metrics["ess"] is None
    sparse = Draw(i, (np.arange(16) > 0).astype(int), valid.w)
    with pytest.raises(ArithmeticError, match="delete-group"):
        sparse.check(x, x, 1.0)
    with pytest.raises(ArithmeticError, match="zero"):
        Draw(i, i + 1, valid.w).measure(x, x)
