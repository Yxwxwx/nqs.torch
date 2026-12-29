"""Small eigenproblems and independent residual checks."""

import numpy as np

from nqs_torch import HamiltonianDriver, Q


def _one_site(matrix):
    n = len(matrix)
    driver = HamiltonianDriver()
    driver.initialize_system(1)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(Q(0, 0, 0), n)]], [{"": np.eye(n), "A": matrix}]
    )
    b = driver.expr_builder().add_term("A", [0], 1)
    return driver.get_hamiltonian(b.finalize(fermionic_ops=""))


def _matrix(complex_case):
    rng = np.random.default_rng(683)
    columns = rng.normal(size=(16, 16))
    if complex_case:
        columns = columns + 1j * rng.normal(size=columns.shape)
    q = np.linalg.qr(columns)[0]
    spectrum = np.array([-2, -2, -1.99999, -1, -1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9.0])
    return (q * spectrum) @ q.conj().T, spectrum, q


def _verify(sol, matrix, spectrum, q, k):
    vec = sol.eigenvectors.cpu().numpy()
    roots = sol.eigenvalues.cpu().numpy()
    np.testing.assert_allclose(roots, spectrum[:k], atol=1e-10, rtol=0)
    residual = np.linalg.norm(matrix @ vec - vec * roots, axis=0)
    np.testing.assert_allclose(sol.absolute_residuals.cpu(), residual, atol=1e-13)
    assert np.max(residual / np.maximum(1, abs(roots))) <= 1e-9
    assert np.linalg.norm(vec.conj().T @ vec - np.eye(k), ord=2) <= 1e-9
    width = max(2, k)
    np.testing.assert_allclose(q[:, :width] @ q[:, :width].conj().T @ vec, vec, atol=2e-9, rtol=0)
