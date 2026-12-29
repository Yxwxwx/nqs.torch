"""Test sparse ED against independent spectra, residuals, and subspace projectors."""

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from nqs_torch import HamiltonianDriver, Q, exact


def test_hamiltonian_shortcuts_accept_the_solver_keywords():
    from inspect import Parameter, signature
    from typing import get_type_hints

    from nqs_torch.exact._operator import as_linear_operator, to_scipy_csr
    from nqs_torch.hamiltonian._operator import _CSROptions, _EigenOptions, _LinearOptions

    for fn, options in (
        (as_linear_operator, _LinearOptions),
        (to_scipy_csr, _CSROptions),
        (exact.diagonalize, _EigenOptions),
    ):
        keywords = {
            key for key, p in signature(fn).parameters.items() if p.kind == Parameter.KEYWORD_ONLY
        }
        assert keywords == options.__optional_keys__
    hints = get_type_hints(exact.diagonalize)
    assert get_type_hints(_EigenOptions) == {
        key: hints[key] for key in _EigenOptions.__annotations__
    }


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


def test_ed_uses_public_rows_and_checks_their_hermiticity():
    from nqs_torch.hamiltonian import Connections

    # The compiled operator has zero off-diagonals; the replacement is dense.
    h = _one_site(np.eye(4))
    matrix = torch.tensor(
        [[2, -1, 1, 0], [-1, -1, 0, 2], [1, 0, 1, 0], [0, 2, 0, 3]], dtype=torch.float64
    )
    selectors = []

    def query(x, *, execution):
        selectors.append(execution)
        ids = x[:, 0]
        elements = matrix[ids].clone()
        diag = elements[torch.arange(len(ids)), ids].clone()
        elements[torch.arange(len(ids)), ids] = 0
        bra, ket = elements.nonzero(as_tuple=True)
        offsets = torch.nn.functional.pad(torch.bincount(bra, minlength=len(x)).cumsum(0), (1, 0))
        return Connections(diag, offsets, ket[:, None], elements[bra, ket])

    setattr(h, "connections", query)
    np.testing.assert_array_equal(h.to_scipy_csr(chunk_size=2).toarray(), matrix)
    np.testing.assert_array_equal(h.as_linear_operator() @ np.eye(4), matrix)
    lowest = torch.linalg.eigvalsh(matrix)[0]
    for representation in ("dense", "csr", "matrix_free"):
        selectors.clear()
        result = h.diagonalize(k=1, representation=representation, execution="torch")
        torch.testing.assert_close(result.eigenvalues[0], lowest)
        assert set(selectors) == {"torch"}
    matrix[0, 1] += 1
    for representation in ("csr", "matrix_free"):
        with pytest.raises(ValueError, match="Hermitian"):
            h.diagonalize(k=1, representation=representation)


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


@pytest.mark.parametrize("complex_case", [False, True], ids=["real", "complex"])
def test_cpu_sparse_hermitian(complex_case, monkeypatch):
    matrix, spec, q = _matrix(complex_case)
    h = _one_site(matrix)

    def forbidden(*_args, **_kw):
        pytest.fail("unexpected materialization")

    monkeypatch.setattr(csr_matrix, "toarray", forbidden)
    _verify(exact.diagonalize(h, k=2, representation="csr"), matrix, spec, q, 2)
    monkeypatch.setattr(h, "to_scipy_csr", forbidden)
    _verify(h.diagonalize(k=2, representation="matrix_free"), matrix, spec, q, 2)
    _verify(h.diagonalize(k=1, representation="matrix_free"), matrix, spec, q, 1)
    v = np.arange(32).reshape(16, 2) + 0.25j
    np.testing.assert_allclose(
        np.asarray(h.as_linear_operator(chunk_size=3) @ v), matrix @ v, atol=1e-12
    )


@pytest.mark.gpu
@pytest.mark.parametrize("complex_case", [False, True], ids=["real", "complex"])
def test_cuda_sparse_hermitian(complex_case):
    assert torch.cuda.is_available(), "run in a granted Slurm GPU allocation"
    matrix, spec, q = _matrix(complex_case)
    h = _one_site(matrix)
    x = torch.tensor([[0], [7], [0], [15]])
    for a, b in zip(h.connections(x.cuda()), h.reference_connections(x)):
        assert a.device.type == "cuda"
        torch.testing.assert_close(a.cpu(), b)
    for representation in ("csr", "matrix_free"):
        sol = h.diagonalize(
            k=3, device="cuda", representation=representation, memory_budget_bytes="auto"
        )
        assert sol.eigenvectors.is_cuda and sol.eigenvalues.is_cuda and sol.residuals.is_cuda
        _verify(sol, matrix, spec, q, 3)
        print(representation, sol.eigenvalues.tolist(), sol.residuals.tolist(), sol.orthogonality)


@pytest.mark.gpu
def test_portable_matrix_free_bypasses_nvidia_lowering(monkeypatch):
    from nqs_torch._kernels.triton.exact import binary

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("AbelianPG", "Z3", "U1")
    driver.initialize_system(4, target=driver.Q(0, 1, 2))
    basis = [(driver.Q(), 1), (driver.Q(1, 2, 1), 1)]
    plus = np.array([[0, 0], [1, 0]])
    driver.ghamil = driver.get_custom_hamiltonian(
        [basis] * 4, [{"": np.eye(2), "P": plus, "M": plus.T}] * 4
    )
    b = driver.expr_builder().add_term("PM", [0, 1, 1, 2, 2, 3], 0.5)
    b.add_term("MP", [0, 1, 1, 2, 2, 3], 0.5)
    h = driver.get_hamiltonian(b.finalize(fermionic_ops=""))
    oracle = h.diagonalize(k=2, representation="dense").eigenvalues
    states = h.index.unrank(torch.arange(6)).cuda()
    torch.testing.assert_close(h.index.rank(states).cpu(), torch.arange(6))
    optimized = h.diagonalize(k=2, representation="matrix_free", device="cuda")
    torch.testing.assert_close(optimized.eigenvalues.cpu(), oracle, rtol=0, atol=1e-10)

    def forbidden(*args):
        pytest.fail("portable execution invoked a NVIDIA-specific kernel")

    monkeypatch.setattr(binary, "make_apply", forbidden)
    roots = h.diagonalize(k=2, representation="matrix_free", execution="torch", device="cuda")
    assert roots.eigenvectors.device.type == "cuda"
    torch.testing.assert_close(roots.eigenvalues.cpu(), oracle, rtol=0, atol=1e-10)


def test_boundaries_and_memory_budget():
    h = _one_site(np.zeros((12, 12)))
    result = h.diagonalize(k=3, representation="matrix_free")
    assert torch.count_nonzero(result.eigenvalues) == 0
    assert result.orthogonality < 1e-12
    d = HamiltonianDriver()
    d.initialize_system(1)
    one = np.diag([1.0, 0.0, 0.0, 0.0])
    rest = np.eye(4) - one
    d.ghamil = d.get_custom_hamiltonian([[(Q(0, 0, 0), 4)]], [{"": np.eye(4), "A": one, "B": rest}])
    b = d.expr_builder().add_term("A", [0], 1).add_term("B", [0], 1).add_const(-1)
    cancelled = d.get_hamiltonian(b.finalize(fermionic_ops=""))
    result = cancelled.diagonalize(k=2, representation="matrix_free")
    assert torch.count_nonzero(result.eigenvalues) == 0
    operator = cancelled.as_linear_operator(memory_budget_bytes=4096)
    with pytest.raises(MemoryError, match="D=4.*budget"):
        operator.matmat(np.zeros((4, 100), dtype=np.int8))
    h = _one_site(np.eye(1) * 2.5)
    result = h.diagonalize()
    assert result.representation == "analytic"
    assert result.eigenvalues.item() == 2.5
    d = HamiltonianDriver()
    d.initialize_system(1, sector={"n": 3})
    d.ghamil = d.get_custom_hamiltonian([[(Q(0, 0, 0), 1)]], [{"": np.eye(1)}])
    with pytest.raises(ValueError, match="empty sector"):
        d.get_hamiltonian(d.expr_builder().finalize()).diagonalize()
    h = _one_site(np.eye(10, dtype=np.complex128) * 1j + np.eye(10))
    with pytest.raises(ValueError, match="sparse k"):
        h.diagonalize(k=9)
    with pytest.raises(ValueError, match="Hermitian"):
        h.diagonalize()
    with pytest.raises(MemoryError, match="D=10.*budget"):
        h.diagonalize(memory_budget_bytes=100)
    with pytest.raises(ValueError, match="which"):
        h.diagonalize(which="LA")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            h.diagonalize(device="cuda")
    with pytest.raises(ValueError, match="stores real tensor data"):
        h.diagonalize(device="meta")


def test_nvidia_dispatch_separates_device_and_implementation(monkeypatch):
    from nqs_torch import _backend, _dispatch

    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu126")
    monkeypatch.setattr(_backend, "_cuda_capability", lambda index: (8, 9))
    monkeypatch.setattr(_dispatch, "has_triton", lambda: False)
    assert not _dispatch.use_nvidia_triton(device)
    assert not _dispatch.use_triton_molecular_direct(device, "auto")
    assert not _dispatch.use_certified_projection_runtime(device)
    assert _dispatch.use_nvidia_csr(device, "auto")
    monkeypatch.setattr(_dispatch, "has_triton", lambda: True)
    assert _dispatch.use_nvidia_triton(device)
    assert _dispatch.use_certified_projection_runtime(device)
    assert not _dispatch.use_nvidia_triton(device, "torch")
    with pytest.raises(ValueError, match="execution"):
        _dispatch.use_nvidia_triton(device, "cuda")
    with monkeypatch.context() as stack:
        stack.setattr(torch, "__version__", "2.15.0+cu126")
        assert not _dispatch.use_certified_projection_runtime(device)
    with monkeypatch.context() as stack:
        stack.setattr(torch.version, "cuda", "13.2")
        assert not _dispatch.use_certified_projection_runtime(device)

    monkeypatch.setattr(_backend, "_cuda_capability", lambda index: (8, 0))
    assert not _dispatch.use_nvidia_triton(device)
    assert _dispatch.use_triton_molecular_direct(device, "auto")
    assert not _dispatch.use_triton_molecular_direct(device, "torch")
    assert _dispatch.packed_direct_value_budget(device) == 1 << 22
    assert not _dispatch.use_native_unique(device)
    assert _dispatch.use_wavefunction_compute(device, torch.float32)
    assert _dispatch.use_wavefunction_compute(device, torch.float16)
    assert not _dispatch.use_certified_projection_runtime(device)

    monkeypatch.setattr(_backend, "_cuda_capability", lambda index: (7, 0))
    assert _dispatch.use_wavefunction_compute(device, "reference")
    assert _dispatch.use_wavefunction_compute(device, torch.float32)
    assert not _dispatch.use_wavefunction_compute(device, torch.float16)

    monkeypatch.setattr(_backend, "_cuda_capability", lambda index: (7, 5))
    assert not _dispatch.use_wavefunction_compute(device, torch.float32)
    assert not _dispatch.use_wavefunction_compute(device, torch.float16)

    monkeypatch.setattr(_backend, "_cuda_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert not _dispatch.use_nvidia_triton(device)
    assert not _dispatch.use_nvidia_triton(torch.device("xla:0"))
    assert not _dispatch.use_certified_projection_runtime(device)


def test_cholesky_qr2_preserves_rank_deficient_complex_block():
    from nqs_torch.exact._block import _orthogonalize

    rng = torch.Generator().manual_seed(12)
    x = torch.randn(64, 2, dtype=torch.complex128, generator=rng)
    dependent = torch.column_stack((x, x[:, 0] + 2j * x[:, 1]))
    q = _orthogonalize(dependent, cholesky=True)
    assert q.shape == (64, 2)
    torch.testing.assert_close(q.mH @ q, torch.eye(2, dtype=q.dtype), atol=1e-12, rtol=0)
    torch.testing.assert_close(q @ (q.mH @ x), x, atol=1e-12, rtol=0)


def test_nonconvergence_exposes_diagnostics():
    rng = np.random.default_rng(51)
    a = rng.normal(size=(80, 80))
    h = _one_site(a + a.T)
    with pytest.raises(exact.ConvergenceError) as caught:
        h.diagonalize(k=5, tol=1e-14, maxiter=1, representation="csr")
    assert not caught.value.result.converged
    assert caught.value.result.eigenvectors.shape[0] == 80
    assert caught.value.result.matvecs > 0
