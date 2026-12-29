"""Sparse and distributed spectra, shared Hamiltonian rows and device dispatch."""

from functools import reduce
from unittest.mock import sentinel

import numpy as np
import pytest
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver, Q, exact, local_energy
from nqs_torch.hamiltonian import (
    Connections,
    PackedConnections,
    PackedRows,
    PreparedRows,
)
from nqs_torch.hilbert import Space
from nqs_torch.lattice import grid_bonds
from nqs_torch.vqs import FullSumState
from tests._fixtures.eigen import _matrix, _one_site, _verify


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


def binary_chain(n, complex_links):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(n, target=driver.Q(1))
    basis = [(driver.Q(0), 1), (driver.Q(1), 1)]
    plus = np.array([[0.0, 0.0], [1.0, 0.0]])
    driver.ghamil = driver.get_custom_hamiltonian(
        [basis] * n, [{"": np.eye(2), "P": plus, "M": plus.T, "Z": np.diag([0.0, 1.0])}] * n
    )
    coefficient = -0.8 + 0.42j if complex_links else -0.8
    bonds = [(i, (i + 1) % n) for i in range(n)]
    edges = [index for edge in bonds for index in edge]
    expr = driver.expr_builder().add_const(0.13).add_term("Z", [0], 0.24)
    expr.add_term("PM", edges, coefficient)
    expr.add_term("MP", edges, coefficient.conjugate())
    return driver.get_hamiltonian(expr.finalize())


def axial_spinors():
    d = HamiltonianDriver()
    d.set_symmetry_groups("JZ", "U1Fermi")
    mj = np.array([-3, -1, 1, 3, -1, 1])
    d.initialize_system(len(mj), target=d.Q(0, 2))
    h = np.diag(np.arange(6.0)).astype(complex)
    h[1, 4], h[4, 1] = 0.4j, -0.4j
    h[2, 5], h[5, 2] = 0.7j, -0.7j
    return d.get_qc_hamiltonian(
        h1e=h,
        g2e=np.zeros((6,) * 4),
        orbital_layout="spinor",
        orbital_charges=[d.Q(q, 1) for q in mj],
    )


@pytest.mark.distributed
def test_row_sharded_ed_and_global_residual(distributed_device):
    world = dist.get_world_size()
    for h in (
        binary_chain(11, False),
        binary_chain(13, True),
        binary_chain(5, True),
        axial_spinors(),
    ):
        dense = torch.from_numpy(h.to_scipy_csr().toarray())
        reference = torch.linalg.eigvalsh(dense)[:2]
        for representation in ("csr", "matrix_free"):
            result = h.diagonalize(
                k=2,
                device=distributed_device,
                representation=representation,
                process_group=dist.group.WORLD,
                tol=5e-11,
            )
            assert result.global_dimension == len(dense)
            assert result.basis_slice is not None
            assert len(result.eigenvectors) == result.basis_slice.stop - result.basis_slice.start
            torch.testing.assert_close(result.eigenvalues.cpu(), reference, atol=3e-10, rtol=0)
            payload = (result.basis_slice, result.eigenvectors.cpu())
            blocks: list[tuple[slice | None, torch.Tensor] | None] = [None] * world
            dist.all_gather_object(blocks, payload)
            cursor = 0
            gathered = [entry for entry in blocks if entry is not None]
            assert len(gathered) == world
            for basis_slice, block in gathered:
                assert basis_slice == slice(cursor, cursor + len(block))
                cursor += len(block)
            vectors = torch.cat([block for _, block in gathered])
            residual = (dense @ vectors - vectors * result.eigenvalues.cpu()).norm(dim=0)
            gram = vectors.mH @ vectors
            torch.testing.assert_close(
                residual, result.absolute_residuals.cpu(), atol=1e-13, rtol=0
            )
            torch.testing.assert_close(gram, torch.eye(2, dtype=h.dtype), atol=1e-10, rtol=0)


def test_ed_requires_initialized_process_group(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    h = binary_chain(5, False)
    with pytest.raises(RuntimeError, match="initialize torch.distributed"):
        h.diagonalize(process_group=sentinel.group)


devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])


@devices
def test_binary_one_and_two_site_flips(device):
    n = 4
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(n)
    for phase in (1, 1j):
        flip = np.array([[0, phase], [np.conj(phase), 0]])
        z = np.diag([1, -1])
        ops = {"": np.eye(2), "Z": z, "X": flip}
        driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * n, [ops] * n)
        b = driver.expr_builder().add_const(0.25)
        dense = 0.25 * np.eye(2**n, dtype=flip.dtype)
        for name, sites, weight in [
            ("ZZ", grid_bonds((n,), periodic=True), -0.9),
            ("XX", [(1, 3)], 0.2),
            ("Z", [(2,)], -0.1),
            ("X", [(i,) for i in range(n)], -1.25),
        ]:
            b.add_term(name, sites, weight)
            for row in sites:
                factors = [np.eye(2)] * n
                for site, label in zip(row, name, strict=True):
                    factors[site] = ops[label]
                dense += weight * reduce(np.kron, factors)
        h = driver.get_hamiltonian(b.finalize(fermionic_ops=""))
        np.testing.assert_allclose(h.to_scipy_csr(chunk_size=3).toarray(), dense, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(h.as_linear_operator() @ np.eye(16)), dense, atol=1e-13
        )
        result = h.diagonalize(device=device, representation="matrix_free", k=2)
        np.testing.assert_allclose(
            result.eigenvalues.cpu(), np.linalg.eigvalsh(dense)[:2], rtol=0, atol=1e-10
        )
        x = h.index.unrank(torch.arange(16, device=device))

        def model(states):
            return states.sum(1, dtype=torch.float64) * (0.1 + 0.15j)

        psi = model(x).exp()
        expected = torch.as_tensor(dense, dtype=psi.dtype, device=device) @ psi / psi
        torch.testing.assert_close(local_energy(h, model, x), expected, rtol=0, atol=1e-12)


@devices
def test_external_ed_uses_the_same_prepared_rows_as_local_energy(device):
    class Field:
        space = Space([(Q(), Q())] * 3)
        dtype = torch.float64
        calls = 0
        capacity = 1

        def connections(self, x):
            offsets = torch.arange(len(x) + 1, device=x.device)
            values = x.new_full((len(x),), -0.5, dtype=self.dtype)
            return Connections(x[:, 0].double(), offsets, x ^ x.new_tensor([0, 0, 1]), values)

        def prepare_rows(self, *, device, execution):
            self.calls += 1
            shifts = torch.arange(3, device=device)

            def evaluate(x):
                assert x.device == device
                rows = self.connections(x)
                centers = (x << shifts).sum(1)
                packed = PackedConnections(
                    rows.diagonal, rows.row_offsets, centers ^ 4, rows.values
                )
                return PackedRows(centers, packed, 1)

            return PreparedRows(evaluate, capacity=self.capacity)

    class Trial(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.zeros((), dtype=torch.float64, device=device))

        def forward(self, rows):
            return self.theta * rows[:, 0].double()

    h = Field()
    x = torch.ones((3, 3), dtype=torch.int64, device=device)
    torch.testing.assert_close(
        local_energy(h, lambda y: y[:, 0].double(), x), x[:, 0] * 0.5, check_dtype=False
    )
    assert h.calls == 1
    for representation in ("csr", "matrix_free"):
        h.calls = 0
        for execution in ("torch", "auto"):
            result = exact.diagonalize(
                h, device=device, execution=execution, representation=representation
            )
            assert result.eigenvalues.item() == pytest.approx(-0.5, abs=1e-11, rel=0)
            assert h.calls == int(execution == "auto")
    for execution in ("torch", "auto"):
        h.calls = 0
        state = FullSumState(h.space, Trial(), execution=execution, chunk_size=3)
        energy, (grad,) = state.expect_and_grad(h)
        # <H> = sigmoid(2 theta) - 1/2 for a tilt on the first site.
        assert energy.item() == pytest.approx(0, abs=1e-13)
        assert grad.item() == pytest.approx(0.5, abs=1e-13)
        assert h.calls == int(execution == "auto")
    h.capacity = 128
    with pytest.raises(MemoryError, match="one complete matrix row"):
        FullSumState(h.space, Trial(), memory_budget_bytes=4096).expect(h)
    h.capacity = 0
    with pytest.raises(ValueError, match="capacity"):
        FullSumState(h.space, Trial()).expect(h)
    with pytest.raises(ValueError, match="capacity"):
        exact.diagonalize(h)
