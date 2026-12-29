"""Verify a single distributed eigenproblem against a full independent residual."""

from unittest.mock import sentinel

import numpy as np
import pytest
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver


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
