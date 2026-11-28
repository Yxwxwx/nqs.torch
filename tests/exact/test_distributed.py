"""Verify a single distributed eigenproblem against a full independent residual."""

import os
from datetime import timedelta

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


@pytest.mark.distributed
def test_row_sharded_ed_and_global_residual():
    device = torch.device("cpu")
    if os.environ.get("NQS_TEST_DIST_DEVICE") == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo", timeout=timedelta(seconds=45)
    )
    try:
        world = dist.get_world_size()
        for h in (binary_chain(11, False), binary_chain(13, True), binary_chain(5, True)):
            dense = torch.from_numpy(h.to_scipy_csr().toarray())
            reference = torch.linalg.eigvalsh(dense)[:2]
            for representation in ("csr", "matrix_free"):
                result = h.diagonalize(
                    k=2,
                    device=device,
                    representation=representation,
                    process_group=dist.group.WORLD,
                    tol=5e-11,
                )
                assert result.global_dimension == len(dense)
                assert (
                    len(result.eigenvectors) == result.basis_slice.stop - result.basis_slice.start
                )
                torch.testing.assert_close(result.eigenvalues.cpu(), reference, atol=3e-10, rtol=0)
                payload = (result.basis_slice, result.eigenvectors.cpu())
                blocks = [None] * world
                dist.all_gather_object(blocks, payload)
                cursor = 0
                for basis_slice, block in blocks:
                    assert basis_slice == slice(cursor, cursor + len(block))
                    cursor += len(block)
                vectors = torch.cat([block for _, block in blocks])
                residual = (dense @ vectors - vectors * result.eigenvalues.cpu()).norm(dim=0)
                gram = vectors.mH @ vectors
                torch.testing.assert_close(
                    residual, result.absolute_residuals.cpu(), atol=1e-13, rtol=0
                )
                torch.testing.assert_close(gram, torch.eye(2, dtype=h.dtype), atol=1e-10, rtol=0)
    finally:
        dist.destroy_process_group()


def test_ed_requires_initialized_process_group():
    h = binary_chain(5, False)
    with pytest.raises(RuntimeError, match="initialize torch.distributed"):
        h.diagonalize(process_group=object())
