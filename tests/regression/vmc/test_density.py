"""Spin-resolved measurements against independent bit-string Fock operators."""

import numpy as np
import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import (
    OneBodyOperator,
    SpinCorrelationOperator,
    SpinSquaredOperator,
    audit_subspace,
    reference_overlap,
)
from nqs_torch.sampler import ExactSum, MeasureBatch
from tests._fixtures.dense import _DenseOp, _TableState
from tests._fixtures.spin import _sector, _sz


def _annihilation(x):
    # Interleaved Fock strings in the full one-particle removal space.
    sites = x.shape[1]
    c = np.zeros((2, sites, 1 << (2 * sites), len(x)))
    for j, row in enumerate(x.tolist()):
        z = sum(t << (2 * i) for i, t in enumerate(row))
        for k in range(2 * sites):
            bit = 1 << k
            if z & bit:
                c[k % 2, k // 2, z ^ bit, j] = (-1) ** ((z & (bit - 1)).bit_count())
    return c


def _compare(device, parallel):
    space = _sz(3, 3, 1)
    x = _sector(space)
    n = len(x)
    rng = np.random.default_rng(47)
    v = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    h = _DenseOp(space, np.diag(np.arange(n, dtype=float) ** 2))
    f = [_TableState(space, a.real, a.imag).to(device) for a in v.T]
    matrix = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    ops = dict(
        alpha=OneBodyOperator(space, matrix, spin="alpha"),
        total=OneBodyOperator(space, matrix),
        A=SpinSquaredOperator(space, orbitals=[0, 1]),
        B=SpinSquaredOperator(space, orbitals=[2]),
        AB=SpinCorrelationOperator(space, [0, 1], [2]),
        S=SpinSquaredOperator(space),
    )
    # Exact enumeration and a duplicated, nonuniform measure with a zero-mass row.
    ids = torch.arange(n).repeat_interleave(2)
    mass = torch.arange(1, n + 1, dtype=torch.float64)
    # Place the entire sampling law on one worker, including the empty-rank path.
    sl = slice(0, len(ids) if parallel.rank == 0 else 0)
    w = mass[ids]
    w[:2] = w[:2] * 2
    w[0] = 0
    batch = MeasureBatch(x[ids[sl]], mass[ids[sl]].log(), weights=w[sl])
    tilted = MeasureBatch(x[ids[sl]], mass[ids[sl]].log(), weights=w[sl] * mass[ids[sl]])
    exact = None
    for sample in (ExactSum(), batch, tilted):
        result = audit_subspace(
            h,
            states=f,
            sampling=sample,
            measure_one_rdm=True,
            observables=ops,
            retain_observations=True,
            parallel=parallel,
            chunk_size=7,
            seed=13,
        )
        est = result.estimate
        assert (
            est.observations is not None and est.log_scales is not None and est.one_rdm is not None
        )
        rdm = est.one_rdm
        psi = (v * np.exp(-est.log_scales.cpu().numpy())) @ est.eigenvectors.cpu().numpy()
        law = mass.numpy() if sample is tilted else np.ones(n)
        psi /= np.sqrt(law @ abs(psi) ** 2)
        c = _annihilation(x)
        expected = np.einsum("sqdi,spdj->ijspq", (c @ (law[:, None] * psi)).conj(), c @ psi)
        actual = rdm.transitions.cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)
        if exact is None:
            exact = actual
        elif sample is batch:
            np.testing.assert_allclose(abs(actual), abs(exact), atol=2e-11)
        np.testing.assert_allclose(
            rdm.spin_resolved.cpu().numpy().trace(axis1=-2, axis2=-1), [[2, 1]] * 3, atol=1e-12
        )
        for key, target in (("alpha", expected[:, :, 0]), ("total", expected.sum(2))):
            np.testing.assert_allclose(
                est.observables[key].cpu(), np.einsum("pq,ijqp->ij", matrix, target), atol=1e-11
            )
        val = est.observables
        torch.testing.assert_close(
            val["A"] + val["B"] + 2 * val["AB"], val["S"], rtol=1e-11, atol=1e-11
        )
        basis = rdm.natural_orbitals
        torch.testing.assert_close(
            (basis * rdm.natural_occupations[:, None, :]) @ basis.mH,
            (rdm.spatial + rdm.spatial.mH) / 2,
        )
        indices = space.index.rank(est.observations.batch.configurations)
        raw = torch.tensor(psi, device=device)[indices]
        # A single external column and two nonorthogonal reference vectors.
        if sample is tilted:
            with pytest.raises(ValueError, match="rank deficient"):
                reference_overlap(est, raw[:, [0, 0]], parallel=parallel)
        op = reference_overlap(est, raw[:, [2]] * 1e180, parallel=parallel)
        torch.testing.assert_close(op.overlap_squared, raw.real.new_tensor([[0, 0, 1]]))
        overlap = reference_overlap(
            est, torch.stack((raw[:, 0], raw[:, 0] + 1j * raw[:, 1]), 1), parallel=parallel
        )
        torch.testing.assert_close(overlap.principal_cosines, raw.real.new_ones(2))
        torch.testing.assert_close(overlap.captured_weight, raw.real.new_ones(2))
        torch.testing.assert_close(
            overlap.overlap_squared, raw.real.new_tensor([[1, 0, 0], [0.5, 0.5, 0]])
        )


def test_density_and_reference_overlaps():
    _compare(torch.device("cpu"), SampleParallel())
    space = _sz(3, 3, 1)
    for bad in ([], [1, 1], [3], [-1, 0]):
        with pytest.raises(ValueError, match="orbital"):
            SpinSquaredOperator(space, orbitals=bad)


@pytest.mark.distributed
def test_density_empty_worker(distributed_device):
    _compare(distributed_device, SampleParallel(torch.distributed.group.WORLD))
