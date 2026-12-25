"""Relative damping versus independent complex, weighted normal equations."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import SampleBatch
from nqs_torch.vqs._mc_state import MonteCarloEstimate


class Linear(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table
        self.theta = nn.Parameter(torch.ones_like(table[0].real))

    def forward(self, x):
        return (self.table[x[:, 0]] * self.theta).sum(1)


def check_relative(device, parallel):
    gen = torch.Generator().manual_seed(480)
    n, p = 9, 5
    j = torch.randn(n, p, dtype=torch.complex128, generator=gen).to(device)
    energy = torch.randn(n, dtype=torch.complex128, generator=gen).to(device)
    rows = torch.arange(n, device=device)
    w = (rows + 1).double() / 45
    mean = w @ energy.real + 1j * (w @ energy.imag)
    index = rows[parallel.rank :: parallel.size]
    estimate = MonteCarloEstimate(
        SampleBatch(index[:, None]), energy[index], w[index], mean, energy[index] - mean
    )
    centered = j - (w[:, None] * j).sum(0)
    g = ((centered.mH * w) @ centered).real
    rhs = 2 * ((centered.mH * w) @ energy).real
    expected = torch.linalg.solve(
        g + 0.23 * g.trace() / n * torch.eye(p, device=device, dtype=g.dtype), rhs
    )
    x = (w.sqrt()[:, None] * centered)[index]
    y = (2 * w.sqrt() * (energy - mean))[index]
    design = torch.cat((x.real, x.imag))
    tangent = SimpleNamespace(
        n_parameters=p,
        design_rows_local=len(design),
        residual_shape=(len(x),),
        design_matrix=lambda: design,
        matvec=lambda v: parallel.sum_(design.T @ (design @ v)),
    )
    for solver in (
        SR(0.23, damping_mode="relative"),
        SR(0.23, damping_mode="relative", solver="lsmr", tolerance=1e-11),
        MinSR(0.23, damping_mode="relative"),
        MatrixFreeSR(0.23, tolerance=1e-11, damping_mode="relative"),
    ):
        single = solver.direction(Linear(j), estimate, (rhs,), chunk_size=4, parallel=parallel)
        multi = solve_natural_gradient(
            solver,
            force=rhs,
            tangent=tangent,
            target=torch.cat((y.real, y.imag)),
            parallel=parallel,
        )
        for result in (single, multi):
            torch.testing.assert_close(result.direction, expected, rtol=1e-9, atol=1e-10)
        with pytest.raises(ValueError, match="damping_mode"):
            type(solver)(damping_mode="invalid")


def test_relative():
    check_relative("cpu", SampleParallel())


@pytest.mark.distributed
def test_relative_uneven_shards(distributed_device):
    check_relative(distributed_device, SampleParallel(dist.group.WORLD))


def check_groups(device, parallel):
    gen = torch.Generator().manual_seed(9)
    n, p = 7, 12
    x = torch.randn(n, p, generator=gen, dtype=torch.float64).to(device)
    y = torch.randn(n, generator=gen, dtype=torch.float64).to(device)
    local = slice(parallel.rank, None, parallel.size)
    tangent = SimpleNamespace(
        n_parameters=p,
        design_rows_local=len(x[local]),
        design_matrix=lambda: x[local],
        layout=SimpleNamespace(sizes=(3, 2, 7)),
    )

    def solve(groups):
        return solve_natural_gradient(
            SR(0.4, damping_mode="relative", layer_groups=groups),
            force=x.T @ y,
            tangent=tangent,
            target=y[local],
            parallel=parallel,
        )

    result = solve(((2, 0), (1,)))
    expected = x.new_empty(p)
    for cols in ([0, 1, 2, *range(5, 12)], [3, 4]):
        block = x[:, cols]
        g = block.T @ block
        expected[cols] = torch.linalg.solve(
            g + 0.4 * g.trace() / n * torch.eye(len(cols), device=device, dtype=g.dtype),
            block.T @ y,
        )
    torch.testing.assert_close(result.direction, expected, rtol=1e-9, atol=1e-10)
    for bad in (((0,), (0, 1, 2)), ((0,), (1,)), ((0, 1, 2), ()), ((0, 1, 2, 3),)):
        with pytest.raises(ValueError, match="layer_groups"):
            solve(bad)


def test_groups():
    check_groups("cpu", SampleParallel())


@pytest.mark.distributed
def test_groups_uneven_shards(distributed_device):
    check_groups(distributed_device, SampleParallel(dist.group.WORLD))


@pytest.mark.distributed
def test_factored_relative_trace(distributed_device, monkeypatch):
    from nqs_torch.gradient._log_derivatives import LogDerivatives
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.models import NNBF

    parallel = SampleParallel(dist.group.WORLD)
    torch.manual_seed(43)
    basis = [(Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",)))] * 5
    space = Space(basis, sector={0: 2})
    model = NNBF(space, hidden_sizes=(4,)).to(distributed_device)
    rows = torch.arange(9, device=distributed_device)
    x = space.index.unrank(rows)
    w = (rows.double() + 1) / 45
    values = rows.double().cos()
    mean = w @ values
    start, n = parallel.partition(len(x))
    shard = slice(start, start + n)
    est = MonteCarloEstimate(SampleBatch(x[shard]), values[shard], w[shard], mean)
    j = LogDerivatives(model, x, chunk_size=2).jacobian().real
    d = j - w @ j
    gram = (d.T * w) @ d
    rhs = 2 * (d.T * w) @ values
    gram.diagonal().add_(0.1 * gram.trace() / len(w))
    expected = torch.linalg.solve(gram, rhs)

    def fail(*args, **kwargs):
        pytest.fail("expected factored derivatives")

    monkeypatch.setattr(LogDerivatives, "jacobian", fail)
    for solver in (
        MinSR(0.1, damping_mode="relative"),
        MinSR(0.1, damping_mode="relative", gram_storage="sharded", solver="cg", tolerance=1e-10),
    ):
        result, force = solver._direction_with_force(model, est, chunk_size=2, parallel=parallel)
        torch.testing.assert_close(force, rhs, rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(result.direction, expected, rtol=1e-8, atol=1e-9)
