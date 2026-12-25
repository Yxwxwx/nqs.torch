"""Independent FP64 augmented ridge solve with nonzero warm start."""

import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.optimizer.solver import lsmr


def check(device, parallel):
    gen = torch.Generator().manual_seed(50)
    a = torch.randn(17, 6, generator=gen, dtype=torch.float64).to(device)
    y = torch.randn(17, generator=gen, dtype=torch.float64).to(device)
    a[:, 3] = a[:, 0] + 1e-8 * a[:, 3]
    x0 = torch.arange(6, device=device, dtype=a.dtype)
    original = x0.clone()
    shard = slice(parallel.rank, None, parallel.size)
    matrix = torch.cat((a, 0.5 * torch.eye(6, dtype=a.dtype, device=device)))
    expected = torch.linalg.lstsq(matrix, torch.cat((y, y.new_zeros(6))), driver="gels").solution

    def solve(start, steps=40):
        return lsmr(
            a[shard].mv,
            lambda u: parallel.sum_(a[shard].T @ u),
            y[shard],
            initial_guess=start,
            parallel=parallel,
            diag_shift=0.25,
            tolerance=1e-10,
            max_steps=steps,
        )

    for start in (None, x0, expected):
        result = solve(start)
        torch.testing.assert_close(result.direction, expected, rtol=1e-8, atol=1e-9)
        assert result.residual <= 1e-10
        if start is expected:
            assert result.iterations == 0
    torch.testing.assert_close(x0, original, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="LSMR failed"):
        solve(x0, steps=1)


def test_lsmr():
    check("cpu", SampleParallel())


@pytest.mark.distributed
def test_distributed_lsmr(distributed_device):
    check(distributed_device, SampleParallel(dist.group.WORLD))
