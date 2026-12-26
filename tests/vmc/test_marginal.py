"""Independent inclusion probabilities, row gauges and marginal fit limits."""

import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.objective._marginal import marginal_rows


@pytest.mark.distributed
def test_weakly_mixed_columns(distributed_device):
    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    # Almost separate supports give a very slow fixed-point contraction.
    f = torch.tensor(
        [[1, 0], [0, 2], [1.1, 0.02j], [0.03, 1.6]], device=device, dtype=torch.complex128
    )
    pairs = torch.combinations(torch.arange(4, device=device))
    prob = torch.linalg.det(f[pairs]).abs().square()
    prob /= prob.sum()
    hv = torch.roll(f, 1, 0) + torch.roll(f, -1, 0)
    part = slice(parallel.rank, None, parallel.size)
    ids = pairs[part]
    offsets = f.real.new_tensor([125.0, -104.0]) * torch.arange(len(ids), device=device)[:, None]
    scales = offsets[:, None, :] + f.real.new_tensor([-300.0, 260.0])[None, :, None]
    a, b, gauge, info = marginal_rows(
        f[ids] * (-scales).exp(), hv[ids] * (-scales).exp(), scales, offsets, prob[part], parallel
    )
    assert info["marginal_iterations"] < 32
    assert info["marginal_residual"] <= 1e-11
    torch.testing.assert_close(a, f[ids.flatten()] * (-gauge).exp(), atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(b, hv[ids.flatten()] * (-gauge).exp(), atol=1e-11, rtol=1e-11)
    gram = parallel.sum_(a.mH @ a)
    ham = parallel.sum_(a.mH @ b)
    scale = gram.trace() / f.abs().square().sum()
    torch.testing.assert_close(gram / scale, f.mH @ f, atol=2e-8, rtol=2e-8)
    torch.testing.assert_close(ham / scale, f.mH @ hv, atol=2e-8, rtol=2e-8)


@pytest.mark.distributed
def test_marginal_fit_workspace(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    for k in (1, 17):
        # For orthogonal rows the solution includes every row exactly once.
        a = torch.eye(k, dtype=torch.float64, device=distributed_device)[None]
        mass = a.new_tensor([1 / parallel.size])
        result, _, _, _ = marginal_rows(a, a, a.new_zeros(k), None, mass, parallel)
        torch.testing.assert_close(parallel.sum_(result.T @ result), a[0])
        if k > 1:
            a[0, 0] = a[0, 1]
            with pytest.raises(ValueError, match="invalid"):
                marginal_rows(a, a, a.new_zeros(k), None, mass, parallel)
