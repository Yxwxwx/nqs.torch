import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.optimizer import RayleighMatrices


@pytest.mark.distributed
def test_rayleigh_directions(distributed_device):
    par = SampleParallel(dist.group.WORLD)
    h = torch.diag(torch.arange(5, device=distributed_device, dtype=torch.float64))
    h[0, 1] = h[1, 0] = 0.25
    basis = torch.eye(5, device=h.device, dtype=h.dtype)
    basis[0, 1:] = 1.5
    rows = slice(par.rank, None, par.size)

    def project(x):
        return RayleighMatrices.from_actions(x[rows], (h @ x)[rows], parallel=par)

    problem = project(basis)
    torch.testing.assert_close(problem.hamiltonian, h)
    direction = problem.rgn(epsilon=2.0, delta=0.3, damping=0.02)
    expected = h[1:, 0] / 1.81
    torch.testing.assert_close(direction, expected)
    d = problem.linear_method(delta=0, xi=1)
    v = torch.cat((d.new_ones(1), -d))
    torch.testing.assert_close(h @ v, torch.linalg.eigvalsh(h)[0] * v, atol=1e-12, rtol=1e-12)
    for step in (direction, d):
        params = torch.nn.Parameter(torch.zeros_like(step))
        params.grad = step
        torch.optim.SGD([params], lr=1.0).step()
        psi = torch.cat((params.new_ones(1), params))
        assert psi @ h @ psi < 0
    with pytest.raises(MemoryError):
        RayleighMatrices.from_actions(basis, h, memory_budget_bytes=12)
    with pytest.raises(ValueError):
        project(basis * 0)
    with pytest.raises(ValueError):
        problem.rgn(epsilon=-1)
