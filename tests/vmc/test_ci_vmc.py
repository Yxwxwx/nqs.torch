import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import SparseBasis, ci_vmc_gradient
from nqs_torch.sampler import SampleBatch

from .test_core import single_site
from .test_selected import Phased


@pytest.mark.distributed
def test_train_ci_column(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    matrix = torch.tensor(
        [[1, 2j, 3, 4], [-2j, 5, 6, 7], [3, 6, 8, -1j], [4, 7, 1j, 9]], dtype=torch.complex128
    )
    h = single_site(matrix)
    model = Phased(distributed_device)
    x = torch.arange(4, device=distributed_device)[:, None]
    ci = SparseBasis.from_arrays(h.space, x[:1], torch.ones(1, device=x.device))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    ids = slice(parallel.rank, None, parallel.size)
    for _ in range(3):
        psi = model(x).exp()
        batch = SampleBatch(x[ids], weights=psi[ids].detach().abs().square())
        r, (g,) = ci_vmc_gradient(h, model, batch, ci, parallel=parallel, chunk_size=1)
        # Orthogonalize exactly against determinant zero.
        q = torch.eye(4, device=x.device, dtype=psi.dtype)[:, :2].clone()
        q[:, 1] = torch.cat((psi.new_zeros(1), psi[1:] / psi[1:].norm()))
        energy = torch.linalg.eigvalsh(q.mH @ matrix.to(x.device) @ q)[0]
        torch.testing.assert_close(energy, r.energies[0], atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(
            g, torch.autograd.grad(energy, model.theta)[0], atol=1e-10, rtol=1e-10
        )
        model.theta.grad = g
        opt.step()
