"""Selected-space projection versus independently sliced complex matrices."""

import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import SparseBasis, ci_vmc_gradient
from nqs_torch.sampler import SampleBatch
from nqs_torch.vqs import FullSumState

from ._dense import single_site


def _ci_matrix():
    return torch.tensor(
        [[1, 2j, 3, 4], [-2j, 5, 6, 7], [3, 6, 8, -1j], [4, 7, 1j, 9]], dtype=torch.complex128
    )


class Phased(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.theta = nn.Parameter(
            torch.tensor([0.1, -0.1, 0.4, 0.3], device=device, dtype=torch.float64)
        )

    def forward(self, x):
        a = self.theta[x[:, 0]]
        return torch.complex(a, 2 * a)


@pytest.mark.distributed
def test_selected_projection(distributed_device):
    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    matrix = _ci_matrix()
    h = single_site(matrix)
    model = Phased(device)
    keep = torch.tensor([3, 0, 2], device=device)

    def build(ids, cap=3):
        return FullSumState(
            h.space,
            model,
            configurations=ids[:, None],
            max_row_entries=cap,
            parallel=parallel,
            chunk_size=1,
        )

    state = build(keep)
    reduced = matrix.to(device)[keep][:, keep]
    for _ in range(2):
        e, (g,) = state.expect_and_grad(h)
        f = model(keep[:, None]).exp()
        ref = torch.vdot(f, reduced @ f) / torch.vdot(f, f)
        torch.testing.assert_close(e, ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            g, torch.autograd.grad(ref.real, model.theta)[0], rtol=1e-11, atol=1e-12
        )
        with torch.no_grad():
            model.theta.add_(g, alpha=-0.02)
    assert build(keep[:1]).expect(h).real.item() == pytest.approx(9)
    with pytest.raises(ValueError, match="distinct"):
        build(keep.repeat(2))
    _, count = parallel.partition(len(keep))
    # Empty shards receive the collective failure without visiting a local row.
    error = "max_row_entries" if count else "exceeded memory on another rank"
    with pytest.raises(MemoryError, match=error):
        build(keep, 1).expect(h)
    with pytest.raises(ValueError, match="differ"):
        build(keep if parallel.rank else keep.flip(0))


@pytest.mark.distributed
def test_ci_fit_and_moving_node(distributed_device):
    class Signed(Phased):
        def amplitude(self, x, *, log_scale):
            return self.theta[x[:, 0]] * torch.exp(-log_scale)

        def forward(self, x):
            return self.theta[x[:, 0]].to(torch.complex128).log()

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    h = single_site(torch.eye(4, dtype=torch.float64))
    support = torch.tensor([[2], [0], [1]], device=device)
    target = torch.tensor([1, -0.5, 1j], device=device, dtype=torch.complex128)
    for model in (Phased(device), Signed(device)):
        with torch.no_grad():
            model.theta[0] = 0
        state = FullSumState(
            h.space, model, parallel=parallel, configurations=support, max_row_entries=1
        )
        optim = torch.optim.SGD(model.parameters(), lr=0.005)
        for _ in range(3):
            loss, (grad,) = state.infidelity_and_grad(target * 3j)
            f = (
                model.amplitude(support, log_scale=torch.zeros((), device=device)).to(target)
                if isinstance(model, Signed)
                else model(support).exp()
            )
            ref = 1 - torch.vdot(f / f.norm(), target / target.norm()).abs().square()
            torch.testing.assert_close(loss, ref, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                grad, torch.autograd.grad(ref, model.theta)[0], rtol=1e-11, atol=1e-12
            )
            model.theta.grad = grad
            optim.step()
        with pytest.raises(ValueError, match="CI"):
            state.infidelity_and_grad(target * 0)


@pytest.mark.distributed
def test_train_ci_column(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    matrix = _ci_matrix()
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
