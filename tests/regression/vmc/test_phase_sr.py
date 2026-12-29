"""Independent checks of amplitude and phase forces in real coordinates."""

import pytest
import torch
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.objective import autoregressive_loss
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR
from nqs_torch.sampler import SampleBatch
from nqs_torch.vqs._mc_state import MonteCarloEstimate


class Linear(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table
        self.theta = nn.Parameter(torch.ones_like(table[0].real))

    def forward(self, x):
        return (self.table[x[:, 0]] * self.theta).sum(1)


def check_sr(device):
    generator = torch.Generator().manual_seed(25)
    j = torch.randn(7, 4, dtype=torch.complex128, generator=generator).to(device)
    e = torch.randn(7, dtype=torch.complex128, generator=generator).to(device)
    x = torch.arange(7, device=device)[:, None]
    w = (x.flatten() + 1).double() / 28
    mean = (w * e).sum()
    est = MonteCarloEstimate(SampleBatch(x), e, w, mean, e - mean)
    for shared in (True, False):
        if not shared:
            j[:, :2].imag.zero_()
            j[:, 2:].real.zero_()
        model = Linear(j)
        d = j - (w[:, None] * j).sum(0)
        metric = ((d.mH * w) @ d).real
        rhs = 2 * ((d.mH * w) @ (e.real + 2.5j * e.imag)).real
        expected = torch.linalg.solve(metric + 0.125 * torch.eye(4, device=device), rhs)
        for solver in (
            SR(0.125, phase_scale=2.5),
            MinSR(0.125, phase_scale=2.5),
            MatrixFreeSR(0.125, phase_scale=2.5, tolerance=1e-10),
        ):
            parallel = SampleParallel()
            raw = (2 * ((d.mH * w) @ e).real,)
            result = solver.direction(model, est, raw, chunk_size=3, parallel=parallel)
            torch.testing.assert_close(result.direction, expected, atol=1e-9, rtol=1e-9)
            fused = solver._direction_with_force(model, est, chunk_size=3, parallel=parallel)
            assert fused is not None
            torch.testing.assert_close(fused[0].direction, expected, atol=1e-9, rtol=1e-9)
            torch.testing.assert_close(fused[1], rhs, atol=1e-10, rtol=1e-10)


def test_phase_target():
    check_sr("cpu")
    for solver in (SR, MinSR, MatrixFreeSR):
        for value in (0, -1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="phase_scale"):
                solver(phase_scale=value)


@pytest.mark.gpu
def test_phase_target_cuda():
    check_sr("cuda")


def test_sparse_teacher_phase_and_normalization():
    x = torch.arange(4)[:, None]
    c = torch.tensor([1.0, -2.0, 1j, 0.0], dtype=torch.complex128)
    model = Linear((c / c.norm()).log()[:, None])
    for multiplier in (1e-220, 1.0e200j, -2):
        loss = autoregressive_loss(model, x, c * multiplier)
        assert abs(loss.item()) < 1e-14
    with pytest.raises(ValueError, match="distinct"):
        autoregressive_loss(model, x[[0, 0]], c[:2])
    with pytest.raises(ValueError, match="nonzero"):
        autoregressive_loss(model, x, torch.zeros_like(c))
    with pytest.raises(ValueError, match="support"):
        autoregressive_loss(model, x, torch.ones_like(c))
    model = Linear(torch.zeros(4, 1, dtype=torch.complex128) + 0.5j * x)
    # A common shift of every phase cannot change the loss.
    loss = autoregressive_loss(model, x, c)
    loss.backward()
    assert model.theta.grad is not None and model.theta.grad.abs().item() > 1e-3
    model.table += 1.4j
    torch.testing.assert_close(autoregressive_loss(model, x, c), loss)


def check_direct(device):
    from nqs_torch.estimator import direct_energy_gradient
    from nqs_torch.hamiltonian import Connections

    generator = torch.Generator().manual_seed(239)
    h = torch.randn(6, 6, generator=generator, dtype=torch.complex128).to(device)
    h = h + h.mH
    table = 0.25 * torch.randn(6, 3, generator=generator, dtype=torch.complex128).to(device)
    table[-1] = 0
    x = torch.arange(5, device=device)[:, None]

    class Rows:
        def connections(self, batch):
            r = batch[:, 0]
            col = torch.arange(6, device=device).expand(len(batch), -1)
            col = col[col != r[:, None]]
            return Connections(
                h[r, r],
                torch.arange(len(r) + 1, device=device) * 5,
                col[:, None],
                h[r.repeat_interleave(5), col],
            )

    class Node(Linear):
        def forward(self, x):
            return super().forward(x).masked_fill(x[:, 0] == 5, -torch.inf)

    model = Node(table)
    psi = torch.cat((model(x).exp(), table.new_zeros(1)))
    energy = (psi.conj() @ (h @ psi)).real / psi.abs().square().sum()
    (exact,) = torch.autograd.grad(energy, model.theta)
    counts = x[:, 0] + 1
    batch = SampleBatch(x, weights=psi[:-1].abs().square().detach() / counts, counts=counts)
    for chunk in (2, 64):
        mean, (actual,) = direct_energy_gradient(Rows(), model, batch, chunk_size=chunk)
        torch.testing.assert_close(mean, energy.to(mean), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(actual, exact, atol=1e-12, rtol=1e-12)
    assert model.theta.grad is None
    full = torch.arange(6, device=device)[:, None]
    smooth = Linear(table)
    psi = smooth(full).exp()
    rayleigh = (psi.conj() @ (h @ psi)).real / psi.abs().square().sum()
    (exact,) = torch.autograd.grad(rayleigh, smooth.theta)
    _, (actual,) = direct_energy_gradient(
        Rows(), smooth, SampleBatch(full, weights=psi.abs().square()), chunk_size=5
    )
    torch.testing.assert_close(actual, exact, atol=1e-12, rtol=1e-12)


def test_direct_shared_complex():
    check_direct("cpu")


@pytest.mark.gpu
def test_direct_shared_complex_cuda():
    check_direct("cuda")


@pytest.mark.distributed
def test_global_phase_force_with_empty_rank(distributed_device):
    import torch.distributed as dist

    from nqs_torch.estimator import direct_energy_gradient
    from tests._fixtures.dense import single_site

    device = distributed_device
    ranks = SampleParallel(dist.group.WORLD)
    generator = torch.Generator().manual_seed(987)
    h = torch.randn(5, 5, generator=generator, dtype=torch.complex128)
    H = single_site(h + h.mH)
    model = Linear(torch.randn(5, 3, generator=generator, dtype=torch.complex128).to(device))
    x = torch.arange(5, device=device)[:, None]
    which = (x[:, 0] % (ranks.size - 1)) == ranks.rank
    prob = (2 * model(x).real.detach()).softmax(0)
    expected = direct_energy_gradient(H, model, SampleBatch(x, weights=prob))
    actual = direct_energy_gradient(
        H, model, SampleBatch(x[which], weights=prob[which]), parallel=ranks
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    values = h[:, 0].to(device)
    mean = (prob * values).sum()

    def direction(rows, parallel):
        estimate = MonteCarloEstimate(
            SampleBatch(x[rows]), values[rows], prob[rows], mean, values[rows] - mean
        )
        result = MinSR(0.1, phase_scale=3.0)._direction_with_force(
            model, estimate, chunk_size=2, parallel=parallel
        )
        assert result is not None
        return result[0].direction, result[1]

    torch.testing.assert_close(
        direction(which, ranks), direction(slice(None), SampleParallel()), atol=1e-11, rtol=1e-11
    )
