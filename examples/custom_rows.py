"""Register packed Hamiltonian rows and a shared wavefunction transform for a spin chain.

    python examples/custom_rows.py
    torchrun --standalone --nproc-per-node=2 examples/custom_rows.py

The small enumerable space lets us check complex bra rows and two stochastic
reconfiguration solvers against analytic expressions before one sampled VMC step.
"""

import os

import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.hamiltonian import (
    Connections,
    PackedRows,
    PaddedConnections,
    PreparedRows,
    prepare_rows,
)
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import apply_operator, local_energy
from nqs_torch.models import StateCollection
from nqs_torch.optimizer import SR, MinSR
from nqs_torch.sampler import ExactSampler, SampleBatch
from nqs_torch.vqs import MCState
from nqs_torch.wavefunction import shared_log_values


def spins(x):
    return 1.0 - 2.0 * x


class Chain:
    """H = -sum ZZ - 0.4 sum X + 0.2 sum Y with periodic boundaries."""

    dtype = torch.complex128

    def __init__(self, sites):
        self.space = Space([[Q(), Q()]] * sites)

    def elements(self, x):
        z = spins(x)
        return -(z * z.roll(1, 1)).sum(1), -0.4 - 0.2j * z

    def connections(self, x):
        b, n = x.shape
        diag, values = self.elements(x)
        targets = x[:, None, :] ^ torch.eye(n, dtype=x.dtype, device=x.device)
        offsets = n * torch.arange(b + 1, device=x.device)
        return Connections(diag, offsets, targets.flatten(0, 1), values.flatten())


@prepare_rows.register(Chain)
def packed(h, *, device, execution):
    n = len(h.space.dims)
    if n > 64:
        return None
    mask = 1 << torch.arange(n, device=device)

    def evaluate(x):
        keys = (x * mask).sum(1)
        diag, values = h.elements(x)
        return PackedRows(keys, PaddedConnections(diag, keys[:, None] ^ mask, values), 1)

    return PreparedRows(evaluate, capacity=n)


class Product(nn.Module):
    def __init__(self, theta):
        super().__init__()
        self.theta = nn.Parameter(theta)

    def forward(self, x):
        return (spins(x) @ self.theta) * (1 + 0.5j)


@shared_log_values.register(Product)
def share(head, x, *, cache):
    if spins not in cache:
        cache[spins] = spins(x)
    return (cache[spins] @ head.theta) * (1 + 0.5j)


def calculate(device, workers):
    # A. Define a 10-spin complex Pauli ring and a 4-head product-state family.
    n = 10
    h = Chain(n)
    theta = 0.1 * torch.arange(n * 4, device=device, dtype=torch.float64).sin().view(n, 4)
    heads = [Product(p.clone()) for p in theta.T]
    family = StateCollection(heads)
    model = heads[0]
    states = torch.arange(1 << n, device=device)
    x = (states[:, None] >> torch.arange(n, device=device)) & 1
    part = slice(workers.rank, None, workers.size)

    # B. Verify packed operator rows against closed-form ratios exp(-2 z_i theta_i (1 + 0.5j)).
    z = (-1.0) ** x
    jac = z * (1 + 0.5j)
    psi = (jac @ theta.to(jac.dtype)).exp()
    ratios = (-2 * jac[:, :, None] * theta).exp()
    e = -(z * z.roll(-1, 1)).sum(1, keepdim=True) - ((0.4 + 0.2j * z[:, :, None]) * ratios).sum(1)
    with torch.no_grad():
        torch.testing.assert_close(family(x).exp(), psi, atol=1e-12, rtol=1e-12)
        for mode in ("auto", "torch"):
            y = apply_operator(h, family, x[part], execution=mode)
            u = local_energy(h, model, x[part], execution=mode)
            torch.testing.assert_close(y, (e * psi)[part], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(u, e[part, 0], atol=1e-12, rtol=1e-12)

    # C. Compare distributed SR and MinSR directions with an explicit full-space covariance.
    w = psi[:, 0].abs().square()
    w /= w.sum()
    de = e[:, 0] - (w * e[:, 0]).sum()
    centered = jac - (w[:, None] * jac).sum(0)
    rhs = 2 * (centered.mH @ (w * de)).real
    metric = (centered.mH @ (w[:, None] * centered)).real
    reference = torch.linalg.solve(metric + 0.08 * torch.eye(n, device=device), rhs)
    state = MCState(
        ExactSampler(h.space), model, n_samples=512, seed=42, parallel=workers, memory=None
    )
    estimate = state.estimate(h, samples=SampleBatch(x[part], weights=w[part]))
    mean, grad = state.expectation_gradient(estimate)
    torch.testing.assert_close(grad[0], rhs, atol=1e-11, rtol=1e-11)
    for solver in (SR(0.08), MinSR(0.08)):
        result = solver.direction(model, estimate, grad, chunk_size=256, parallel=workers)
        torch.testing.assert_close(result.direction, reference, atol=1e-10, rtol=1e-10)

    # D. Run one sampled VMC update with MinSR.
    vmc = VMC(
        h,
        state=state,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        preconditioner=MinSR(0.08),
    )
    step = vmc.step()
    assert step.iteration == 1 and not torch.equal(model.theta, theta[:, 0])
    if workers.rank == 0:
        print(f"Exact energy {mean.real.item():.9f}, sampled energy {step.energy.real:.9f}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    cuda = torch.cuda.is_available()
    device = (
        torch.device("cuda", int(os.getenv("LOCAL_RANK", "0"))) if cuda else torch.device("cpu")
    )
    if cuda:
        torch.cuda.set_device(device)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        calculate(device, SampleParallel(dist.group.WORLD))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
