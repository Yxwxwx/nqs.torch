"""Independent two-stage ridge fits, with a restart and unequal sample shards."""

from copy import deepcopy

import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.optimizer import SR, AdamSR, MinSR
from nqs_torch.sampler import SampleBatch
from nqs_torch.vqs._mc_state import MonteCarloEstimate


class Linear(nn.Module):
    def __init__(self, j):
        super().__init__()
        self.j = j
        self.a = nn.Parameter(j.new_zeros(2))
        self.b = nn.Parameter(j.new_zeros(3))

    def forward(self, x):
        return self.j[x[:, 0]] @ torch.cat((self.a, self.b))


def check(device, parallel, grouped):
    gen = torch.Generator().manual_seed(30)
    j = torch.randn(11, 5, generator=gen, dtype=torch.float64).to(device)
    e = torch.randn(11, generator=gen, dtype=torch.float64).to(device)
    rows = torch.arange(len(j), device=device)
    w = (rows.double() + 1) / 66
    x = w.sqrt()[:, None] * (j - w @ j)
    ids = rows[parallel.rank :: parallel.size]
    groups = ((0,), (1,)) if grouped else None
    solver = SR(0.12, layer_groups=groups)
    correction = (
        SR(0.23, layer_groups=groups, damping_mode="relative")
        if grouped
        else MinSR(0.23, damping_mode="relative")
    )

    def optimizer():
        return AdamSR(
            model.parameters(),
            lr=0.3,
            betas=(0.8, 0.9),
            max_norm=0.08,
            norm_delay=2,
            norm_decay_steps=5,
            vanilla=solver,
            correction=correction,
            rhs_scale=1.0,
        )

    model = Linear(j)
    opt = optimizer()
    theta = j.new_zeros(5)
    m, v = theta.clone(), theta.clone()
    estimate = None
    for step in range(1, 11):
        values = e.roll(step)
        mean = w @ values
        estimate = MonteCarloEstimate(SampleBatch(ids[:, None]), values[ids], w[ids], mean)
        y = w.sqrt() * (values - mean)
        direction = theta.new_empty(5)
        for part in (slice(2), slice(2, None)) if grouped else (slice(None),):
            z = x[:, part]
            eye = torch.eye(z.shape[1], device=device, dtype=j.dtype)
            first = torch.linalg.solve(z.T @ z + 0.12 * eye, z.T @ y)
            m[part] = 0.8 * m[part] + 0.2 * first
            v[part] = 0.9 * v[part] + 0.1 * first.square()
            avg = m[part] / (1 - 0.8**step)
            scale = 1 / ((v[part] / (1 - 0.9**step)) ** 0.25 + 1e-8)
            a = z * scale
            ridge = 0.23 * a.square().sum() / len(w)
            direction[part] = avg + scale * torch.linalg.solve(
                a.T @ a + ridge * eye, a.T @ (y - z @ avg)
            )
        opt.zero_grad()
        actual = opt.direction(model, estimate, None, chunk_size=3, parallel=parallel)
        torch.testing.assert_close(actual.direction, direction, atol=2e-10, rtol=2e-9)
        assert opt.param_groups[0]["update_step"] == step - 1
        model.a.grad, model.b.grad = actual.direction.split((2, 3))
        opt.step()
        with pytest.raises(RuntimeError, match="fresh solve"):
            opt.step()
        theta = theta - 0.3 * direction * min(
            1.0, (0.08 / (1 + max(step - 2, 0) / 5)) / float(direction.norm())
        )
        torch.testing.assert_close(torch.cat((model.a, model.b)), theta, atol=2e-10, rtol=2e-9)
        torch.testing.assert_close(opt.state[model.a]["exp_avg"], m[:2], atol=2e-10, rtol=2e-9)
        if step == 5:
            state = deepcopy(opt.state_dict())
            opt = optimizer()
            opt.load_state_dict(state)
    assert estimate is not None
    bad = MonteCarloEstimate(estimate.samples, estimate.values + 1j, w[ids], estimate.mean)
    with pytest.raises(ValueError, match="real log derivatives"):
        opt.direction(model, bad, None, chunk_size=3, parallel=parallel)
    with pytest.raises(RuntimeError, match="fresh solve"):
        opt.step()
    assert opt.param_groups[0]["update_step"] == 10


@pytest.mark.parametrize("grouped", [False, True])
def test_adamsr(grouped):
    check("cpu", SampleParallel(), grouped)


@pytest.mark.distributed
@pytest.mark.parametrize("grouped", [False, True])
def test_adamsr_distributed(distributed_device, grouped):
    check(distributed_device, SampleParallel(dist.group.WORLD), grouped)


@pytest.mark.distributed
def test_adamsr_vmc_resume(distributed_device, tmp_path):
    from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
    from nqs_torch.driver import VMC
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.sampler import ExactSampler
    from nqs_torch.vqs import MCState

    parallel = SampleParallel(dist.group.WORLD)
    space = Space([(Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",)))] * 4, sector={0: 2})
    path = parallel.broadcast_object(str(tmp_path / "adam.h5"))

    def diagonal(_h, _m, x, *, generator):
        return x[:, 0].double() + 0.5 * x[:, 1].double()

    def build():
        model = Linear(
            torch.arange(10, device=distributed_device, dtype=torch.float64).reshape(2, 5) / 10
        )
        state = MCState(
            model, ExactSampler(space), n_samples=48, parallel=parallel, chunk_size=8, seed=241
        )
        opt = AdamSR(model.parameters(), lr=0.025)
        return VMC(None, state=state, estimator=diagonal, optimizer=opt, preconditioner=opt)

    vmc = build()
    vmc.step()
    save_checkpoint(vmc, path, fingerprint="adam-test")
    vmc.step()
    resumed = build()
    load_checkpoint(resumed, path, fingerprint="adam-test")
    resumed.step()
    assert resumed.optimizer.param_groups[0]["update_step"] == 2
    for left, right in zip(
        vmc.state.model.parameters(), resumed.state.model.parameters(), strict=True
    ):
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)


@pytest.mark.distributed
def test_march_matches_primal_ridge(distributed_device):
    from nqs_torch.optimizer import MARCH

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    gen = torch.Generator().manual_seed(120)
    j = torch.randn(9, 5, generator=gen, dtype=torch.float64).to(device)
    e = torch.randn(9, generator=gen, dtype=torch.float64).to(device)
    rows = torch.arange(9, device=device)
    ids = rows[parallel.rank :: parallel.size]
    w = (rows.double() + 1) / 45
    x = w.sqrt()[:, None] * (j - w @ j)

    def build():
        return MARCH(model.parameters(), solver=MinSR(0.03), clip=2.0, norm_constraint=0.01)

    model = Linear(j)
    opt = build()
    m = j.new_zeros(5)
    theta = m.clone()
    v = torch.ones_like(m)
    for step in range(10):
        energy = e.roll(step)
        estimate = MonteCarloEstimate(SampleBatch(ids[:, None]), energy[ids], w[ids], w @ energy)
        y = w.sqrt() * (energy - w @ energy)
        direction = m + torch.linalg.solve(
            x.T @ x + 0.03 * (v + 1e-8).sqrt().diag(), x.T @ (y - x @ m)
        )
        v = (0.995 * v + (direction - m / 0.95).square()).clamp(0.5, 2)
        m = 0.95 * direction
        theta = theta - min(0.1, 0.01 / float(direction.square().sum())) * direction
        actual = opt.direction(model, estimate, None, chunk_size=5, parallel=parallel)
        torch.testing.assert_close(actual.direction, direction, rtol=1e-10, atol=1e-11)
        model.a.grad, model.b.grad = actual.direction.split((2, 3))
        opt.step()
        torch.testing.assert_close(torch.cat((model.a, model.b)), theta, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(opt.state[model.b]["exp_avg_sq"], v[2:], rtol=1e-10, atol=1e-11)
        if step == 4:
            cache = deepcopy(opt.state_dict())
            opt = build()
            opt.load_state_dict(cache)
