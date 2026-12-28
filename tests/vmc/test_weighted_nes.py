"""Weighted physical roots versus an independent differentiable QR/Ritz solve."""

import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState

from . import required


class Head(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.table = nn.Parameter(torch.view_as_real(v).clone())

    def amplitude(self, x, *, log_scale=0.0):
        return (
            torch.view_as_complex(self.table)[x[:, 0]]
            * torch.as_tensor(-log_scale, device=x.device).exp()
        )

    def forward(self, x):
        return self.amplitude(x).log()


class Dense:
    def __init__(self, space, h):
        self.space, self.h, self.dtype = space, h, h.dtype

    def connections(self, x, *, execution="auto"):
        i = x[:, 0]
        ids = torch.arange(len(self.h), device=x.device)
        j = ids.expand(len(i), -1)[ids != i[:, None]].reshape(len(i), len(ids) - 1)
        return Connections(
            self.h[i, i],
            torch.arange(len(i) + 1, device=x.device) * (len(ids) - 1),
            j.reshape(-1, 1),
            self.h[i[:, None], j].flatten(),
        )


def fixture(device):
    space = Space([[Q(groups=())] * 4])
    gen = torch.Generator().manual_seed(4321)
    a = torch.randn(4, 4, generator=gen, dtype=torch.complex128).to(device)
    f = torch.randn(4, 2, generator=gen, dtype=torch.complex128).to(device)
    return space, a + a.mH, f


def check(device, parallel):
    space, h, f = fixture(device)
    w = h.real.new_tensor([2.0, 0.75])
    objective = NES(root_weights=w.tolist(), energy_reduction="mean")
    for node in (False, True):
        if node:
            f[1] = f[0]
        model = StateCollection([Head(v) for v in f.T])
        ids = torch.arange(4, device=device)
        q = torch.linalg.qr(model.amplitude(ids[:, None])).Q
        roots = torch.linalg.eigvalsh(q.mH @ h @ q)
        value = roots @ w / 2
        expected = torch.cat(
            [v.flatten() for v in torch.autograd.grad(value, tuple(model.parameters()))]
        )
        for mode in ["exact", "guided"] if node else ["exact", "born", "guided"]:
            assert mode in ("exact", "born", "guided")
            state = MultiState(
                space,
                model=model,
                sampling=ExactSum() if mode == "exact" else NESMetropolis(mode=mode),
                n_samples=16,
                parallel=parallel,
            )
            if mode != "exact":
                pairs = torch.cartesian_prod(ids, ids)
                mass = (
                    torch.linalg.det(f[pairs]).abs().square()
                    if mode == "born"
                    else 1.0 + ids.double()[pairs[:, 0]]
                )
                keep = mass > 1e-22
                if parallel.rank:
                    keep[:] = False
                state.set_fixed_batch(
                    TupleBatch(pairs[keep, :, None], mass[keep].log(), weights=mass[keep])
                )
            ev = objective.evaluate(Dense(space, h), state, need_tangent=True, diagnostics=False)
            torch.testing.assert_close(ev.loss, value, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(ev.force, expected, atol=1e-9, rtol=1e-9)
            assert ev.tangent is not None and ev.target is not None
            x = ev.tangent.design_matrix()
            torch.testing.assert_close(
                parallel.sum_(x.T @ ev.target), expected, atol=1e-9, rtol=1e-9
            )
            torch.testing.assert_close(
                ev.tangent.adjoint_euclidean(ev.target), expected, atol=1e-9, rtol=1e-9
            )
            if parallel.size == 1:
                direction = solve_natural_gradient(
                    MinSR(diag_shift=0.03), force=ev.force, tangent=ev.tangent, target=ev.target
                ).direction
                torch.testing.assert_close(
                    direction,
                    torch.linalg.solve(
                        x.T @ x + 0.03 * torch.eye(x.shape[1], dtype=x.dtype, device=device),
                        expected,
                    ),
                    atol=1e-9,
                    rtol=1e-9,
                )


def test_weighted_nes():
    check(torch.device("cpu"), SampleParallel())


@pytest.mark.distributed
def test_weighted_nes_empty_rank(distributed_device):
    check(distributed_device, SampleParallel(dist.group.WORLD))


def test_ordered_root_contract():
    for bad in [(), (0,), (-1,), (True,), (1j,), (float("nan"),)]:
        with pytest.raises(ValueError):
            NES(root_weights=bad)
    space, h, f = fixture("cpu")

    def run(weights, table=f, op=h):
        state = MultiState(
            space, model=StateCollection([Head(v) for v in table.T]), sampling=ExactSum()
        )
        return NES(root_weights=weights).evaluate(Dense(space, op), state)

    with pytest.raises(ValueError, match="one entry"):
        run((1.0,))
    torch.testing.assert_close(run(None).force, run((1, 1)).force, atol=0, rtol=0)
    weights = (2.0, 0.75)
    a = run(weights)
    transform = h.new_tensor([[2.0, 1j], [-0.3, 0.7]])
    torch.testing.assert_close(run(weights, f @ transform).loss, a.loss)
    shifted = run(weights, op=h + 3 * torch.eye(4, dtype=h.dtype))
    torch.testing.assert_close(shifted.loss, a.loss + 3 * sum(weights))
    torch.testing.assert_close(shifted.force, a.force)
    with pytest.raises(ValueError, match="unresolved"):
        run(weights, op=h * 1e-14)


def test_weighted_checkpoint_and_rollback(tmp_path):
    from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
    from nqs_torch.driver import ExcitedVMC

    space, h, f = fixture("cpu")

    def build(weights=(1.5, 0.75)):
        model = StateCollection([Head(v) for v in f.T])
        return ExcitedVMC(
            Dense(space, h),
            state=MultiState(space, model=model, sampling=ExactSum()),
            objective=NES(root_weights=weights),
            optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
            preconditioner=MinSR(diag_shift=0.02),
        )

    driver = build()
    for _ in range(7):
        driver.step()
    path = tmp_path / "nes.h5"
    save_checkpoint(driver, path, fingerprint="tiny")
    with pytest.raises(ValueError):
        load_checkpoint(build((1.25, 0.75)), path, fingerprint="tiny")
    other = build()
    load_checkpoint(other, path, fingerprint="tiny")
    for _ in range(13):
        driver.step()
        other.step()
    assert other.iteration == driver.iteration == 20
    torch.testing.assert_close(
        other.state.model.state_dict(), driver.state.model.state_dict(), atol=0, rtol=0
    )
    old = [p.detach().clone() for p in other.state.model.parameters()]
    other.H = Dense(space, h * 0.0)
    with pytest.raises(ValueError, match="unresolved"):
        other.step()
    assert other.iteration == 20
    torch.testing.assert_close(list(other.state.model.parameters()), old, atol=0, rtol=0)


@pytest.mark.distributed
def test_real_weighted_roots(distributed_device):
    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    space, h, _ = fixture(device)
    h = h.real.contiguous()
    gen = torch.Generator().manual_seed(11)
    table = torch.randn(4, 4, dtype=h.dtype, generator=gen).to(device)

    class RealHead(nn.Module):
        real_amplitudes = True

        def __init__(self, v):
            super().__init__()
            self.v = nn.Parameter(v.clone())

        def amplitude(self, x, *, log_scale=0.0):
            return self.v[x[:, 0]] * torch.as_tensor(-log_scale, device=device).exp()

        def forward(self, x):
            return self.amplitude(x).to(torch.complex128).log()

    for k in (1, 3, 4):
        model = StateCollection([RealHead(v) for v in table.T[:k]])
        state = MultiState(space, model=model, sampling=ExactSum(), parallel=parallel)
        op = Dense(space, h)
        weights = [1.5, 1.0, 0.75, 0.25][:k]
        ev = NES(root_weights=weights).evaluate(op, state, need_tangent=True)
        assert ev.tangent is not None and ev.target is not None
        x = ev.tangent.design_matrix()
        v = torch.arange(1.0, len(ev.force) + 1, device=device, dtype=h.dtype)
        torch.testing.assert_close(ev.tangent.jvp(v).flatten(), x @ v, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(parallel.sum_(x.T @ ev.target), ev.force, atol=1e-9, rtol=1e-9)
        if k == len(table):
            # Every full-rank square table spans the whole space, hence its Ritz roots are fixed.
            torch.testing.assert_close(ev.force, torch.zeros_like(ev.force), atol=2e-12, rtol=0)

        def ritz(dt):
            q = torch.linalg.qr(table[:, :k] + dt * v.view(k, 4).T).Q
            return torch.linalg.eigvalsh(q.T @ h @ q)

        w = h.new_tensor(weights)
        torch.testing.assert_close(ev.physical_energy, ritz(0).sum(), atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(ev.loss, ritz(0) @ w, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            ev.force @ v, (ritz(1e-6) - ritz(-1e-6)) @ w / 2e-6, atol=1e-7, rtol=1e-7
        )
        doubled = NES(root_weights=2 * w).evaluate(op, state, need_tangent=True)
        torch.testing.assert_close(doubled.force, 2 * ev.force)
        assert doubled.tangent is not None
        torch.testing.assert_close(doubled.tangent.design_matrix(), x)


@pytest.mark.distributed
def test_value_precision_across_heads_and_updates(distributed_device):
    from nqs_torch.precision import dense

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    space, h, f = fixture(device)

    class LinearHead(nn.Module):
        real_amplitudes = True

        def __init__(self, v):
            super().__init__()
            self.layer = nn.Linear(4, 1, bias=False, device=device, dtype=torch.float64)
            self.layer.weight.data.copy_(v[None])

        def precision_regions(self):
            return {"layer": True}

        def amplitude(self, x, *, log_scale=0.0):
            features = torch.nn.functional.one_hot(x[:, 0], 4).double()
            return (
                dense(self.layer, features).flatten().double()
                * torch.as_tensor(-log_scale, device=device).exp()
            )

        def forward(self, x):
            return self.amplitude(x).to(torch.complex128).log()

    model = StateCollection([LinearHead(v.real) for v in f.T])

    def build(dtype):
        return MultiState(
            space, model=model, sampling=ExactSum(), parallel=parallel, value_dtype=dtype
        )

    state = build(torch.float32)
    assert len(required(state.precision_report())["effective"]) == 2
    ref = build(None)
    op = Dense(space, h.real.contiguous())
    obj = NES(root_weights=(1.5, 0.75))
    for _ in range(2):
        result = obj.evaluate(op, state, need_tangent=True)
        expected = obj.evaluate(op, ref)
        torch.testing.assert_close(result.force, expected.force, rtol=2e-5, atol=2e-6)
        assert result.force.dtype == torch.float64
        with torch.no_grad():
            for p, g in zip(model.parameters(), result.force.view(2, 4), strict=True):
                p.sub_(g * 0.01)
        state.reset()


@pytest.mark.distributed
def test_nonfinite_energy_aborts_both_ranks(distributed_device):
    from dataclasses import replace

    from nqs_torch._precision.failure import NumericalFailure
    from nqs_torch.driver import ExcitedVMC

    class FaultyNES(NES):
        field: str | None = None

        def evaluate(self, *args, diagnostics=True, **kwargs):
            result = super().evaluate(*args, diagnostics=diagnostics, **kwargs)
            if dist.get_rank() == 1 and self.field:
                return replace(result, **{self.field: result.loss.new_tensor(float("nan"))})
            return result

    space, h, f = fixture(distributed_device)
    model = StateCollection([Head(v) for v in f.T])
    parallel = SampleParallel(dist.group.WORLD)
    objective = FaultyNES(root_weights=(1.5, 0.75))
    driver = ExcitedVMC(
        Dense(space, h),
        state=MultiState(space, model=model, sampling=ExactSum(), parallel=parallel),
        objective=objective,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
    )
    for field in ("physical_energy", "energy_imag"):
        objective.field = field
        with pytest.raises(NumericalFailure):
            driver.step(diagnostics=False)
        assert driver.iteration == 0 and not driver.optimizer.state
        torch.testing.assert_close(
            torch.stack(list(model.parameters())), torch.view_as_real(f.T), atol=0, rtol=0
        )
    objective.field = None
    assert driver.step().iteration == 1


@pytest.mark.distributed
def test_marginal_volume_measure(distributed_device):
    """Integrate all ordered pairs and compare to differentiable physical-space QR."""
    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    space, h, f = fixture(device)
    ids = torch.arange(len(f), device=device)
    pairs = torch.cartesian_prod(ids, ids)
    for empty in (False, True):
        transform = (
            h.new_tensor([[1, 0.35j], [0.13 + 0.22j, -1.2]])
            if empty
            else torch.eye(2, device=device, dtype=f.dtype)
        )
        model = StateCollection([Head(v) for v in (f @ transform).T])
        state = MultiState(
            space,
            model=model,
            sampling=NESMetropolis(mode="born"),
            n_samples=len(pairs),
            parallel=parallel,
            chunk_size=3,
        )
        a = model.amplitude(ids[:, None])
        q = torch.linalg.qr(a).Q
        value = torch.trace(q.mH @ h @ q).real / 2
        force = torch.cat(
            [v.flatten() for v in torch.autograd.grad(value, tuple(model.parameters()))]
        )
        mass = torch.linalg.det(a.detach()[pairs]).abs().square()
        mass[pairs[:, 0] == pairs[:, 1]] = 0
        part = (
            slice(None if not parallel.rank else 0)
            if empty
            else slice(parallel.rank, None, parallel.size)
        )
        state.set_fixed_batch(
            TupleBatch(pairs[part, :, None], mass[part].log(), weights=mass[part])
        )
        obj = NES(born_estimator="marginal", energy_reduction="mean")
        ev = obj.evaluate(Dense(space, h), state, need_tangent=True, diagnostics=False)
        torch.testing.assert_close(ev.loss, value, atol=2e-10, rtol=2e-10)
        torch.testing.assert_close(ev.force, force, atol=2e-10, rtol=2e-10)
        assert ev.tangent is not None and ev.target is not None
        x = ev.tangent.design_matrix()
        torch.testing.assert_close(
            ev.tangent.adjoint_euclidean(ev.target), force, atol=2e-10, rtol=2e-10
        )
        steps = torch.eye(len(force), device=device, dtype=force.dtype)
        d = torch.view_as_complex(steps.reshape(len(force), 2, len(a), 2)).mT
        d = d - q @ (q.mH @ d)
        metric = (d.flatten(1).conj() @ (d @ torch.linalg.inv(a.mH @ a)).flatten(1).T).real / 2
        torch.testing.assert_close(parallel.sum_(x.T @ x), metric, atol=2e-10, rtol=2e-10)
        torch.testing.assert_close(ev.tangent.matvec(force), metric @ force, atol=2e-10, rtol=2e-10)
        direction = solve_natural_gradient(
            MinSR(diag_shift=0.03),
            force=ev.force,
            tangent=ev.tangent,
            target=ev.target,
            parallel=parallel,
        ).direction
        torch.testing.assert_close(
            direction, torch.linalg.solve(metric + 0.03 * steps, force), atol=2e-9, rtol=2e-9
        )


@pytest.mark.distributed
def test_marginal_update(distributed_device):
    from nqs_torch.driver import ExcitedVMC

    parallel = SampleParallel(dist.group.WORLD)
    space, h, f = fixture(distributed_device)
    with pytest.raises(ValueError, match="equal"):
        NES(born_estimator="marginal", root_weights=[1, 2])
    objective = NES(born_estimator="marginal")
    model = StateCollection([Head(v) for v in f.T])
    state = MultiState(
        space, model=model, sampling=NESMetropolis(mode="born"), n_samples=32, parallel=parallel
    )
    driver = ExcitedVMC(
        Dense(space, h),
        state=state,
        objective=objective,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.001),
        preconditioner=MinSR(diag_shift=0.01),
    )
    ids = torch.arange(4, device=distributed_device)
    pairs = torch.cartesian_prod(ids, ids)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]][parallel.rank :: parallel.size]
    mass = torch.linalg.det(f[pairs]).abs().square()
    state.set_fixed_batch(TupleBatch(pairs[:, :, None], mass.log(), weights=mass))
    driver.step()
    assert driver.iteration == 1
    assert not torch.equal(model.amplitude(ids[:, None]), f)
