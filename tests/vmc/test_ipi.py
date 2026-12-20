"""Small independent projections and atomicity checks for experimental IPI."""

import pytest
import torch

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.gradient._ipi import IPILinearSystem, horizontal_system
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective import NES, BlockIPI
from nqs_torch.optimizer import IPISolver, MinSR
from nqs_torch.sampler import MeasureBatch

from .test_block_shifted import C, R, _system


def test_soft_domains_and_signed_curvature():
    diag = torch.diag(torch.tensor([-2.0, 0.0, 3.0], dtype=R))
    solver = IPISolver("author", rcond=1e-5)
    t = torch.eye(3, dtype=R)
    r = torch.ones(3, dtype=R)
    d = solver.solve(IPILinearSystem(t, diag, r, True, True))
    torch.testing.assert_close(d.direction, torch.tensor([-0.5, 0.0, 1 / 3], dtype=R))
    u = torch.tensor([1.0, -1.0], dtype=R) / 2**0.5
    a = torch.tensor([[1.0, -1.0], [-1.0, -1.0]], dtype=R)
    for n, expect in [(2, -1.0), (3, -0.5)]:
        x = u[:, None] * t[0, :n]
        step = solver.solve(IPILinearSystem(x, a @ x, u, True, True))
        assert -step.direction[0] == pytest.approx(expect)
    with pytest.raises(ValueError, match="nonfinite"):
        IPILinearSystem(t, diag, r * torch.inf, True)
    assert (
        IPISolver().solve(IPILinearSystem(0 * t, t, r, True)).diagnostics["status"]
        == "zero_tangent"
    )


def test_scalar_branch_sign_and_wrong_root():
    op, state = _system(R, m=1)
    levels = torch.arange(6, dtype=R)
    op._mat = torch.diag(levels)
    p = next(state.model.parameters())
    with torch.no_grad():
        p.zero_()
        p[0] = 1

    def solve(w):
        result = BlockIPI(w).evaluate(op, state)
        assert result.ipi is not None
        return IPISolver().solve(result.ipi).direction

    assert torch.equal(solve(1.2), torch.zeros_like(p))
    with torch.no_grad():
        p[0], p[2], p[3] = 0.0, 1.0, 1.0e-4
    d = solve(1.2)
    assert d[3] == pytest.approx(1.0e-4 / 1.8, rel=2e-7)
    op._mat += 11 * torch.eye(6, dtype=R)
    torch.testing.assert_close(solve(12.2), d, atol=1.0e-12, rtol=1.0e-10)
    assert abs((p[3] - d[3]).item()) < 1.0e-4


def test_horizontal_action_gauge_and_fd():
    rng = torch.Generator().manual_seed(415)
    for dtype in (R, C):

        def rand(*shape):
            return torch.randn(*shape, dtype=dtype, generator=rng)

        psi, jac, h = rand(7, 2), rand(7, 2, 4), rand(7, 7)
        h = (h + h.mH) * 0.5

        def system(x, j):
            _, tri = torch.linalg.qr(x)
            return horizontal_system(
                x,
                -h @ x,
                j,
                (-h @ j.flatten(1)).view_as(j),
                torch.linalg.inv(tri),
                0.0,
                "ritz",
                exact=True,
            )

        base = system(psi, jac)
        mix = rand(2, 2)
        other = system(psi @ mix, torch.einsum("ijp,jk->ikp", jac, mix))
        for fn in (lambda a: a.force, lambda a: a.t.T @ a.b, lambda a: a.t.T @ a.t):
            torch.testing.assert_close(fn(base), fn(other), atol=1e-10, rtol=1e-10)
        q, tri = torch.linalg.qr(psi)
        direction = torch.arange(4, dtype=R)
        v = (jac @ direction.to(dtype)) @ torch.linalg.inv(tri)
        v -= q @ (q.mH @ v)

        def residual(a):
            z = q + a * v
            z = z @ torch.linalg.inv(torch.linalg.cholesky(z.mH @ z).mH)
            return realify_residual(h @ z - z @ (z.mH @ h @ z))

        fd = (residual(1.0e-6) - residual(-1.0e-6)) / 2.0e-6
        torch.testing.assert_close(
            base.t.T @ fd, base.t.T @ (base.b @ direction), atol=1e-8, rtol=1e-6
        )


def test_weighted_nodes_and_external_derivatives():
    for dtype in (R, C):
        h, state = _system(dtype)
        ids = torch.tensor([0, 1, 4, 4, 2])
        mass = torch.tensor([0.7, 1.1, 0.4, 0.9, 2.0], dtype=R)
        counts = torch.tensor([2, 1, 1, 3, 1])
        batch = MeasureBatch(ids[:, None], -mass.log(), counts=counts)
        state.set_fixed_batch(batch)
        e = BlockIPI().evaluate(h, state)
        assert e.ipi is not None
        w = (mass * counts).sqrt()[:, None]
        params = torch.cat([p.detach() for p in state.model.parameters()])

        def val(p):
            v = p.reshape(2, -1, 6)
            return (torch.complex(v[:, 0], v[:, 1]) if dtype == C else v[:, 0]).T

        x = val(params)
        _, tri = torch.linalg.qr(w * x[ids])
        z = torch.linalg.inv(tri)
        q = x @ z
        small = (w * q[ids]).mH @ (w * (h._mat @ q)[ids])
        r = w * (h._mat @ q - q @ small)[ids]

        def design(p):
            d = val(p) @ z
            t = d - q @ ((w * q[ids]).mH @ (w * d[ids]))
            b = h._mat @ t - t @ ((small + small.mH) / 2)
            return realify_residual(w * t[ids]), realify_residual(w * b[ids])

        t, b = torch.func.jacrev(design)(params)
        torch.testing.assert_close(e.force, t.T @ realify_residual(r), atol=2e-10, rtol=1e-9)
        torch.testing.assert_close(e.ipi.t.T @ e.ipi.b, t.T @ b, atol=2e-10, rtol=1e-9)
        state.chunk_size = 1
        other = BlockIPI().evaluate(h, state)
        torch.testing.assert_close(other.force, e.force)
        state.set_fixed_batch(MeasureBatch(ids[:1, None], torch.zeros(1, dtype=R)))
        with pytest.raises(ArithmeticError, match="rank"):
            BlockIPI().evaluate(h, state)


def test_pair_transaction_and_resume(tmp_path):
    op, state = _system(R)
    opt = torch.optim.SGD(state.model.parameters(), lr=0.1)
    obj = BlockIPI()

    def engine(pre):
        return ExcitedVMC(op, state=state, objective=obj, preconditioner=pre, optimizer=opt)

    for pre in (None, MinSR(), IPISolver("author")):
        with pytest.raises(TypeError, match="IPISolver"):
            engine(pre)
    vmc = engine(IPISolver())
    vmc.objective = NES()
    with pytest.raises(TypeError, match="IPISolver"):
        vmc.step()
    vmc.objective = obj
    old = [p.detach().clone() for p in state.model.parameters()]

    class Reject(BlockIPI):
        def select_step(self, e, d):
            torch.rand(3, generator=state.sampler_rng)
            raise RuntimeError("reject candidate")

    vmc.objective = Reject()
    rng = state.sampler_rng.get_state().clone()
    with pytest.raises(RuntimeError, match="reject candidate"):
        vmc.step()
    assert vmc.iteration == 0 and torch.equal(rng, state.sampler_rng.get_state())
    assert all(torch.equal(p, v) for p, v in zip(state.model.parameters(), old, strict=True))
    vmc.objective = obj
    vmc.step()
    path = tmp_path / "state.h5"
    save_checkpoint(vmc, path, fingerprint="ipi")
    vmc.step()
    after = [p.detach().clone() for p in state.model.parameters()]
    vmc.preconditioner = IPISolver(rcond=1.0e-6)
    with pytest.raises(ValueError):
        load_checkpoint(vmc, path, fingerprint="ipi")
    vmc.preconditioner = IPISolver()
    load_checkpoint(vmc, path, fingerprint="ipi")
    vmc.step()
    assert vmc.iteration == 2
    for p, v in zip(state.model.parameters(), after, strict=True):
        torch.testing.assert_close(p, v, rtol=1.0e-11, atol=1.0e-12)
    state.memory = MemoryPolicy(budget_bytes=1 << 20)
    with pytest.raises(MemoryError):
        vmc.step()


def test_stale_solve_and_restricted_singularity():
    h, state = _system(R)
    ev = BlockIPI().evaluate(h, state)
    assert ev.ipi is not None
    with torch.no_grad():
        next(state.model.parameters()).add_(0.5)
    with pytest.raises(RuntimeError, match="changed"):
        IPISolver().solve(ev.ipi)

    # The restricted tangent sees equal and opposite curvature although H is invertible.
    t = torch.ones(2, 1, dtype=R)
    b = torch.tensor([[1.0], [-1.0]], dtype=R)
    result = IPISolver().solve(IPILinearSystem(t, b, t[:, 0], True))
    assert result.residual == pytest.approx(1.0, abs=1e-10)
    assert result.diagnostics["force_norm"] > 0


@pytest.mark.distributed
def test_ipi_cross_rank_empty_and_rollback(distributed_device):
    import torch.distributed as dist

    from nqs_torch.distributed import SampleParallel
    from nqs_torch.hamiltonian import Connections
    from nqs_torch.sampler import ExactSum
    from nqs_torch.vqs import MultiState

    parallel = SampleParallel(dist.group.WORLD)
    device = distributed_device
    for dtype in (R, C):
        dense, reference = _system(dtype)
        _, source = _system(dtype)

        class Rows:
            space = dense.space

            def connections(self, x, *, execution="auto"):
                rows = dense.connections(x.cpu(), execution=execution)
                return Connections(*(a.to(x.device) for a in rows))

        state = MultiState(
            dense.space,
            model=source.model.to(device),
            sampling=ExactSum(),
            parallel=parallel,
            device=device,
            chunk_size=3,
        )
        ids = torch.tensor([1, 0, 2, 1, 4, 5])
        for split in (None, 0, 3):
            if split is not None:
                local = (
                    ids[:split]
                    if parallel.rank == 0
                    else ids[split:]
                    if parallel.rank == 1
                    else ids[:0]
                )
                state.set_fixed_batch(
                    MeasureBatch(local[:, None].to(device), local.double().to(device))
                )
                reference.set_fixed_batch(MeasureBatch(ids[:, None], ids.double()))
            a = BlockIPI().evaluate(Rows(), state)
            ref = BlockIPI().evaluate(dense, reference)
            assert a.ipi is not None and ref.ipi is not None
            for solver in (
                IPISolver(),
                IPISolver(lift="ket"),
                IPISolver(lift="sampled_ket", guard_rows=1),
            ):
                d = solver.solve(a.ipi)
                oracle = solver.solve(ref.ipi)
                for u, v in [
                    (a.force, ref.force),
                    (a.loss, ref.loss),
                    (d.direction, oracle.direction),
                ]:
                    torch.testing.assert_close(u.cpu(), v, rtol=1e-8, atol=1e-9)
                if solver.lift != "euclidean":
                    assert d.diagnostics["unique_kets"] == 6
                    assert d.diagnostics["guard_kets"] == oracle.diagnostics["guard_kets"]

        class Fault(BlockIPI):
            def _jacobian(self, rows, block):
                if parallel.rank == 1:
                    raise RuntimeError("local derivative fault")
                return super()._jacobian(rows, block)

        empty = torch.empty(0, device=device, dtype=torch.long)
        rows = ids.to(device) if parallel.rank == 1 else empty
        state.set_fixed_batch(MeasureBatch(rows[:, None], rows.double()))
        model = state.model
        old = [p.detach().clone() for p in model.parameters()]
        engine = ExcitedVMC(
            Rows(),
            state=state,
            objective=Fault(),
            preconditioner=IPISolver(),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        )
        with pytest.raises(RuntimeError, match="local derivative fault|another rank"):
            engine.step()
        assert engine.iteration == 0
        assert all(torch.equal(p, v) for p, v in zip(model.parameters(), old, strict=True))
        engine.objective = BlockIPI()
        engine.step()
        assert engine.iteration == 1


@pytest.mark.distributed
def test_paired_transport_fixed_global_work(distributed_device):
    """The full batch and its uneven partition must yield the same physical step."""
    import torch.distributed as dist

    from nqs_torch.distributed import SampleParallel
    from nqs_torch.driver import IPIPolicy

    from .test_ipi_transport import _branch

    a = _branch()
    panel = a.sampling(5, first=2, capacity=3)
    results = []
    for team in (SampleParallel(), SampleParallel(dist.group.WORLD)):
        events = []
        d = a.driver(
            panel, seed=14, width=4, sets=1, lift="ket", parallel=team, device=distributed_device
        )
        result = d.transport(
            path=a.path,
            target=a.target,
            policy=IPIPolicy(segments=16, acceptance="paired"),
            max_attempts=4,
            callback=lambda row, model: events.append(row),
        )
        assert result.accepted > 0 and result.status == "paused"
        assert all(r["design"]["observations"] == 5 for r in events if r["event"] == "step")
        results.append((result, [r.get("outcome") for r in events]))
    (ref, local), (other, distributed) = results
    assert distributed == local
    assert other.coordinate == ref.coordinate
    for p, q in zip(ref.model.parameters(), other.model.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-8, rtol=1e-7)
