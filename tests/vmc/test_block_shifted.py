"""Independent fixed-quadrature differential, gauge, solver and transaction checks."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.hilbert import Q, Space
from nqs_torch.objective import ShiftedTarget
from nqs_torch.objective._block_shifted import BlockShiftedTarget
from nqs_torch.optimizer import MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, MeasureBatch
from nqs_torch.vqs import MultiState

from .test_excited_states import _DenseOp, _TableState

R, C = torch.float64, torch.complex128


def _system(dtype, parallel=SampleParallel(), m=2):
    gen = torch.Generator().manual_seed(712)
    space = Space([[Q(groups=())] * 6])
    h = torch.randn(6, 6, dtype=dtype, generator=gen)
    H = _DenseOp(space, (h + h.mH) / 2)
    columns = []
    for _ in range(m):
        v = torch.randn(6, dtype=dtype, generator=gen)
        v[0] = 0
        columns.append(_TableState(space, v.real, v.imag if v.is_complex() else None))
    state = MultiState(space, model=columns, sampling=ExactSum(), chunk_size=3, parallel=parallel)
    return H, state


def _check(actual, expected, tol=1e-9):
    error = (actual - expected).norm()
    assert error < tol * expected.norm().clamp_min(1e-6), error


def _solve(pc, e, parallel=SampleParallel()):
    return solve_natural_gradient(
        pc, force=e.force, tangent=e.tangent, target=e.target, parallel=parallel
    )


def _oracle(dtype, partial, metric):
    h, s = _system(dtype)
    ix = torch.arange(6)
    w = torch.ones(6, dtype=R)
    if partial:
        ix = torch.tensor([1, 0, 2, 1, 4])
        counts = torch.tensor([1, 2, 1, 3, 1])
        w = torch.tensor([0.6, 0.8, 1, 0.2, 0.3], dtype=R)
        s.set_fixed_batch(MeasureBatch(ix[:, None], -w.log(), counts=counts))
        w = w * counts
    a = 0.27 * torch.eye(6, dtype=R) - h._mat
    theta = torch.cat([p.detach() for p in s.model.parameters()]).requires_grad_()

    def values(v):
        psi = v.reshape(2, -1, 6)
        psi = torch.complex(psi[:, 0], psi[:, 1]) if dtype == C else psi[:, 0]
        return tuple(w.sqrt()[:, None] * u[ix] for u in (psi.T, a @ psi.T))

    def loss(v):
        x, y = values(v)
        return torch.linalg.solve(y.mH @ y, (y.mH @ x + x.mH @ y) / 2).trace().real

    point = loss(theta)
    g = torch.autograd.grad(point, theta)[0]
    u = g / g.norm()
    with torch.no_grad():
        errors = []
        for t in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            slope = (loss(theta + t * u) - loss(theta - t * u)) / (2 * t)
            errors.append(float((slope - g.norm()).abs()))
        assert sum(error < 1e-6 for error in errors) >= 2
    e = BlockShiftedTarget(0.27, metric).evaluate(h, s, need_tangent=True)
    _check(e.loss, point.detach())
    _check(e.force, g)
    col = int(metric == "shifted")
    z = values(theta.detach())[col]
    q, tri = torch.linalg.qr(z)

    def linear(v):
        d = values(v)[col] @ torch.linalg.inv(tri)
        return realify_residual(d - q @ (q.mH @ d))

    T = torch.func.jacrev(linear)(theta.detach())
    op = e.tangent
    assert op is not None and e.target is None
    _check(op.matvec(u), T.T @ (T @ u))
    J = op.design_matrix()
    _check(J.T @ J, T.T @ T)
    r = torch.linspace(-1, 1, len(J), dtype=R)
    _check(op.adjoint_euclidean(r), J.T @ r)
    _check(realify_residual(op.jvp(u)), J @ u)
    direction = torch.linalg.solve(T.T @ T + 0.2 * torch.eye(len(g), dtype=R), g)
    for pc in [MatrixFreeSR(diag_shift=0.2, tolerance=1e-11), MinSR(diag_shift=0.2)]:
        solved = _solve(pc, e)
        assert solved.residual <= 1e-8
        _check(solved.direction, direction)
    with torch.no_grad():
        next(s.model.parameters()).add_(0.1)
    with pytest.raises(RuntimeError, match="stale"):
        op.matvec(u)


def test_frozen_two_channels_and_sr():
    for dtype in (R, C):
        for partial in (True, False):
            for metric in ("physical", "shifted"):
                _oracle(dtype, partial, metric)


def test_scalar_limit_and_rank():
    for dtype in (R, C):
        h, s = _system(dtype, m=1)
        a, b = [
            o.evaluate(h, s, need_tangent=True)
            for o in (ShiftedTarget(0.27), BlockShiftedTarget(0.27))
        ]
        _check(a.loss, b.loss)
        _check(a.force, b.force)
        assert a.tangent is not None and b.tangent is not None
        _check(a.tangent.matvec(a.force), b.tangent.matvec(a.force))
        _check(
            _solve(MinSR(diag_shift=0.1), a).direction, _solve(MinSR(diag_shift=0.1), b).direction
        )
    h, s = _system(R)
    h._mat.zero_()
    with pytest.raises(ValueError, match="pole"):
        BlockShiftedTarget(0.0).evaluate(h, s)
    s.model.state_view(1).load_state_dict(s.model.state_view(0).state_dict())
    with pytest.raises(ValueError, match="rank"):
        BlockShiftedTarget(0.1).evaluate(h, s)


def test_resume_and_rejection(tmp_path):
    h, s = _system(C)

    def driver(state):
        return ExcitedVMC(
            h,
            state=state,
            objective=BlockShiftedTarget(0.27),
            optimizer=torch.optim.SGD(state.model.parameters(), lr=0.001),
            preconditioner=MatrixFreeSR(diag_shift=0.1, tolerance=1e-10),
        )

    engine = driver(s)
    previous = engine.objective.evaluate(h, s).loss
    engine.step()
    assert engine.objective.evaluate(h, s).loss < previous
    path = tmp_path / "block.chk"
    save_checkpoint(engine, path, fingerprint="test")
    _, other = _system(C)
    replay = driver(other)
    load_checkpoint(replay, path, fingerprint="test")
    engine.step()
    replay.step()
    for a, b in zip(s.model.parameters(), other.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    h._mat = torch.eye(6, dtype=C) * 0.27
    with pytest.raises(ValueError, match="pole"):
        replay.step()
    assert replay.iteration == 2
    for a, b in zip(s.model.parameters(), other.model.parameters(), strict=True):
        assert torch.equal(a, b)


def _distributed(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        parallel = SampleParallel(dist.group.WORLD)
        for dtype in (R, C):
            h, s = _system(dtype, parallel)
            _, ref = _system(dtype)
            for m in (3, 0):
                ix = torch.arange(5)
                local = ix[:m] if rank == 0 else ix[m:]
                ref.set_fixed_batch(MeasureBatch(ix[:, None], ix.double()))
                s.set_fixed_batch(MeasureBatch(local[:, None], local.double()))
                for obj in (
                    BlockShiftedTarget(-0.5, "physical"),
                    BlockShiftedTarget(-0.5),
                    BlockShiftedTarget(-0.5, force_estimator="horizontal_zv"),
                ):
                    ev = obj.evaluate(h, s, need_tangent=True)
                    full = obj.evaluate(h, ref, need_tangent=True)
                    _check(ev.force, full.force)
                    _check(ev.loss, full.loss)
                    pc = MinSR(diag_shift=0.2)
                    _check(_solve(pc, ev, parallel).direction, _solve(pc, full).direction)
    finally:
        dist.destroy_process_group()


def test_gloo_uneven_and_empty(tmp_path):
    spawn(_distributed, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_unobservable_force_is_solved_then_rejected():
    from nqs_torch.models import SharedBackboneStates

    space = Space([[Q(groups=())] * 5])
    U = torch.eye(3, dtype=R)[:, :2]
    A = torch.zeros(5, 5, dtype=R)
    A[:3, :3] = torch.eye(3) - U @ U.T
    A[:3, 3:] = U
    A[3:, :3] = U.T
    h = _DenseOp(space, -A)

    class TwoColumns(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.t = torch.nn.Parameter(torch.tensor(1.0, dtype=R))

        def amplitude(self, x, *, log_scale=0.0):
            values = torch.cat((U, torch.diag(torch.stack((self.t, self.t.new_ones(()))))))
            return values[x[:, 0]] * torch.exp(-torch.as_tensor(log_scale))

        def forward(self, x):
            return self.amplitude(x).log()

    module = TwoColumns()
    s = MultiState(space, model=SharedBackboneStates(module, n_states=2), sampling=ExactSum())
    fixed = MeasureBatch(torch.arange(3)[:, None], torch.zeros(3, dtype=R))
    for geometry in ("physical", "shifted"):
        obj = BlockShiftedTarget(0.0, geometry)
        s.set_fixed_batch(None)
        full = obj.evaluate(h, s)
        assert full.force.norm() < 1e-12
        s.set_fixed_batch(fixed)
        ev = obj.evaluate(h, s, need_tangent=True)
        # At t=1 both columns are exact eigenvectors. A restricted measure
        # preserves their trace while breaking stationarity of its derivative.
        assert full.loss.item() == pytest.approx(2.0)
        _check(ev.loss, full.loss)
        assert ev.force.item() == pytest.approx(-1)
        assert ev.tangent is not None and ev.tangent.design_matrix().norm() < 1e-12
        pc = MinSR(diag_shift=1e-3)
        assert _solve(pc, ev).direction.item() == pytest.approx(-1000.0)
        engine = ExcitedVMC(
            h,
            state=s,
            objective=obj,
            preconditioner=pc,
            optimizer=torch.optim.SGD(module.parameters(), lr=0.1),
        )
        with pytest.raises(FloatingPointError, match="invisible"):
            engine.step()
        assert engine.iteration == 0 and module.t.item() == 1.0


def test_wavefunction_families():
    from nqs_torch.models import NNBF, Transformer

    from .test_excited_states import _make_hubbard_3orb, _PlainCorrelator

    h = _make_hubbard_3orb()
    torch.manual_seed(73)
    for factory in (
        lambda: NNBF(h.space, hidden_sizes=(6,), n_determinants=2, complex_phase=True, dtype=R),
        lambda: Transformer(
            h.space,
            d_model=8,
            n_heads=2,
            n_layers=1,
            dim_feedforward=16,
            complex_phase=True,
            dtype=R,
        ),
        lambda: _PlainCorrelator(
            n_sites=3, d_loc=4, hidden=8, seed=int(torch.randint(1, 1000, ()))
        ),
    ):
        _check_family(h, [factory().eval(), factory().eval()])


def _check_family(h, columns):
    state = MultiState(h.space, model=columns, sampling=ExactSum())
    ev = BlockShiftedTarget(-1.0).evaluate(h, state, need_tangent=True)
    zv = BlockShiftedTarget(-1.0, force_estimator="horizontal_zv").evaluate(
        h, state, need_tangent=True
    )
    _check(zv.force, ev.force)
    assert zv.tangent is not None and zv.target is not None
    _check(zv.tangent.adjoint_euclidean(zv.target), ev.force)
    op = ev.tangent
    assert op is not None
    u = ev.force / ev.force.norm()
    _check(op.matvec(u).dot(u), op.jvp(u).norm().square())
    assert ev.diagnostics["moment_defect"] < 1e-9


def test_optional_tensor_network():
    from nqs_torch.models import ProductWavefunction, TensorNetworkWavefunction

    from .test_excited_states import _make_hubbard_3orb, _PlainCorrelator

    qtn = pytest.importorskip("quimb.tensor")
    h = _make_hubbard_3orb()

    def hybrid(seed):
        mps = qtn.MPS_rand_state(3, 2, phys_dim=4, dtype="float64", seed=seed)
        base = TensorNetworkWavefunction(h.space, mps, site_inds=mps.site_inds, trainable=True)
        return ProductWavefunction(
            base, _PlainCorrelator(n_sites=3, d_loc=4, hidden=8, seed=seed)
        ).eval()

    _check_family(h, [hybrid(1), hybrid(2)])


def test_mixing_phase_shift_and_budget():
    from nqs_torch.gradient._grassmann import Metric
    from nqs_torch.objective._block_shifted import _trace

    for dtype in (R, C):
        h, s = _system(dtype)
        generator = torch.Generator().manual_seed(729)
        x, y, dx, dy = (torch.randn(8, 2, dtype=dtype, generator=generator) for _ in range(4))
        mix = torch.tensor([[0, 1.2], [0.75, -0.6]], dtype=dtype)
        if dtype == C:
            mix[:, 0] *= 1j
        f, pair, *_ = _trace(x, y, None)
        rotated, new_pair, *_ = _trace(x @ mix, y @ mix, None)
        _check(f, rotated)
        _check(pair, new_pair @ mix.mH)
        for base, d in ((x, dx), (y, dy)):
            metric = Metric(base)
            assert metric.push(base @ mix).norm() < 1e-10
            _check(metric.push(d).norm(), Metric(base @ mix).push(d @ mix).norm())
        e = BlockShiftedTarget(0.27).evaluate(h, s, need_tangent=True)
        assert e.tangent is not None
        solution = _solve(MinSR(diag_shift=0.2), e)
        tiny = MinSR(
            diag_shift=0.2, memory_budget_bytes=128 * e.force.numel(), solver="cg", tolerance=1e-11
        )
        other = _solve(tiny, e)
        _check(solution.direction, other.direction)
        h._mat += 300 * torch.eye(6, dtype=dtype)
        shifted = BlockShiftedTarget(300.27).evaluate(h, s)
        _check(shifted.loss, e.loss)
        _check(shifted.force, e.force)
        _check(shifted.physical_energy - 600, e.physical_energy)


def test_extreme_weights_fail_closed():
    h, s = _system(R)
    s.set_fixed_batch(MeasureBatch(torch.arange(6)[:, None], torch.arange(6, dtype=R) * 200))
    with pytest.raises(ValueError, match="dynamic range"):
        BlockShiftedTarget(0.27).evaluate(h, s)
