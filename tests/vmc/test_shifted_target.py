"""Independent dense oracles for the single-state shifted principle."""

from dataclasses import replace
from datetime import timedelta
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing.spawn import spawn

from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.checkpoint import load_checkpoint, load_checkpoint_metadata, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_shifted_target
from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import apply_operator
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState

from .test_excited_states import _DenseOp, _TableState

R, C = torch.float64, torch.complex128


def _close(a, b):
    torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-9)


def _system(complex_h=True, *, size=5, parallel=SampleParallel(), **kwargs):
    rng = np.random.default_rng(201)
    space = Space([[Q(groups=())] * size])
    matrix = rng.normal(size=(size, size))
    if complex_h:
        matrix = matrix + 1j * rng.normal(size=matrix.shape)
    h = _DenseOp(space, 0.5 * (matrix + matrix.T.conj()))
    re, im = rng.normal(size=(2, size))
    re[0] = im[0] = 0.0
    model = _TableState(space, re, im if complex_h else None)
    state = MultiState(
        space, model=model, sampling=kwargs.pop("sampling", ExactSum()), parallel=parallel, **kwargs
    )
    return h, model, state


def _solve(pc, ev, parallel=SampleParallel()):
    return solve_natural_gradient(
        pc, force=ev.force, tangent=ev.tangent, target=ev.target, parallel=parallel
    )


def test_shifted_spectrum():
    levels = [-2.0, -0.01, 0.25, 1.0, 3.0]
    h, m, s = _system(False)
    h._mat = torch.diag(torch.tensor(levels, dtype=R))
    with torch.no_grad():
        m.re.zero_()
        m.re[2] = 1.0
    for eta, expected in ((0, [2]), (0.4, [2]), (0.5, [2, 3]), (0.6, [3])):
        est = estimate_shifted_target(h, s, omega=0.0, eta=eta, spectrum=levels)
        assert est.diagnostics["selected_indices"] == expected
        assert est.root_status == (
            "ambiguous" if eta == 0.5 else "unresolved" if eta == 0.6 else "consistent"
        )
        ev = ShiftedTarget(0.0, eta).evaluate(h, s)
        _close(ev.force, torch.zeros_like(ev.force))
        assert est.variance_phys == pytest.approx(0)
    for shift in (0.25, 4.0):
        with pytest.raises(ValueError):
            estimate_shifted_target(h, s, omega=shift, spectrum=levels)
    with pytest.raises(ValueError, match="isolate"):
        estimate_shifted_target(h, s, omega=0.0, eta=0.6, spectrum=levels, target_index=2)
    with pytest.raises(NumericalValueError, match="denominator"):
        ShiftedTarget(0.25).evaluate(h, s)
    invalid: tuple[Any, ...] = ((float("nan"), 0), (0, float("inf")), (1, -1), (1j, 0), (True, 0))
    for bad in invalid:
        with pytest.raises(ValueError):
            ShiftedTarget(*bad)
    for gap in (1e-2, 1e-5, 1e-9):
        levels[3] = 0.25 + gap
        h._mat[3, 3] = levels[3]
        est = estimate_shifted_target(h, s, omega=0.25 - gap, spectrum=levels)
        assert est.root_status == "consistent" and est.diagnostics["selected_indices"] == [2]
        assert est.diagnostics["near_pole"] == (gap == 1e-9)
    levels[3] = 0.25
    h._mat[3, 3] = 0.25
    assert (
        estimate_shifted_target(h, s, omega=0.0, spectrum=levels).diagnostics["window_status"]
        == "physical_cluster"
    )

    # A decoupled spectator in an eigenstate only translates the shift.
    # A spectator with its own variance changes the quotient at the same mean.
    h2, m2, s2 = _system(False, size=2)
    h2._mat = torch.diag(torch.tensor([-0.2, 0.6], dtype=R))
    h4, m4, s4 = _system(False, size=4)
    h4._mat = torch.diag(torch.tensor([0.8, 2.8, 1.6, 3.6], dtype=R))
    with torch.no_grad():
        m2.re.copy_(torch.tensor([1.0, 2.0]))
        m4.re.copy_(torch.tensor([1.0, 0.0, 2.0, 0.0]))
    original = ShiftedTarget(0.0).evaluate(h2, s2)
    _close(ShiftedTarget(1.0).evaluate(h4, s4).loss, original.loss)
    with torch.no_grad():
        m4.re.copy_(torch.tensor([1.0, 1.0, 2.0, 2.0]))
    noisy = ShiftedTarget(2.0).evaluate(h4, s4)
    _close(noisy.physical_energy - 2.0, original.physical_energy)
    assert abs(noisy.loss) < abs(original.loss)


def test_shifted_force():
    for complex_h in (False, True):
        h, m, s = _system(complex_h, chunk_size=2)
        x = torch.arange(5)[:, None]
        # Direct differentiable action at the node, independent of ST row replay.
        _close(apply_operator(h, m, x), h._mat @ m._raw(x))
        for omega, eta in ((-0.31, 0.0), (0.2, 0.17)):
            obj = ShiftedTarget(omega, eta)
            ev = obj.evaluate(h, s)
            assert ev.tangent is ev.target is None and not ev.force.requires_grad
            A = omega * torch.eye(5, dtype=R) - h._mat
            B = A @ A + eta**2 * torch.eye(5, dtype=R)

            def quotient(p):
                y = torch.complex(*p.chunk(2)) if complex_h else p
                return torch.vdot(y, A @ y).real / torch.vdot(y, B @ y).real

            params = ev.layout.pack_parameters().requires_grad_()
            loss = quotient(params)
            _close(ev.loss, loss)
            _close(ev.force, torch.autograd.grad(loss, params)[0])
            for eps in (1.0e-5, 2.0e-6):
                delta = eps * torch.eye(len(params), dtype=R)
                fd = torch.stack(
                    [(quotient(params + v) - quotient(params - v)) / (2 * eps) for v in delta]
                )
                assert float((fd.detach() - ev.force).abs().max()) < 1e-7
            shifted = _DenseOp(s.space, h._mat.numpy() + 16 * np.eye(5))
            _close(ShiftedTarget(omega + 16, eta).evaluate(shifted, s).force, ev.force)

    class LogOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.linspace(-1, 1, 5, dtype=R))
            self.shift = 0.0

        def forward(self, x):
            return self.logits[x[:, 0]] + self.shift

    log = LogOnly()
    s = MultiState(h.space, model=log, sampling=ExactSum(), chunk_size=2)
    target = ShiftedTarget(0.123)
    ref = target.evaluate(h, s, need_tangent=True)
    for scale in (900.0, -900.0):
        log.shift = scale
        check = target.evaluate(h, s, need_tangent=True)
        _close(check.force, ref.force)
        _close(check.loss, ref.loss)
    log.shift = -torch.inf
    with pytest.raises(ValueError, match="node"):
        target.evaluate(h, s)


def test_shifted_tangent(monkeypatch):
    h, m, s = _system(chunk_size=2)
    obj = ShiftedTarget(-0.2, 0.12)
    e = obj.evaluate(h, s, need_tangent=True)
    t = e.tangent
    assert t is not None and e.target is not None
    X = t.design_matrix()
    assert t.residual_shape == (2, 5) and X.shape == (20, 10)
    identity = torch.eye(5, dtype=C)
    A = obj.omega * identity - h._mat
    B = A @ A + obj.eta**2 * identity
    y = m._raw(torch.arange(5)[:, None]).detach()
    b = B @ y
    D = y.conj() @ b
    J = torch.cat((identity, 1j * identity), 1)
    G = (J.mH @ (B - b[:, None] * b.conj() / D) @ J / D).real
    _close(X.T @ X, G)
    _close(X.T @ e.target, e.force)
    for direction in (y, 1j * y):
        _close(X @ realify_residual(direction), X.new_zeros(20))
    v = torch.linspace(-1, 1, 10, dtype=R)
    u = torch.linspace(-0.2, 0.9, 20, dtype=R)
    _close(realify_residual(t.jvp(v)), X @ v)
    _close(t.adjoint_euclidean(u), X.T @ u)
    _close(t.matvec(v), G @ v)

    def no_forward_ad(*args, **kwargs):
        raise NotImplementedError("missing forward AD rule")

    with monkeypatch.context() as patch:
        patch.setattr("nqs_torch.gradient._amplitude.func_jvp", no_forward_ad)
        _close(t.matvec(v), G @ v)
        assert e.diagnostics["ad_paths"]["reverse"] > 0
    assert t.design_blocks_fn is not None
    _close(torch.cat(list(t.design_blocks_fn(3)), dim=1), X)
    ridge = 0.037
    eq = G + ridge * identity.real.new_zeros(10, 10).fill_diagonal_(1.0)
    expected = torch.linalg.solve(eq, e.force)
    for pc in (SR(ridge), MinSR(ridge), MatrixFreeSR(ridge, tolerance=1e-11)):
        direction = _solve(pc, e).direction
        _close(direction, expected)
        assert (eq @ direction - e.force).norm() < 1e-8 * e.force.norm()
    before = e.layout.pack_parameters()
    driver = ExcitedVMC(
        h,
        state=s,
        objective=obj,
        preconditioner=MinSR(ridge),
        optimizer=torch.optim.SGD(m.parameters(), lr=0.02),
    )
    record = driver.step()
    assert record.loss == pytest.approx(float(e.loss))
    _close(e.layout.pack_parameters(), before - 0.02 * expected)
    with pytest.raises(RuntimeError, match="stale"):
        t.design_matrix()


def test_shifted_batch():
    h, m, s = _system()
    ids = torch.tensor([1, 3, 1, 4])
    batch = MeasureBatch(
        ids[:, None],
        torch.tensor([1.0, -2.0, 1.0, 0.5], dtype=R),
        weights=torch.tensor([2.0, 1.0, 2.0, 4.0], dtype=R),
    )
    s.set_fixed_batch(batch)
    obj = ShiftedTarget(0.32, 0.15)
    e = obj.evaluate(h, s, need_tangent=True)
    assert not e.diagnostics["is_exact_sum"] and abs(e.diagnostics["imag_z"]) > 0.001
    # Dense frozen batch, separately differentiating the quotient and contracting the ZV cotangent.
    w = (batch.normalized_weights() * (-batch.log_measure).exp()).sqrt()
    psi = m._raw(torch.arange(5)[:, None])
    f = w * psi[ids]
    a = w * (obj.omega * psi - h._mat @ psi)[ids]
    Z, D0 = f.abs().square().sum(), a.abs().square().sum()
    c = torch.vdot(f, a)
    D = D0 + obj.eta**2 * Z
    loss = c.real / D
    _close(loss, e.loss)
    direct = torch.cat(torch.autograd.grad(loss, list(m.parameters()), retain_graph=True))

    def frozen_loss(p):
        y = torch.complex(*p.chunk(2))
        u = w * y[ids]
        b = w * (obj.omega * y - h._mat @ y)[ids]
        return torch.vdot(u, b).real / (
            b.abs().square().sum() + obj.eta**2 * u.abs().square().sum()
        )

    params = e.layout.pack_parameters()
    for eps in (1e-5, 2e-6):
        fd = torch.stack(
            [
                (frozen_loss(params + v) - frozen_loss(params - v)) / (2 * eps)
                for v in eps * torch.eye(len(params), dtype=R)
            ]
        )
        assert (direct - fd).abs().max() < 1e-7
    cot_a = (D0 * f - c.conj() * a) / D
    cot_f = obj.eta**2 * (Z * a - c * f) / D
    zv = torch.cat(
        torch.autograd.grad((a, f), list(m.parameters()), (2 * cot_a / D, 2 * cot_f / D))
    )
    _close(zv, e.force)
    assert (direct - zv).norm() > 0.001
    assert e.tangent is not None and e.target is not None
    _close(e.tangent.design_matrix().T @ e.target, e.force)
    keep = [0, 1, 3]
    assert batch.weights is not None
    s.set_fixed_batch(
        MeasureBatch(
            ids[keep, None], batch.log_measure[keep], batch.weights[keep], torch.tensor([2, 1, 1])
        )
    )
    compressed = obj.evaluate(h, s)
    _close(compressed.force, e.force)
    for key in ("action_ess", "physical_ess", "action_max_share", "physical_max_share"):
        assert compressed.diagnostics[key] == pytest.approx(e.diagnostics[key])
    est = estimate_shifted_target(h, s, omega=obj.omega, eta=obj.eta)
    assert est.standard_errors is None and est.statistical_status == "missing_chain_metadata"
    s.set_fixed_batch(
        MeasureBatch(
            torch.tensor([[1]] * 4 + [[3]] * 4),
            torch.zeros(8),
            chain_ids=torch.arange(2).repeat_interleave(4),
            time_ids=torch.arange(4).repeat(2),
        )
    )
    frozen = estimate_shifted_target(h, s, omega=obj.omega)
    assert frozen.statistical_status == "static_chains" and frozen.standard_errors is None
    s.set_fixed_batch(TupleBatch(ids[:, None, None], batch.log_measure))
    with pytest.raises(TypeError):
        obj.evaluate(h, s)
    s.set_fixed_batch(None)
    s.sampling = NESMetropolis()
    with pytest.raises(TypeError):
        obj.evaluate(h, s)
    s.sampling = GuidedMixture(guide_strength=0)
    with pytest.raises(ValueError, match="positive"):
        obj.evaluate(h, s)
    for method in ("semistochastic", "direct"):
        s.action_method = method
        with pytest.raises(ValueError, match="exact"):
            obj.evaluate(h, s)
    h, m, s = _system(False, size=2)
    h._mat = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=R)
    with torch.no_grad():
        m.re.copy_(torch.tensor([1.0, 0.0]))
    assert ShiftedTarget(0.5).evaluate(h, s).diagnostics["d"] == pytest.approx(1.25)
    s.set_fixed_batch(MeasureBatch(torch.zeros((2, 1), dtype=torch.long), torch.zeros(2)))
    with pytest.raises(NumericalValueError, match="single"):
        obj.evaluate(h, s)


def _check_network(h, model, mode):
    obj = ShiftedTarget(-0.45, 0.1)
    state = MultiState(h.space, model=model, sampling=ExactSum())
    e = obj.evaluate(h, state, need_tangent=True)
    assert e.tangent is not None and e.target is not None
    X = e.tangent.design_matrix()
    _close(X.T @ e.target, e.force)
    vector = torch.linspace(-1, 1, X.shape[1], dtype=R)
    _close(e.tangent.matvec(vector), X.T @ (X @ vector))
    state.sampling = GuidedMixture(mode="auto", guide_strength=0.3, n_chains=8, n_discard=3)
    state.n_samples = 128
    rng = state.sampler_rng.get_state()
    est = estimate_shifted_target(h, state, omega=obj.omega, eta=obj.eta, seed=442)
    assert est.diagnostics["sampling_mode"] == mode
    assert torch.equal(state.sampler_rng.get_state(), rng) and state.sampler_state is None
    assert est.standard_errors is not None and est.root_status == "unverified"
    guided = obj.evaluate(h, state)
    assert guided.force.isfinite().all()


def test_shifted_physical_ar():
    from nqs_torch.models import NNBF, MLPPhase, SpinAdaptedNNBF, Transformer

    from .test_excited_states import _make_hubbard_3orb, _PlainCorrelator

    torch.manual_seed(734)
    h = _make_hubbard_3orb()
    for m in (
        _PlainCorrelator(3, 4, 6, 42),
        NNBF(h.space, hidden_sizes=(6,), complex_phase=True, dtype=R),
        SpinAdaptedNNBF(h.space, two_s=0, hidden_sizes=(6,), dtype=R),
    ):
        _check_network(h, m, "metropolis")
    for phase in (None, MLPPhase(h.space.dims, hidden_sizes=(16,), dtype=R)):
        _check_network(
            h,
            Transformer(
                h.space,
                d_model=8,
                n_heads=2,
                n_layers=1,
                dim_feedforward=12,
                complex_phase=True,
                phase_model=phase,
                dtype=R,
            ),
            "ar_mixture",
        )
    # A constant much larger than the electronic matrix must cancel before row evaluation.
    from nqs_torch import HamiltonianDriver

    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(3, target=drv.Q(2, 0))
    h1 = np.diag([0.1223, 0.2, -0.324])
    g = np.zeros((3,) * 4)
    state = MultiState(h.space, model=m, sampling=ExactSum())

    def calc(c):
        op = drv.get_qc_hamiltonian(h1e=h1, g2e=g, ecore=c)
        return ShiftedTarget(c + 0.5).evaluate(op, state)

    _close(calc(2.0**42).force, calc(0.0).force)


def test_shifted_tensor_network():
    qtn = pytest.importorskip("quimb.tensor")
    from nqs_torch.models import NeuralTensorNetwork, ProductWavefunction, TensorNetworkWavefunction

    from .test_excited_states import _make_hubbard_3orb, _PlainCorrelator

    h = _make_hubbard_3orb()
    torch.manual_seed(734)
    chain = qtn.MPS_rand_state(3, bond_dim=2, phys_dim=4, seed=27, dtype="float64")
    base = TensorNetworkWavefunction(h.space, chain, site_inds=chain.site_inds, trainable=True)
    _check_network(h, ProductWavefunction(base, _PlainCorrelator(3, 4, 6, 19)), "metropolis")
    from nqs_torch import HamiltonianDriver

    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(4, target=drv.Q(2, 0))
    h = drv.get_qc_hamiltonian(h1e=np.diag(np.arange(4.0)), g2e=np.zeros((4,) * 4))
    graph = qtn.PEPS.rand(2, 2, bond_dim=2, phys_dim=4, dtype="float64", seed=47)
    _check_network(
        h,
        NeuralTensorNetwork(
            h.space, graph, site_inds=graph.site_inds, hidden_size=4, trainable=True
        ),
        "metropolis",
    )


def test_shifted_memory(monkeypatch):
    h, m, s = _system(memory=MemoryPolicy(4 << 20), n_samples=2345)
    batch = MeasureBatch(torch.tensor([[0], [2], [1], [2], [4]]), torch.zeros(5))
    s.set_fixed_batch(batch)
    obj = ShiftedTarget(0.12, 0.04)
    plan = s.plan_memory(h, objective=obj, need_tangent=True, preconditioner=MinSR())
    assert plan is not None and plan["physical_eval_rows_local"] == 5
    assert plan["design_rows_local"] == 20 and plan["design_rows_global_bound"] == 20
    assert plan["neighbor_chunk_size"] > plan["chunk_size"] == len(batch.configurations)
    s.requested_chunk_size = 2
    limited = s.plan_memory(h, objective=obj, need_tangent=True, preconditioner=MinSR())
    assert limited is not None and limited["neighbor_chunk_size"] <= 2
    s.requested_chunk_size = "auto"
    s.plan_memory(h, objective=obj, need_tangent=True, preconditioner=MinSR())
    e = obj.evaluate(h, s, need_tangent=True)
    t = e.tangent
    assert t is not None
    expected = _solve(MinSR(0.1), e).direction
    t.release_cache()

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected explicit design")

    monkeypatch.setattr(t, "design_matrix", forbidden)
    for solver in (
        MatrixFreeSR(0.1, tolerance=1e-11),
        MinSR(0.1, solver="cg", tolerance=1e-11, memory_budget_bytes=4000),
        MinSR(0.1, memory_budget_bytes=10240, verify_blocked_residual=True),
    ):
        _close(_solve(solver, e).direction, expected)
    s.memory = MemoryPolicy(96)
    with pytest.raises(MemoryError):
        s.plan_memory(h, objective=obj)


def test_shifted_transaction(tmp_path, monkeypatch):
    h, m, s = _system(sampling=GuidedMixture(n_chains=4, n_discard=2), n_samples=32)
    stamp = torch.ones(1)
    m.register_buffer("stamp", stamp)
    obj = ShiftedTarget(-0.33, 0.05)
    driver = ExcitedVMC(
        h, state=s, objective=obj, optimizer=torch.optim.AdamW(m.parameters(), lr=0.003)
    )
    driver.step()
    path = tmp_path / "state.chk"
    save_checkpoint(driver, path, fingerprint="toy-complex-201")
    assert load_checkpoint_metadata(path)["excited"]["objective"]["eta"] == 0.05
    record = driver.step()
    params = [p.detach().clone() for p in m.parameters()]
    for mismatch in (replace(obj, omega=0.33), replace(obj, eta=0.0)):
        driver.objective = mismatch
        with pytest.raises(ValueError, match="fingerprint"):
            load_checkpoint(driver, path, fingerprint="toy-complex-201")
        assert driver.iteration == 2
    driver.objective = obj
    load_checkpoint(driver, path, fingerprint="toy-complex-201")
    assert driver.step().loss == record.loss
    rngs = (s.sampler_rng, s.estimator_rng, torch.default_generator)
    chains = s.sampler_state
    assert chains is not None
    opt = driver.optimizer
    saved = opt.step
    grads = [p.grad.clone() for p in m.parameters() if p.grad is not None]
    for fault in (MemoryError, NumericalValueError):
        snapshot = [r.get_state() for r in rngs]

        def fail():
            saved()
            stamp.zero_()
            torch.rand(2)
            raise fault("injection")

        monkeypatch.setattr(opt, "step", fail)
        with pytest.raises(fault):
            driver.step()
        assert driver.iteration == 2 and stamp.item() == 1
        assert s.sampler_state is not None
        _close(chains.configurations, s.sampler_state.configurations)
        for p, v, g in zip(m.parameters(), params, grads, strict=True):
            _close(p, v)
            _close(p.grad, g)
            assert opt.state[p]["step"].item() == 2
        for r, v in zip(rngs, snapshot, strict=True):
            assert torch.equal(r.get_state(), v)
    driver.max_retries = 1

    def retry():
        monkeypatch.setattr(opt, "step", saved)
        raise NumericalValueError("once")

    monkeypatch.setattr(opt, "step", retry)
    assert driver.step().attempts_used == 2
    fixed = MeasureBatch(torch.arange(5)[:, None], torch.zeros(5))
    s.set_fixed_batch(fixed)
    save_checkpoint(driver, path, fingerprint="replay")
    s.set_fixed_batch(replace(fixed, log_measure=torch.arange(5, dtype=R)))
    with pytest.raises(ValueError, match="fixed measure"):
        load_checkpoint(driver, path, fingerprint="replay")
    s.set_fixed_batch(fixed)
    load_checkpoint(driver, path, fingerprint="replay")
    assert obj.evaluate(h, s).measure is fixed


def _worker(rank, path):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method="file://" + path, timeout=timedelta(seconds=45)
    )
    try:
        parallel = SampleParallel(dist.group.WORLD)
        obj = ShiftedTarget(-0.2, 0.12)
        h, _, state = _system(parallel=parallel, memory=MemoryPolicy(1 << 20))
        _, _, single = _system()
        x = torch.arange(5)[:, None]
        logs = torch.linspace(-1, 2, 5, dtype=R)
        single.set_fixed_batch(MeasureBatch(x, logs))
        ref = obj.evaluate(h, single, need_tangent=True)
        for mid in (3, 5):
            sl = slice(0, mid) if rank == 0 else slice(mid, None)
            state.set_fixed_batch(MeasureBatch(x[sl], logs[sl]))
            plan = state.plan_memory(h, objective=obj, need_tangent=True, preconditioner=MinSR())
            assert plan is not None and plan["design_rows_global_bound"] == 20
            ev = obj.evaluate(h, state, need_tangent=True)
            _close(ev.loss, ref.loss)
            _close(ev.force, ref.force)
            assert ev.tangent is not None and ref.tangent is not None
            v = torch.arange(10, dtype=R)
            _close(ev.tangent.matvec(v), ref.tangent.matvec(v))
            for pc in (
                MinSR(0.1),
                MinSR(0.1, gram_storage="sharded", solver="cg", tolerance=1e-11),
            ):
                _close(_solve(pc, ev, parallel).direction, _solve(MinSR(0.1), ref).direction)
        if rank == 0:

            def fail(*args, **kwargs):
                raise MemoryError("local failure")

            state.model.register_forward_pre_hook(fail)
        assert ev.tangent is not None
        with pytest.raises(MemoryError):
            ev.tangent.matvec(v)
        with pytest.raises(MemoryError):
            obj.evaluate(h, state)
    finally:
        dist.destroy_process_group()


def test_shifted_distributed(tmp_path):
    spawn(_worker, args=(str(tmp_path / "store"),), nprocs=2)
