"""Multistate objectives, ansatz composition and external tangent solvers."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch._precision.failure import NumericalFailure, NumericalValueError
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_nes_matrix, estimate_subspace
from nqs_torch.gradient import node_safe_det
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import apply_operator
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import (
    NNBF,
    ProductWavefunction,
    SharedBackboneStates,
    StateCollection,
    TensorNetworkWavefunction,
    Transformer,
    multistate_capabilities,
)
from nqs_torch.objective import NES, OverlapPenalty, SubspaceProjectorPenalty
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState
from tests._fixtures.dense import _DenseOp, _TableState
from tests._fixtures.excited import _make_hubbard_3orb, _PlainCorrelator, _SharedMultiHead


def _external_tangent_step(parallel, device):
    from nqs_torch.optimizer.solver import SolveResult

    h = _make_hubbard_3orb()
    rng = np.random.default_rng(829)
    model = StateCollection([_TableState(h.space, rng.normal(size=9)) for _ in range(2)]).to(device)
    state = MultiState(
        h.space, model=model, sampling=ExactSum(), parallel=parallel, memory=MemoryPolicy(64 << 20)
    )
    objective = NES()
    ev = objective.evaluate(h, state, need_tangent=True)
    assert ev.tangent is not None
    design = ev.tangent.design_matrix()
    matrix = parallel.sum_(design.T @ design)
    matrix.diagonal().add_(0.125)
    reference = torch.linalg.solve(matrix, ev.force)

    class External:
        workspace = 1 << 20
        invalid = False

        def tangent_workspace(self, sizes, rows, samples, ranks):
            assert sum(sizes) == 18 and ranks == parallel.size
            return "matrix_free", self.workspace

        def solve_tangent(self, *, force, tangent, target, parallel, memory_budget_bytes):
            assert self.workspace <= memory_budget_bytes <= 64 << 20
            assert target is not None
            eye = torch.eye(len(force), dtype=force.dtype, device=force.device)
            system = torch.stack([tangent.matvec(col) for col in eye], dim=1) + 0.125 * eye
            x = torch.linalg.solve(system, force)
            err = float((system @ x - force).norm() / force.norm())
            return SolveResult(x, float("nan") if self.invalid and not parallel.rank else err, 1)

    solver = External()
    engine = ExcitedVMC(
        h,
        state=state,
        objective=objective,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.04),
        preconditioner=solver,
    )
    before = nn.utils.parameters_to_vector(model.parameters()).detach()
    for bad, error in ((-1, ValueError), (100 << 20, MemoryError)):
        solver.workspace = bad
        with pytest.raises(error):
            engine.step()
    solver.workspace = 1 << 20
    solver.invalid = True
    with pytest.raises((NumericalFailure, RuntimeError), match="residual|another rank"):
        engine.step()
    assert engine.iteration == 0
    torch.testing.assert_close(nn.utils.parameters_to_vector(model.parameters()), before)
    solver.invalid = False

    def bad_history(optimizer, *_):
        if parallel.rank == 0:
            value = torch.ones(257, device=device, dtype=torch.float64)
            value[97] = float("nan")
            buffers = optimizer.state[next(model.parameters())]
            limit = torch.finfo(torch.float64).max
            buffers["finite"] = torch.tensor(
                complex(limit, limit), device=device, dtype=torch.complex128
            )
            buffers["history"] = [value]

    with (
        engine.optimizer.register_step_post_hook(bad_history),
        pytest.raises(NumericalFailure, match="history|another rank"),
    ):
        engine.step()
    assert engine.iteration == 0 and not engine.optimizer.state
    torch.testing.assert_close(nn.utils.parameters_to_vector(model.parameters()), before)
    report = engine.step()
    assert report.solver_residual is not None
    assert report.solver_residual < 1e-12 and report.solver_iterations == 1
    assert state._memory_plan is not None
    assert state._memory_plan["estimated_design_bytes"] == 0
    assert state._memory_plan["solver_extra_bytes"] == solver.workspace
    torch.testing.assert_close(
        nn.utils.parameters_to_vector(model.parameters()),
        before - 0.04 * reference,
        atol=1e-12,
        rtol=1e-12,
    )
    return engine, before - 0.04 * reference


@pytest.mark.distributed
def test_external_tangent_solver_rollback(distributed_device):
    _external_tangent_step(SampleParallel(dist.group.WORLD), distributed_device)


def test_external_tangent_solver_checkpoint(tmp_path):
    engine, expected = _external_tangent_step(SampleParallel(), torch.device("cpu"))
    path = tmp_path / "external.h5"
    save_checkpoint(engine, path, fingerprint="external")
    engine.step()
    load_checkpoint(engine, path, fingerprint="external")
    assert engine.iteration == 1
    torch.testing.assert_close(
        nn.utils.parameters_to_vector(engine.state.model.parameters()),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )


def _fd_grad(obj, H, state, eps=1e-6):
    ev = obj.evaluate(H, state, need_tangent=False)
    layout = ev.layout
    base = layout.pack_parameters()
    fd = torch.zeros_like(base)
    for idx in range(len(base)):
        for sign, coef in ((+1.0, 1.0), (-1.0, -1.0)):
            vec = base.clone()
            vec[idx] += sign * eps
            with torch.no_grad():
                for p, v in zip(layout.parameters, layout.unflatten(vec), strict=True):
                    p.copy_(v)
            fd[idx] += coef * obj.evaluate(H, state, need_tangent=False).loss.item() / (2 * eps)
    with torch.no_grad():
        for p, v in zip(layout.parameters, layout.unflatten(base), strict=True):
            p.copy_(v)
    return ev, fd


def test_excited_objective_math():
    from nqs_torch.gradient._amplitude import scaled_det_and_action

    rng = np.random.default_rng(101)
    space = Space([[Q(groups=())] * 4])
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_np = 0.5 * (A + A.conj().T)
    H = _DenseOp(space, H_np)

    # Subcase U1.1: Route A complex source FD, gauge invariance, and explicit penalty in SR/MinSR/MF
    r0 = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    r1 = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    psi = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    f0 = StateCollection([r0]).clone_frozen(0)
    f1 = StateCollection([r1]).clone_frozen(0)
    st_a = MultiState(space, model=StateCollection([psi]), sampling=ExactSum())

    for label, obj in (
        ("state_sum", OverlapPenalty(references=[f0, f1], beta=[1.5, 2.2])),
        ("subspace_projector", SubspaceProjectorPenalty(references=[f0, f1], beta=1.9)),
    ):
        ev, fd = _fd_grad(obj, H, st_a)
        assert float((ev.force - fd).abs().max().item()) < 1e-7, f"[U1.1:{label}] FD mismatch"
        ev_t = obj.evaluate(H, st_a, need_tangent=True)
        assert ev_t.tangent is not None and ev_t.target is not None
        X = ev_t.tangent.design_matrix()
        assert float((X.T @ ev_t.target - ev_t.force).abs().max().item()) < 1e-11, (
            f"[U1.1:{label}] X^T y != g"
        )
        lam = 1e-2
        d_sr = solve_natural_gradient(
            SR(diag_shift=lam), force=ev_t.force, tangent=ev_t.tangent, target=ev_t.target
        )
        d_min = solve_natural_gradient(
            MinSR(diag_shift=lam), force=ev_t.force, tangent=ev_t.tangent, target=ev_t.target
        )
        d_mf = solve_natural_gradient(
            MatrixFreeSR(diag_shift=lam, tolerance=1e-12, max_steps=200),
            force=ev_t.force,
            tangent=ev_t.tangent,
            target=ev_t.target,
        )
        assert float((d_sr.direction - d_min.direction).norm().item()) < 1e-10, (
            f"[U1.1:{label}] SR!=MinSR"
        )
        assert float((d_sr.direction - d_mf.direction).norm().item()) < 1e-9, (
            f"[U1.1:{label}] SR!=MF"
        )
        ev_zero = OverlapPenalty(references=[], beta=0.0).evaluate(H, st_a, need_tangent=True)
        d_zero = solve_natural_gradient(
            MinSR(diag_shift=lam),
            force=ev_zero.force,
            tangent=ev_zero.tangent,
            target=ev_zero.target,
        )
        assert float((d_min.direction - d_zero.direction).norm().item()) > 1e-3, (
            f"[U1.1:{label}] penalty was dropped by MinSR"
        )

    # Complex phase & amplitude scaling invariance of reference
    c_scale = 2.9 * np.exp(1j * 0.87)
    assert r0.im is not None
    vec0 = r0.re.detach().numpy() + 1j * r0.im.detach().numpy()
    f0_scaled = StateCollection(
        [_TableState(space, (c_scale * vec0).real, (c_scale * vec0).imag)]
    ).clone_frozen(0)
    ev1 = OverlapPenalty(references=[f0], beta=2.0).evaluate(H, st_a)
    ev2 = OverlapPenalty(references=[f0_scaled], beta=2.0).evaluate(H, st_a)
    assert abs(ev1.loss.item() - ev2.loss.item()) < 1e-13, (
        "[U1.1] reference phase/scale not invariant"
    )
    assert float((ev1.force - ev2.force).abs().max().item()) < 1e-13

    # Subcase U1.2: NES K=1 degeneration equals Route A (beta=0)
    ev_a0 = OverlapPenalty(references=[], beta=0.0).evaluate(H, st_a, need_tangent=True)
    ev_b1 = NES(energy_reduction="sum").evaluate(H, st_a, need_tangent=True)
    assert abs(ev_a0.loss.item() - ev_b1.loss.item()) < 1e-13, "[U1.2] K=1 loss mismatch"
    assert float((ev_a0.force - ev_b1.force).abs().max().item()) < 1e-12, (
        "[U1.2] K=1 force mismatch"
    )
    assert ev_a0.tangent is not None
    X_a0 = ev_a0.tangent.design_matrix()
    G_a0 = X_a0.T @ X_a0
    assert ev_b1.tangent is not None
    X_b1 = ev_b1.tangent.design_matrix()
    G_b1 = X_b1.T @ X_b1
    assert float((G_a0 - G_b1).abs().max().item()) < 1e-12, "[U1.2] K=1 metric mismatch"

    one_state = MultiState(
        space,
        model=st_a.model,
        sampling=NESMetropolis(mode="guided", n_chains=4, n_discard=2),
        n_samples=12,
        seed=184,
    )
    guided = ExcitedVMC(
        H,
        state=one_state,
        objective=NES(),
        optimizer=torch.optim.SGD(one_state.model.parameters(), lr=1e-3),
        preconditioner=MinSR(diag_shift=1e-2),
    )
    guided.step()
    assert guided.iteration == 1

    # Subcase U1.3: NES K=2,3 sum vs mean scaling, FD, and tuple expectation identity E[Phi^{-1} B] = S^{-1} H
    fam2 = StateCollection(
        [_TableState(space, rng.normal(size=4), rng.normal(size=4)) for _ in range(2)]
    )
    st2 = MultiState(space, model=fam2, sampling=ExactSum())
    ev_sum, fd_sum = _fd_grad(NES(energy_reduction="sum"), H, st2)
    ev_mean = NES(energy_reduction="mean").evaluate(H, st2, need_tangent=True)
    ev_sum_t = NES(energy_reduction="sum").evaluate(H, st2, need_tangent=True)
    assert float((ev_sum.force - fd_sum).abs().max().item()) < 1e-7, "[U1.3] NES FD mismatch"
    assert abs(ev_sum.loss.item() - 2.0 * ev_mean.loss.item()) < 1e-12, "[U1.3] mean reduction loss"
    assert float((ev_sum.force - 2.0 * ev_mean.force).abs().max().item()) < 1e-12, (
        "[U1.3] mean force"
    )
    assert ev_sum_t.tangent is not None
    X_sum = ev_sum_t.tangent.design_matrix()
    G_sum = X_sum.T @ X_sum
    assert ev_mean.tangent is not None
    X_mean = ev_mean.tangent.design_matrix()
    G_mean = X_mean.T @ X_mean
    assert float((G_sum - 2.0 * G_mean).abs().max().item()) < 1e-12, "[U1.3] mean metric scaling"

    # R4/§2.4: sum vs mean with scaled ridge (lambda_mean = lambda_sum / K) yields identical direction,
    # whereas fixed absolute ridge yields a distinct direction
    sol_sum = solve_natural_gradient(
        SR(diag_shift=0.04), force=ev_sum_t.force, tangent=ev_sum_t.tangent, target=ev_sum_t.target
    )
    sol_mean_scaled = solve_natural_gradient(
        SR(diag_shift=0.02), force=ev_mean.force, tangent=ev_mean.tangent, target=ev_mean.target
    )
    sol_mean_abs = solve_natural_gradient(
        SR(diag_shift=0.04), force=ev_mean.force, tangent=ev_mean.tangent, target=ev_mean.target
    )
    torch.testing.assert_close(sol_sum.direction, sol_mean_scaled.direction, atol=1e-11, rtol=1e-11)
    assert float((sol_sum.direction - sol_mean_abs.direction).abs().max().item()) > 1e-4, (
        "[U1.3] fixed absolute ridge must differ between sum and mean reductions"
    )

    # Tuple expectation identity E_det[Phi^{-1} B] == S^{-1} H
    x_all = space.index.unrank(torch.arange(4))
    with torch.no_grad():
        Psi = fam2.amplitude(x_all)
        HPsi = apply_operator(H, fam2, x_all)
        S_ex = Psi.mH @ Psi
        H_ex = Psi.mH @ HPsi
        all_t = torch.tensor([[i, j] for i in range(4) for j in range(4)], dtype=torch.int64)
        Phi_t, B_t = Psi[all_t], HPsi[all_t]
        w_t = node_safe_det(Phi_t).abs().square()
        nz = w_t > 1e-24
        mean_L = (
            (w_t[nz] / w_t[nz].sum())[:, None, None] * torch.linalg.solve(Phi_t[nz], B_t[nz])
        ).sum(dim=0)
        assert float((mean_L - torch.linalg.solve(S_ex, H_ex)).abs().max().item()) < 1e-12, (
            "[U1.3] tuple expectation identity failed"
        )
        # Independent NumPy matrix mean and Born weights, with no training derivatives.
        phi_np = Psi.numpy()[all_t.numpy()]
        weights_np = np.abs(np.linalg.det(phi_np)) ** 2
        keep = all_t[:, 0] != all_t[:, 1]
        born = TupleBatch(
            x_all[all_t[keep]],
            torch.tensor(np.log(weights_np[keep])),
            weights=torch.tensor(weights_np[keep]),
        )
        full_weights = torch.tensor(weights_np).masked_fill(~keep, 0.0)
        padded_born = TupleBatch(x_all[all_t], full_weights.log(), weights=full_weights)
        expected = np.linalg.eigvals(
            np.linalg.solve(
                Psi.numpy().conj().T @ Psi.numpy(), Psi.numpy().conj().T @ H_np @ Psi.numpy()
            )
        )
        for chunk in (1, 2, 3, 32):
            matrix = estimate_nes_matrix(H, states=fam2, sampling=born, chunk_size=chunk)
            np.testing.assert_allclose(
                matrix.eigenvalues.numpy(),
                expected[np.argsort(expected.real)],
                atol=1e-11,
                rtol=1e-11,
            )
            assert matrix.n_tuples == 12 and matrix.relative_eigen_residual < 1e-12
        padded = estimate_nes_matrix(H, states=fam2, sampling=padded_born, chunk_size=3)
        torch.testing.assert_close(padded.matrix, matrix.matrix, atol=1e-11, rtol=1e-11)
        bad_weights = full_weights.clone()
        bad_weights[0] = 1.0
        with pytest.raises(NumericalValueError, match="singular Phi"):
            estimate_nes_matrix(H, states=fam2, sampling=replace(padded_born, weights=bad_weights))

    for chunk in (1, 2, 3, 32):
        born_state = MultiState(
            space, model=fam2, sampling=NESMetropolis(mode="born"), n_samples=12, chunk_size=chunk
        )
        born_state.set_fixed_batch(born)
        actual = NES().evaluate(H, born_state, need_tangent=True)
        assert actual.tangent is not None and actual.target is not None
        design = actual.tangent.design_matrix()
        torch.testing.assert_close(actual.loss, ev_sum_t.loss, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(actual.force, ev_sum_t.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(design.T @ actual.target, actual.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(design.T @ design, G_sum, atol=1e-9, rtol=1e-9)

    born_state.set_fixed_batch(padded_born)
    padded_objective = NES().evaluate(H, born_state, need_tangent=True)
    assert padded_objective.tangent is not None
    torch.testing.assert_close(padded_objective.force, actual.force, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(padded_objective.tangent.design_matrix(), design)

    class _LogPair(nn.Module):
        def __init__(self, column):
            super().__init__()
            self.column = column
            self.theta = nn.Parameter(torch.tensor([0.0, -200.0], dtype=torch.float64))

        def forward(self, x):
            i = x[:, 0]
            vals = self.theta[i // 4]
            return vals.masked_fill(i % 4 != self.column, -torch.inf)

        def amplitude(self, x, *, log_scale=0.0):
            return (self(x) - log_scale).exp()

    scaled_space = Space([[Q(groups=())] * 8])
    scaled_h = _DenseOp(scaled_space, np.diag([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0]))
    heads = [_LogPair(i) for i in range(4)]
    family = StateCollection(heads)
    scaled = MultiState(
        scaled_space, model=family, sampling=NESMetropolis(mode="guided"), n_samples=2
    )
    scaled.set_fixed_batch(
        TupleBatch(
            torch.arange(8).reshape(2, 4, 1),
            torch.tensor([0.0, -1600.0], dtype=torch.float64),
        )
    )
    result = NES().evaluate(scaled_h, scaled, need_tangent=True)
    assert result.tangent is not None and result.target is not None
    # Both measure-normalized determinants equal one; the action is 10 and 14.
    expected = torch.tensor([-2.0, 2.0] * 4, dtype=torch.float64)
    torch.testing.assert_close(result.loss, expected.new_tensor(12.0), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(result.force, expected, atol=1e-12, rtol=1e-12)
    x_design = result.tangent.design_matrix()
    assert x_design.square().sum() > 0
    torch.testing.assert_close(x_design.T @ result.target, expected, atol=1e-12, rtol=1e-12)

    # A finite weak row can underflow before the determinant and still carry an exact action.
    with torch.no_grad():
        for head in heads:
            head.theta[1] = -800.0
    weak = TupleBatch(
        torch.arange(8).reshape(2, 4, 1),
        torch.tensor([0.0, -6400.0], dtype=torch.float64),
    )
    for mode in ("born", "guided"):
        run = MultiState(
            scaled_space, model=family, sampling=NESMetropolis(mode=mode), n_samples=2, chunk_size=4
        )
        run.set_fixed_batch(weak)
        result = NES().evaluate(scaled_h, run, need_tangent=True)
        assert result.tangent is not None and result.target is not None
        design = result.tangent.design_matrix()
        torch.testing.assert_close(result.loss, expected.new_tensor(12.0), atol=1e-12, rtol=0)
        torch.testing.assert_close(result.force, expected, atol=1e-12, rtol=0)
        torch.testing.assert_close(design.T @ result.target, expected, atol=1e-12, rtol=0)
    matrix = estimate_nes_matrix(scaled_h, states=family, sampling=weak, chunk_size=4)
    torch.testing.assert_close(
        matrix.eigenvalues.real, expected.new_tensor([1.5, 2.5, 3.5, 4.5]), atol=1e-12, rtol=0
    )

    class _WidePair(nn.Module):
        def __init__(self, column):
            super().__init__()
            self.column = column
            self.theta = nn.Parameter(torch.tensor([0.0, -800.0], dtype=torch.float64))

        def forward(self, x):
            index = x[:, 0]
            diagonal = index % 2 == self.column
            log_values = self.theta[index // 2]
            return torch.where(
                diagonal, log_values, (log_values - 1400).masked_fill(index < 2, -torch.inf)
            )

        def amplitude(self, x, *, log_scale=0.0):
            return (self(x) - log_scale).exp()

    # Keeping both finite entries in each weak row gives a raw product above FP64.
    # The guide-normalized determinant and its first derivative are both finite.
    wide_space = Space([[Q(groups=())] * 4])
    wide_h = _DenseOp(wide_space, np.diag([1.0, 2.0, 4.0, 5.0]))
    wide = MultiState(
        wide_space,
        model=StateCollection([_WidePair(0), _WidePair(1)]),
        sampling=NESMetropolis(mode="guided"),
        n_samples=2,
    )
    wide.set_fixed_batch(
        TupleBatch(torch.arange(4).reshape(2, 2, 1), expected.new_tensor([0.0, -3200.0]))
    )
    result = NES().evaluate(wide_h, wide, need_tangent=True)
    assert result.tangent is not None and result.target is not None
    assert result.diagnostics["n_scaled_det_fallback"] == 1
    wide_force = expected.new_tensor([-3.0, 3.0] * 2)
    torch.testing.assert_close(result.loss, expected.new_tensor(6.0), atol=2e-12, rtol=0)
    torch.testing.assert_close(result.force, wide_force, atol=2e-12, rtol=0)
    design = result.tangent.design_matrix()
    torch.testing.assert_close(design.T @ result.target, wide_force, atol=2e-12, rtol=0)
    direction = expected.new_tensor([1.0, 2.0, -1.0, 3.0])
    torch.testing.assert_close(
        result.tangent.jvp(direction), design @ direction, atol=2e-12, rtol=0
    )
    torch.testing.assert_close(
        result.tangent.adjoint(result.target), wide_force, atol=2e-12, rtol=0
    )

    # A moving node retains a finite action after out-of-range terms cancel.
    pole = math.exp(400.0)
    nodal_phi = expected.new_full((2, 2), pole)
    nodal_action = expected.new_tensor([[math.exp(500), math.exp(500)], [1 / pole, 0.0]])
    det, action = scaled_det_and_action(nodal_phi, nodal_action, expected.new_tensor(0.0))
    torch.testing.assert_close(det, expected.new_tensor(0.0))
    torch.testing.assert_close(action, expected.new_tensor(-1.0))

    # Shrink before rotating a cotangent or tangent with finite FP64 components.
    size = math.exp(550.0)
    phase = complex(1, 1) / math.sqrt(2)
    complex_phi = torch.diag(torch.tensor([size, size * phase], dtype=torch.complex128))
    complex_direction = torch.zeros_like(complex_phi)
    huge_cotangent = complex_phi.new_tensor(complex(1.5e308, 1.5e308))
    complex_direction[0, 0] = huge_cotangent
    log_multiplier = expected.new_tensor(-1100.0)

    def normalized_det(matrix):
        return node_safe_det(matrix, log_multiplier=log_multiplier)

    jvp = torch.func.jvp(normalized_det, (complex_phi,), (complex_direction,))[1]
    vjp = torch.autograd.grad(
        normalized_det(complex_phi.requires_grad_()), complex_phi, huge_cotangent
    )[0]
    shrunk = 1.5e308 * math.exp(-550.0)
    torch.testing.assert_close(
        jvp, complex_phi.new_tensor(complex(shrunk, shrunk) * phase), rtol=1e-12, atol=0
    )
    torch.testing.assert_close(
        vjp[0, 0],
        complex_phi.new_tensor(complex(shrunk, shrunk) * phase.conjugate()),
        rtol=1e-12,
        atol=0,
    )

    two_state_space = Space([[Q(groups=())] * 5])
    high = math.exp(600.0)
    high_action = np.diag([1.0, 2.0, 0.0, 0.0, 0.0])
    high_action[2, 4] = high_action[4, 2] = 1.0
    strong_action = _DenseOp(two_state_space, high_action)
    strong_family = StateCollection(
        [
            _TableState(two_state_space, [1.0, 0.0, 1.0, 0.0, high]),
            _TableState(two_state_space, [0.0, 1.0, 0.0, math.exp(-400.0), 0.0]),
        ]
    )
    strong_family.requires_grad_(False)
    strong = MultiState(
        two_state_space, model=strong_family, sampling=NESMetropolis(mode="guided"), n_samples=2
    )
    strong.set_fixed_batch(
        TupleBatch(
            torch.arange(4).reshape(2, 2, 1),
            torch.tensor([0.0, -800.0], dtype=torch.float64),
        )
    )
    result = NES().evaluate(strong_action, strong)
    # The large raw action is multiplied by one small cofactor. Scaling each
    # matrix entry by exp(200) would overflow before forming that product.
    torch.testing.assert_close(
        result.loss, expected.new_tensor((3.0 + high) / 2), rtol=1e-12, atol=0
    )

    diagonal = _DenseOp(two_state_space, np.diag([1.0, 2.0, 3.0, 4.0, 0.0]))
    nodal_family = StateCollection(
        [
            _TableState(two_state_space, [1.0, 0.0, 0.0, 0.0, 0.0]),
            _TableState(two_state_space, [0.0, 1.0, 1.0, 1.0, 0.0]),
        ]
    )
    nodal = MultiState(
        two_state_space, model=nodal_family, sampling=NESMetropolis(mode="guided"), n_samples=2
    )
    nodal.set_fixed_batch(
        TupleBatch(
            torch.arange(4).reshape(2, 2, 1), torch.tensor([0.0, -3200.0], dtype=torch.float64)
        )
    )
    result = NES().evaluate(diagonal, nodal, need_tangent=True)
    torch.testing.assert_close(result.loss, expected.new_tensor(3.0))
    torch.testing.assert_close(result.force, torch.zeros_like(result.force))

    class _WideTangent(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros((), dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            label = x[:, 0]
            primal = ((label == 0) | (label == 2)).to(torch.float64)
            slope = (label == 2).to(torch.float64) * math.exp(350.0)
            return (primal + self.weight * slope) * (-torch.as_tensor(log_scale)).exp()

        def forward(self, x):
            return self.amplitude(x).abs().log()

    frozen_tail = _TableState(two_state_space, [0.0, 1.0, 0.0, math.exp(-720.0), 0.0])
    frozen_tail.requires_grad_(False)
    wide = MultiState(
        two_state_space,
        model=StateCollection([_WideTangent(), frozen_tail]),
        sampling=NESMetropolis(mode="guided"),
        n_samples=2,
    )
    wide.set_fixed_batch(
        TupleBatch(
            torch.arange(4).reshape(2, 2, 1), torch.tensor([0.0, -1440.0], dtype=torch.float64)
        )
    )
    result = NES().evaluate(diagonal, wide, need_tangent=True)
    assert result.tangent is not None
    design = result.tangent.design_matrix()
    jvp = result.tangent.jvp(torch.ones((1,), dtype=torch.float64))
    realified = torch.cat((jvp.real, jvp.imag)) if jvp.is_complex() else jvp
    torch.testing.assert_close(realified, design[:, 0], rtol=1e-10, atol=0)
    assert bool(jvp.square().isfinite().all())


def test_three_ansatz_excited_workflows():
    H = _make_hubbard_3orb()
    ed = H.diagonalize(k=3, representation="dense").eigenvalues.numpy()
    beta_toy = float(ed[-1] - ed[0]) + 0.5

    def make_model(kind, seed):
        torch.manual_seed(seed)
        if kind == "physical":
            return NNBF(
                H.space,
                hidden_sizes=(8,),
                n_determinants=2,
                complex_phase=True,
                dtype=torch.float64,
            )
        if kind == "transformer":
            return Transformer(
                H.space,
                d_model=16,
                n_heads=2,
                n_layers=1,
                dim_feedforward=32,
                complex_phase=True,
                dtype=torch.float64,
            )
        if kind == "plain_module":
            return _PlainCorrelator(n_sites=3, d_loc=4, hidden=12, seed=seed)
        if kind == "tn_hybrid":
            qtn = pytest.importorskip("quimb.tensor")
            rng = np.random.default_rng(seed)
            tn = qtn.TensorNetwork(
                [
                    qtn.Tensor(rng.normal(size=(4, 2)), inds=("s0", "b0")),
                    qtn.Tensor(rng.normal(size=(2, 4, 2)), inds=("b0", "s1", "b1")),
                    qtn.Tensor(rng.normal(size=(2, 4)), inds=("b1", "s2")),
                ]
            )
            base = TensorNetworkWavefunction(
                H.space,
                tn,
                site_inds=("s0", "s1", "s2"),
                trainable=True,
                memory_budget_bytes=128 << 20,
            )
            return ProductWavefunction(
                base, _PlainCorrelator(n_sites=3, d_loc=4, hidden=8, seed=seed + 10)
            )
        raise ValueError(kind)

    for kind in ("physical", "transformer", "plain_module", "tn_hybrid"):
        # Route A FullSum (2 roots) + frozen independent evaluation
        refs = []
        for root in range(2):
            fam = StateCollection([make_model(kind, 10 + root)])
            st = MultiState(H.space, model=fam, sampling=ExactSum())
            ExcitedVMC(
                H,
                state=st,
                objective=OverlapPenalty(references=refs, beta=beta_toy),
                optimizer=torch.optim.Adam(fam.parameters(), lr=0.03),
            ).run(n_steps=120)
            refs.append(st.freeze(0))
        est_a = estimate_subspace(H, states=refs, sampling=ExactSum())
        assert float(np.max(np.abs(est_a.energies.numpy() - ed[:2]))) < 0.08, (
            f"[U4:{kind}:A] {est_a.energies}"
        )

        # Route B FullSum (2 roots jointly) + frozen evaluation
        fam_b = StateCollection([make_model(kind, 200 + r) for r in range(2)])
        st_b = MultiState(H.space, model=fam_b, sampling=ExactSum())
        ExcitedVMC(
            H, state=st_b, objective=NES(), optimizer=torch.optim.Adam(fam_b.parameters(), lr=0.02)
        ).run(n_steps=200)
        est_b = estimate_subspace(H, states=fam_b, sampling=ExactSum())
        assert float(np.max(np.abs(est_b.energies.numpy() - ed[:2]))) < 0.08, (
            f"[U4:{kind}:B] {est_b.energies}"
        )

        # Route B MC smoke step on the exact same driver
        st_mc = MultiState(
            H.space,
            model=fam_b,
            sampling=NESMetropolis(
                guide=H.space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=4,
            ),
            n_samples=32,
            seed=9,
        )
        step_mc = ExcitedVMC(
            H, state=st_mc, objective=NES(), optimizer=torch.optim.Adam(fam_b.parameters(), lr=1e-3)
        ).step()
        assert np.isfinite(step_mc.loss), f"[U4:{kind}:MC] nonfinite loss"

    # Shared-head multi-state model (parameters registered once!)
    shared = SharedBackboneStates(_SharedMultiHead(H.space, n_states=2, seed=42), n_states=2)
    assert multistate_capabilities(shared).has_shared_parameters
    st_sh = MultiState(H.space, model=shared, sampling=ExactSum())
    ExcitedVMC(
        H, state=st_sh, objective=NES(), optimizer=torch.optim.Adam(shared.parameters(), lr=0.03)
    ).run(n_steps=120)
    est_sh = estimate_subspace(H, states=shared, sampling=ExactSum())
    assert float(np.max(np.abs(est_sh.energies.numpy() - ed[:2]))) < 0.08, (
        f"[U4:shared_head] {est_sh.energies}"
    )
