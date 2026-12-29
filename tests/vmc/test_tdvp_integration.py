"""Time-dependent operators, adaptive integration and lattice references."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from scipy.linalg import expm
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import TDVPContractError, integrators, operators, solvers
from nqs_torch.dynamics._tangent import FullSumTangentMap
from nqs_torch.dynamics.integrators import phase_aligned_ray_distance
from nqs_torch.vqs import FullSumState

from ._tdvp import (
    HolomorphicComplexRBM,
    LogStateVector,
    _build_hofstadter_obc,
    _build_ising,
    _build_single_spin_op,
    _kronecker_matrix,
)


def test_u4_ode_order_time_dependent_quench_and_adaptive():
    control = integrators.RK23(norm="parameter", atol=0.0, rtol=1e-4)
    z = torch.zeros(2, dtype=torch.float64)
    assert (
        control._error_ratio(
            z, theta=z, theta_high=z, theta_low=z, raw_metric_matvec=None, context={}
        )
        == 0
    )
    # Part 1: Smooth rotating-field analytical oracle
    # H(t) = cos(w t) X + sin(w t) Y + h_z Z
    # U(t) = exp(-i w t Z / 2) exp(-i t [X + (h_z - w/2) Z])
    omega, hz, T = 1.7, 0.6, 0.4
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    U_exact = expm(-0.5j * omega * T * sz) @ expm(-1j * T * (sx + (hz - 0.5 * omega) * sz))
    psi0 = np.array([0.8, 0.6 * np.exp(0.5j)], dtype=np.complex128)
    psi_exact = torch.from_numpy(U_exact @ psi0)
    H0 = _build_single_spin_op(1.0, 0.0, hz)

    # Accepted endpoints keep their global cadence across repeated run calls.
    logged = []
    driver = TDVP(
        state=FullSumState(H0.space, LogStateVector(H0.space, torch.from_numpy(psi0.copy()))),
        operator=H0,
        integrator=integrators.RK4(dt=0.01),
    )
    driver.run(n_steps=2, log=logged.append, log_every=3)
    driver.run(n_steps=3, log=logged.append, log_every=3)
    driver.run(t_end=0.10, log=logged.append, log_every=3)
    assert [r.step for r in logged] == [2, 3, 5, 6, 9, 10]
    logged.clear()
    driver.run(t_end=0.15, times=[0.12], log=logged.append, observe={"E": H0})
    np.testing.assert_allclose([r.time for r in logged], [0.12, 0.15])
    assert all(r.observables is not None for r in logged)

    def H_rot(t):
        return _build_single_spin_op(np.cos(omega * t), np.sin(omega * t), hz)

    def _run_rot(integ, sched):
        m = LogStateVector(H0.space, torch.from_numpy(psi0))
        s = FullSumState(H0.space, m)
        TDVP(
            state=s,
            operator=sched,
            propagation="real",
            solver=solvers.Spectral(hard_cutoff=1e-12),
            integrator=integ,
        ).run(t_end=T)
        _, z, _, _ = s.normalized_state()
        return phase_aligned_ray_distance(z, psi_exact, SampleParallel())

    # Heun O(h^2) ratio in [3.5, 4.5]
    heun_errs = [_run_rot(integrators.Heun(dt=h), H_rot) for h in (0.04, 0.02, 0.01)]
    assert 3.5 <= heun_errs[0] / heun_errs[1] <= 4.5
    assert 3.5 <= heun_errs[1] / heun_errs[2] <= 4.5

    # RK4 O(h^4) ratio in [12, 20]
    rk4_errs = [_run_rot(integrators.RK4(dt=h), H_rot) for h in (0.08, 0.04, 0.02)]
    assert 12.0 <= rk4_errs[0] / rk4_errs[1] <= 20.0
    assert 12.0 <= rk4_errs[1] / rk4_errs[2] <= 20.0

    # H(t) + c(t) I leaves projective trajectory invariant
    def H_rot_shifted(t):
        return _build_single_spin_op(
            np.cos(omega * t), np.sin(omega * t), hz, shift=2.5 * np.sin(3.0 * t) + 1.3
        )

    m_a = LogStateVector(H0.space, torch.from_numpy(psi0))
    m_b = LogStateVector(H0.space, torch.from_numpy(psi0))
    s_a, s_b = FullSumState(H0.space, m_a), FullSumState(H0.space, m_b)
    TDVP(state=s_a, operator=H_rot, integrator=integrators.RK4(dt=0.02)).run(t_end=T)
    TDVP(state=s_b, operator=H_rot_shifted, integrator=integrators.RK4(dt=0.02)).run(t_end=T)
    _, za, _, _ = s_a.normalized_state()
    _, zb, _, _ = s_b.normalized_state()
    assert phase_aligned_ray_distance(za, zb, SampleParallel()) < 1e-11

    # Part 2: Non-commuting piecewise quench at tq = 0.37 with default dt = 0.1
    Ha = _build_single_spin_op(1.2, 0.0, 0.4)
    Hb = _build_single_spin_op(0.0, -0.9, 1.1)
    Ha_m = _kronecker_matrix(1, [(1.2, {0: "X"}), (0.4, {0: "Z"})])
    Hb_m = _kronecker_matrix(1, [(-0.9, {0: "Y"}), (1.1, {0: "Z"})])
    tq, Tq = 0.37, 0.65
    psi_q_ed = torch.from_numpy(expm(-1j * Hb_m * (Tq - tq)) @ expm(-1j * Ha_m * tq) @ psi0)
    sched_q = operators.PiecewiseOperator(
        [
            operators.QuenchSegment(0.0, tq, Ha, label="pre"),
            operators.QuenchSegment(tq, Tq, Hb, label="post"),
        ]
    )
    m_q = LogStateVector(H0.space, torch.from_numpy(psi0))
    s_q = FullSumState(H0.space, m_q)
    hist_q = TDVP(
        state=s_q,
        operator=sched_q,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.RK4(dt=0.01),
    ).run(t_end=Tq)
    assert any(abs(r.time - tq) < 1e-12 for r in hist_q)
    _, z_q, _, _ = s_q.normalized_state()
    assert phase_aligned_ray_distance(z_q, psi_q_ed, SampleParallel()) < 1e-8

    # A step aimed at the end time is clipped by the quench first.
    logged.clear()
    split = TDVP(
        state=FullSumState(H0.space, LogStateVector(H0.space, torch.from_numpy(psi0.copy()))),
        operator=sched_q,
        integrator=integrators.RK4(dt=Tq),
    ).run(t_end=Tq, log_every=10, log=logged.append, observe={"E": Hb})
    assert [r.time for r in logged] == [Tq]
    assert split[0].time == tq and split[0].observables is None
    assert split[-1].observables is not None

    # Unversioned mutable H(t) is rejected; versioned revision succeeds
    def bad_mutable(t):
        return Ha  # same object identity at different t with no .revision change

    with pytest.raises(ValueError, match="revision"):
        TDVP(
            state=FullSumState(H0.space, LogStateVector(H0.space, torch.from_numpy(psi0))),
            operator=bad_mutable,
            integrator=integrators.Heun(dt=0.05),
        ).step()

    # Part 3: FullSum adaptive RK23 & RK45 (state, qgt, parameter norms; tightening tol lowers error)
    err_loose = _run_rot(integrators.RK23(dt=0.1, atol=1e-3, rtol=0.0, norm="state"), H_rot)
    err_tight = _run_rot(integrators.RK23(dt=0.1, atol=1e-6, rtol=0.0, norm="state"), H_rot)
    assert err_tight < err_loose and err_tight < 1e-5

    err_rk45_state = _run_rot(integrators.RK45(dt=0.1, atol=1e-8, rtol=0.0, norm="state"), H_rot)
    err_rk45_qgt = _run_rot(integrators.RK45(dt=0.1, atol=1e-8, rtol=0.0, norm="qgt"), H_rot)
    err_rk45_param = _run_rot(
        integrators.RK45(dt=0.1, atol=1e-8, rtol=0.0, norm="parameter"), H_rot
    )
    assert err_rk45_state < 1e-7
    assert err_rk45_qgt < 1e-7
    assert err_rk45_param < 1e-7

    # Part 4: MatrixFree adaptive QGT norm uses TRUE frozen stage-0 metric G_raw(theta_0),
    # matching Dense adaptive QGT norm to machine precision while releasing stage caches!
    H2_qgt = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    m_dense_qgt = HolomorphicComplexRBM(2, 2, seed=409)
    m_mf_qgt = deepcopy(m_dense_qgt)
    fs_dense_qgt = FullSumState(H2_qgt.space, m_dense_qgt)
    fs_mf_qgt = FullSumState(H2_qgt.space, m_mf_qgt)
    d_dense_qgt = TDVP(
        state=fs_dense_qgt,
        operator=H2_qgt,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.RK23(dt=0.2, adaptive=True, atol=1e-2, rtol=0.0, norm="qgt"),
    )
    d_mf_qgt = TDVP(
        state=fs_mf_qgt,
        operator=H2_qgt,
        solver=solvers.MatrixFree(diag_shift=1e-2, tolerance=1e-12, max_steps=200),
        integrator=integrators.RK23(dt=0.2, adaptive=True, atol=1e-2, rtol=0.0, norm="qgt"),
    )
    rec_dense = d_dense_qgt.step()
    rec_mf = d_mf_qgt.step()
    assert rec_dense.error_ratio is not None and rec_mf.error_ratio is not None
    np.testing.assert_allclose(rec_mf.error_ratio, rec_dense.error_ratio, atol=1e-9, rtol=1e-8)
    # Verify per-stage cache release: McLachlanRHS releases Jacobian/design caches after evaluate()
    ev_check = fs_dense_qgt.rayleigh_data(H2_qgt)
    t_check = FullSumTangentMap(fs_dense_qgt, ev_check)
    _ = t_check.dense_metric()
    assert t_check._jacobian_cache is not None and t_check._design_cache is not None
    t_check.release_caches()
    assert t_check._jacobian_cache is None and t_check._design_cache is None

    # Part 5: RK velocity storage ownership (input alias + reused output buffer, Heun & RK4)
    # and strict velocity shape/dtype/device validation.
    from nqs_torch.dynamics import RHSResult

    theta0 = torch.tensor([1.0], dtype=torch.float64)
    theta0_orig = theta0.clone()

    class _AliasLinearRHS:
        """Returns input parameter tensor directly (tests input aliasing)."""

        def evaluate(self, time, parameters, context):
            return RHSResult(velocity=parameters, diagnostics={})

    class _ReusedBufferLinearRHS:
        """Reuses one internal output buffer across stages and mutates it externally."""

        def __init__(self):
            self.buf = torch.zeros(1, dtype=torch.float64)

        def evaluate(self, time, parameters, context):
            self.buf.copy_(parameters)
            return RHSResult(velocity=self.buf, diagnostics={})

    # Minimal oracle: dtheta/dt = theta, theta0 = 1, h = 0.1
    # Heun: 1 + 0.1*(1 + 1.1)/2 = 1.105 (aliasing bug gave 1.11)
    # RK4:  1 + 0.1 + 0.1^2/2 + 0.1^3/6 + 0.1^4/24 = 1.1051708333333333
    heun_exact = 1.105
    rk4_exact = 1.0 + 0.1 + 0.01 / 2.0 + 0.001 / 6.0 + 0.0001 / 24.0
    for integ_alias, exact_val in (
        (integrators.Heun(dt=0.1), heun_exact),
        (integrators.RK4(dt=0.1), rk4_exact),
    ):
        att_alias = integ_alias.attempt(_AliasLinearRHS(), 0.0, theta0, 0.1, {})
        np.testing.assert_allclose(att_alias.theta_next.item(), exact_val, atol=1e-14, rtol=0.0)
        assert att_alias.stage0_velocity is not None
        np.testing.assert_allclose(att_alias.stage0_velocity.item(), 1.0, atol=1e-14, rtol=0.0)
        assert torch.equal(theta0, theta0_orig)

        rhs_buf = _ReusedBufferLinearRHS()
        att_buf = integ_alias.attempt(rhs_buf, 0.0, theta0, 0.1, {})
        rhs_buf.buf.fill_(999.0)  # overwriting buffer after return must not affect saved outputs
        np.testing.assert_allclose(att_buf.theta_next.item(), exact_val, atol=1e-14, rtol=0.0)
        assert att_buf.stage0_velocity is not None
        np.testing.assert_allclose(att_buf.stage0_velocity.item(), 1.0, atol=1e-14, rtol=0.0)
        assert torch.equal(theta0, theta0_orig)

    # Reject wrong shape (preventing silent broadcast), complex dtype, and float32 mismatch
    theta2 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    for bad_vel, exc_type in (
        (torch.tensor([1.0], dtype=torch.float64), ValueError),
        (torch.tensor([[1.0, 2.0]], dtype=torch.float64), ValueError),
        (torch.tensor([1.0 + 0j, 2.0 + 0j], dtype=torch.complex128), TypeError),
        (torch.tensor([1.0, 2.0], dtype=torch.float32), TypeError),
    ):

        class _BadVelRHS:
            def __init__(self, v):
                self._v = v

            def evaluate(self, time, parameters, context):
                return RHSResult(velocity=self._v, diagnostics={})

        with pytest.raises(exc_type):
            integrators.Heun(dt=0.1).attempt(_BadVelRHS(bad_vel), 0.0, theta2, 0.1, {})

    # Part 6: Minimal registered-buffer frozen-stage oracle, exception restoration,
    # stateful forward buffer-mutation rejection, and O(1) bind_count across CG iterations.
    class _BufferMetricModel(nn.Module):
        c: torch.Tensor

        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
            self.register_buffer("c", torch.tensor(1.0, dtype=torch.float64))
            self.fail_on_call = False

        def forward(self, x):
            if self.fail_on_call:
                raise RuntimeError("injected derivative failure")
            spins = 1.0 - 2.0 * x[:, 0].to(torch.float64)
            return self.theta[0] * self.c * spins

    H_1spin = _build_single_spin_op(1.0, 0.0, 0.0)
    m_bo = _BufferMetricModel()
    fs_bo = FullSumState(H_1spin.space, m_bo)
    ev_bo = fs_bo.rayleigh_data(H_1spin)
    t_bo = FullSumTangentMap(fs_bo, ev_bo)
    # At theta=0, c=1: G0 = 1.0
    np.testing.assert_allclose(
        t_bo.metric_matvec(torch.tensor([1.0], dtype=torch.float64)).item(), 1.0, atol=1e-13
    )
    # Mutate live theta AND registered buffer c
    with torch.no_grad():
        m_bo.theta.fill_(2.0)
        m_bo.c.fill_(5.0)
    # Frozen metric_matvec(1) must STILL be 1.0, and live theta=2, c=5 restored afterward
    g_frozen = t_bo.metric_matvec(torch.tensor([1.0], dtype=torch.float64))
    np.testing.assert_allclose(g_frozen.item(), 1.0, atol=1e-13)
    assert t_bo._frozen_state.bind_count == 1
    np.testing.assert_allclose(m_bo.theta.item(), 2.0, atol=1e-15)
    np.testing.assert_allclose(m_bo.c.item(), 5.0, atol=1e-15)

    # Inject exception inside derivative evaluation -> live theta=2, c=5 MUST still be restored
    m_bo.fail_on_call = True
    with pytest.raises(RuntimeError, match="injected derivative failure"):
        t_bo.metric_matvec(torch.tensor([1.0], dtype=torch.float64))
    m_bo.fail_on_call = False
    np.testing.assert_allclose(m_bo.theta.item(), 2.0, atol=1e-15)
    np.testing.assert_allclose(m_bo.c.item(), 5.0, atol=1e-15)

    # Stateful model mutating a registered buffer in forward -> rejected with TDVPContractError & restored
    class _StatefulBufferModel(nn.Module):
        counter: torch.Tensor

        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor([0.2], dtype=torch.float64))
            self.register_buffer("counter", torch.tensor(1.0, dtype=torch.float64))

        def forward(self, x):
            with torch.no_grad():
                self.counter.add_(1.0)
            spins = 1.0 - 2.0 * x[:, 0].to(torch.float64)
            return self.theta[0] * self.counter * spins

    m_sf = _StatefulBufferModel()
    fs_sf = FullSumState(H_1spin.space, m_sf)
    ev_sf = fs_sf.rayleigh_data(H_1spin)
    t_sf = FullSumTangentMap(fs_sf, ev_sf)
    cnt_before = m_sf.counter.item()
    with pytest.raises(TDVPContractError, match="mutated"):
        t_sf.adjoint(torch.ones(2, dtype=torch.complex128))
    np.testing.assert_allclose(m_sf.counter.item(), cnt_before, atol=1e-15)

    # O(1) bind_count per solve independent of CG iteration count on FullSum MatrixFree
    H4_cg = _build_ising(4, [(0, 1), (1, 2), (2, 3), (3, 0)], j_zz=-1.0, h_x=-0.7, h_z=0.1)
    m_cg = HolomorphicComplexRBM(4, 3, seed=417)
    fs_cg = FullSumState(H4_cg.space, m_cg)
    ev_cg = fs_cg.rayleigh_data(H4_cg)
    t_cg = FullSumTangentMap(fs_cg, ev_cg)
    u_cg = -1j * (ev_cg.applied - ev_cg.energy * ev_cg.state)
    from nqs_torch.dynamics._protocols import TangentProblem

    prob_cg = TangentProblem(
        tangent=t_cg,
        target=u_cg,
        propagation="real",
        energy=ev_cg.energy,
        variance=ev_cg.variance,
        metadata={"backend": "full_sum"},
    )
    with torch.no_grad():
        for p in m_cg.parameters():
            p.add_(0.25)
    sol_loose, _ = solvers.MatrixFree(diag_shift=1e-5, tolerance=1e-1, max_steps=200).solve(prob_cg)
    binds_after_loose = t_cg._frozen_state.bind_count
    sol_tight, _ = solvers.MatrixFree(diag_shift=1e-5, tolerance=1e-11, max_steps=200).solve(
        prob_cg
    )
    binds_after_tight = t_cg._frozen_state.bind_count
    assert sol_tight.iterations > sol_loose.iterations
    assert binds_after_loose == 1 and binds_after_tight == 2

    # P1-B: Budgeted raw G0 retention after release_caches(), CSR LRU cache across observe,
    # and FullSumState.sample() mutability isolation from cached basis configurations.
    t_g0 = FullSumTangentMap(fs_cg, ev_cg, retain_raw_metric=True)
    G_raw = t_g0.dense_metric()
    assert t_g0._jacobian_cache is not None and t_g0._design_cache is not None
    t_g0.release_caches()
    assert t_g0._jacobian_cache is None and t_g0._design_cache is None
    assert t_g0._retained_raw_metric is not None
    v_probe = torch.linspace(-0.3, 0.7, t_g0.n_parameters, dtype=torch.float64)
    torch.testing.assert_close(t_g0.metric_matvec(v_probe), G_raw @ v_probe, atol=1e-13, rtol=1e-13)
    # Tight budget drops retained G0 cleanly and falls back to frozen matvec
    fs_cg_small = FullSumState(H4_cg.space, m_cg)
    fs_cg_small.memory_budget_bytes = 8
    t_g0_tight = FullSumTangentMap(fs_cg_small, ev_cg, retain_raw_metric=True)
    t_g0_tight._metric_cache = G_raw
    t_g0_tight.release_caches()
    assert t_g0_tight._retained_raw_metric is None

    # FullSumState.sample() returns mutable clone without corrupting internal basis cache
    s_pub = fs_cg.sample()
    orig_cfg = s_pub.configurations.clone()
    s_pub.configurations.zero_()
    torch.testing.assert_close(fs_cg._configurations(orig_cfg.device), orig_cfg, atol=0, rtol=0)

    # FullSumState CSR LRU cache preserves Hamiltonian CSR across observable evaluations
    H4_obs = _build_ising(4, [(0, 1), (1, 2), (2, 3), (3, 0)], j_zz=0.0, h_x=1.0, h_z=0.0)
    csr_h0, _ = fs_cg._matrix(H4_cg, orig_cfg.device)
    _ = fs_cg.expect(H4_obs)
    csr_h1, _ = fs_cg._matrix(H4_cg, orig_cfg.device)
    assert csr_h0 is csr_h1

    # P2-B: Deterministic FullSum FSAL (RK23: 4->3, RK45: 7->6) + strict invalidation
    with pytest.raises(ValueError, match="FSAL"):
        integrators.ExplicitRK(tableau=integrators.RK4_TABLEAU, dt=1e-2, fsal=True)

    for integ_name, mk_integ, steady_stages in (
        (
            "rk23_qgt",
            lambda fsal: integrators.RK23(
                dt=0.01, adaptive=True, atol=1e-4, rtol=0.0, norm="qgt", fsal=fsal
            ),
            3,
        ),
        (
            "rk45_qgt",
            lambda fsal: integrators.RK45(
                dt=0.01, adaptive=True, atol=1e-5, rtol=0.0, norm="qgt", fsal=fsal
            ),
            6,
        ),
    ):
        m_f = HolomorphicComplexRBM(4, 3, seed=511)
        m_nf = deepcopy(m_f)
        d_f = TDVP(
            state=FullSumState(H4_cg.space, m_f),
            operator=H4_cg,
            solver=solvers.Dense(diag_shift=1e-4),
            integrator=mk_integ(True),
        )
        d_nf = TDVP(
            state=FullSumState(H4_cg.space, m_nf),
            operator=H4_cg,
            solver=solvers.Dense(diag_shift=1e-4),
            integrator=mk_integ(False),
        )
        d_f.run(t_end=0.08)
        d_nf.run(t_end=0.08)
        torch.testing.assert_close(
            d_f.layout.flatten(), d_nf.layout.flatten(), atol=1e-13, rtol=1e-12
        )
        assert d_f.step_index == d_nf.step_index >= 2
        if d_f.total_rejected_steps == 0:
            assert d_f.total_rhs_evals == 1 + steady_stages * d_f.step_index
        assert d_f.total_rhs_evals < d_nf.total_rhs_evals
        assert d_f.integrator.manifest()["fsal"] is True
        assert d_nf.integrator.manifest()["fsal"] is False

    # External parameter mutation & quench discontinuity invalidate FSAL cache cleanly
    m_mut_f = HolomorphicComplexRBM(4, 3, seed=519)
    m_mut_nf = deepcopy(m_mut_f)
    H4_q2 = _build_ising(4, [(0, 1), (1, 2), (2, 3), (3, 0)], j_zz=-1.0, h_x=-1.4, h_z=0.1)
    q_sched = operators.PiecewiseOperator(
        [
            operators.QuenchSegment(0.0, 0.02, H4_cg),
            operators.QuenchSegment(0.02, 0.06, H4_q2),
        ]
    )
    dq_f = TDVP(
        state=FullSumState(H4_cg.space, m_mut_f),
        operator=q_sched,
        solver=solvers.Dense(diag_shift=1e-4),
        integrator=integrators.RK23(dt=0.01, adaptive=True, atol=1e-4, norm="qgt", fsal=True),
    )
    dq_nf = TDVP(
        state=FullSumState(H4_cg.space, m_mut_nf),
        operator=q_sched,
        solver=solvers.Dense(diag_shift=1e-4),
        integrator=integrators.RK23(dt=0.01, adaptive=True, atol=1e-4, norm="qgt", fsal=False),
    )
    dq_f.step(dt=0.01)
    dq_nf.step(dt=0.01)
    assert dq_f._fsal_cache is not None
    # Mutate parameter externally -> FSAL must invalidate and match non-FSAL exactly
    with torch.no_grad():
        for p in m_mut_f.parameters():
            p.add_(0.05)
        for p in m_mut_nf.parameters():
            p.add_(0.05)
    dq_f.run(t_end=0.06)
    dq_nf.run(t_end=0.06)
    torch.testing.assert_close(
        dq_f.layout.flatten(), dq_nf.layout.flatten(), atol=1e-13, rtol=1e-12
    )


def test_u9_manual_hamiltonians_initial_states_and_manifests():
    # 1) B-NK (NetKet): +sum ZZ - h sum X, 1D PBC
    H_nk = _build_ising(4, [(0, 1), (1, 2), (2, 3), (3, 0)], j_zz=+1.0, h_x=-0.5)
    M_nk = _kronecker_matrix(
        4,
        [(+1.0, {i: "Z", (i + 1) % 4: "Z"}) for i in range(4)]
        + [(-0.5, {i: "X"}) for i in range(4)],
    )
    np.testing.assert_allclose(H_nk.to_scipy_csr().toarray(), M_nk, atol=1e-13)

    # 2) B-QTX (Quantax): -sum ZZ - 6 sum X, 2D PBC (2x3 test grid, unique undirected edges)
    nx, ny = 2, 3
    qtx_edges = []
    for x in range(nx):
        for y in range(ny):
            i = ny * x + y
            j_x = ny * ((x + 1) % nx) + y
            j_y = ny * x + ((y + 1) % ny)
            for e in ((min(i, j_x), max(i, j_x)), (min(i, j_y), max(i, j_y))):
                if e not in qtx_edges:
                    qtx_edges.append(e)
    H_qtx = _build_ising(nx * ny, qtx_edges, j_zz=-1.0, h_x=-6.0)
    M_qtx = _kronecker_matrix(
        nx * ny,
        [(-1.0, {i: "Z", j: "Z"}) for i, j in qtx_edges]
        + [(-6.0, {i: "X"}) for i in range(nx * ny)],
    )
    np.testing.assert_allclose(H_qtx.to_scipy_csr().toarray(), M_qtx, atol=1e-13)

    # 3) B-JVMC (jVMC 2.0): -sum ZZ - 0.7 sum X + 0.1 sum Z, 1D PBC
    H_jvmc = _build_ising(4, [(0, 1), (1, 2), (2, 3), (3, 0)], j_zz=-1.0, h_x=-0.7, h_z=+0.1)
    M_jvmc = _kronecker_matrix(
        4,
        [(-1.0, {i: "Z", (i + 1) % 4: "Z"}) for i in range(4)]
        + [(-0.7, {i: "X"}) for i in range(4)]
        + [(+0.1, {i: "Z"}) for i in range(4)],
    )
    np.testing.assert_allclose(H_jvmc.to_scipy_csr().toarray(), M_jvmc, atol=1e-13)

    # 4) B-LAQX (Hofstadter OBC): independent Jordan-Wigner / occupation-basis Fock oracle
    # 3x2 OBC (6 sites), 2 polarized fermions, site = 2*x + y, Peierls phase exp(2 pi i alpha x) on y-hops
    hx, hy, nf, alpha, V, hv = 3, 2, 2, 0.25, 2.0, -4.0
    H_hof = _build_hofstadter_obc(hx, hy, nf, t=1.0, alpha=alpha, V=V, hv=hv)
    basis = H_hof.index.unrank(torch.arange(H_hof.index.dimension)).numpy()
    idx_map = {tuple(row): k for k, row in enumerate(basis)}
    D = len(basis)
    M_hof = np.zeros((D, D), dtype=np.complex128)
    for col, ket in enumerate(basis):
        # Diagonal: V sum n_i n_j + hv * n_0
        diag = hv * ket[0]
        for x in range(hx):
            for y in range(hy):
                i = hy * x + y
                if x + 1 < hx:
                    j = hy * (x + 1) + y
                    diag += V * ket[i] * ket[j]
                if y + 1 < hy:
                    j = hy * x + (y + 1)
                    diag += V * ket[i] * ket[j]
        M_hof[col, col] += diag
        # Off-diagonal hopping: coeff * c^dag_p c_q |ket> with JW sign (-1)^(occ between p and q)
        hops = []
        for x in range(hx):
            for y in range(hy):
                i = hy * x + y
                if x + 1 < hx:
                    j = hy * (x + 1) + y
                    hops.append((j, i, -1.0))
                    hops.append((i, j, -1.0))
                if y + 1 < hy:
                    j = hy * x + (y + 1)
                    ph = np.exp(2j * np.pi * alpha * x)
                    hops.append((j, i, -ph))
                    hops.append((i, j, -np.conj(ph)))
        for p, q, coeff in hops:
            if ket[q] == 1 and ket[p] == 0:
                lo_s, hi_s = min(p, q), max(p, q)
                sign = -1.0 if (ket[lo_s + 1 : hi_s].sum() % 2) else 1.0
                bra = ket.copy()
                bra[q] = 0
                bra[p] = 1
                row = idx_map[tuple(bra)]
                M_hof[row, col] += coeff * sign
    np.testing.assert_allclose(H_hof.to_scipy_csr().toarray(), M_hof, atol=1e-13)
    # Check Hermiticity
    np.testing.assert_allclose(M_hof, M_hof.conj().T, atol=1e-13)

    # 5) Verify TDVP.manifest() completeness
    rbm = HolomorphicComplexRBM(4, 2, seed=901)
    drv = TDVP(
        state=FullSumState(H_nk.space, rbm),
        operator=H_nk,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.RK45(dt=1e-2, atol=1e-6),
    )
    mf = drv.manifest()
    for required_key in (
        "driver",
        "backend",
        "propagation",
        "principle",
        "time",
        "dt",
        "integrator",
        "operator",
        "solver",
        "active_layout",
        "world_size",
        "device",
    ):
        assert required_key in mf

    # 6) Non-integer t_end / dt endpoint alignment and distinct endpoint vs stage-average times
    drv_nonint = TDVP(
        state=FullSumState(H_nk.space, HolomorphicComplexRBM(4, 1, seed=902)),
        operator=H_nk,
        propagation="real",
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.RK4(dt=0.002),
        stage_observables={"E": H_nk},
    )
    hist_nonint = drv_nonint.run(t_end=0.005, times=[0.005], observe={"E": H_nk})
    assert len(hist_nonint) == 3
    np.testing.assert_allclose([r.dt for r in hist_nonint], [0.002, 0.002, 0.001], atol=1e-14)
    np.testing.assert_allclose(drv_nonint.time, 0.005, atol=1e-14)
    assert (
        hist_nonint[-1].observables is not None
        and hist_nonint[-1].stage_average_observables is not None
    )

    # The manifest must describe the accepted endpoint, including the shortened last step.
    endpoint = drv_nonint.manifest()
    assert endpoint["backend"] == "full_sum" and endpoint["propagation"] == "real"
    assert endpoint["step_index"] == len(hist_nonint)
    assert endpoint["time"] == pytest.approx(hist_nonint[-1].time, abs=1e-14)


def test_time_dependent_operator_distinguishes_reused_addresses(monkeypatch):
    from weakref import ref

    # Emulate immediate allocator reuse without depending on the interpreter's free lists.
    monkeypatch.setattr(operators, "id", lambda op: 5, raising=False)
    schedule = operators.TimeDependentOperator(lambda t: _build_single_spin_op(1.0, 0, t))
    previous = ref(schedule.operator_at(0))
    assert previous() is None
    schedule.operator_at(1)

    fixed = object()  # Non-weak-referenceable operators still need mutation checks.
    constant = operators.TimeDependentOperator(lambda t: fixed)
    assert constant.operator_at(0) is fixed
    with pytest.raises(ValueError, match="revision"):
        constant.operator_at(1)
    constant.reset_tracking()
    assert constant.operator_at(1) is fixed


def test_fsal_uses_endpoint_revision_from_schedule():
    h = _build_single_spin_op(1, 0, 0.1)
    state = FullSumState(h.space, LogStateVector(h.space, torch.tensor([0.6, 0.8])))
    calls = []
    epoch = 0

    def at(t):
        calls.append(t)
        return h

    schedule = operators.TimeDependentOperator(at, revision_fn=lambda op: (epoch, calls[-1]))
    driver = TDVP(
        state=state,
        operator=[operators.QuenchSegment(0.0, 0.1, schedule)],
        integrator=integrators.RK23(dt=0.01, adaptive=False),
        solver=solvers.Spectral(hard_cutoff=1e-12),
    )
    assert driver.step().rhs_evals == 4
    assert len(calls) == 4
    assert driver.step().rhs_evals == 3
    epoch += 1
    assert driver.step().rhs_evals == 4


@pytest.mark.distributed
def test_fsal_recomputes_collectively_after_one_rank_drops_cache(distributed_device):
    parallel = SampleParallel(torch.distributed.group.WORLD)
    h = _build_ising(2, [(0, 1)], j_zz=-0.75, h_x=0.4)
    model = LogStateVector(h.space, torch.arange(1, 5, device=distributed_device))
    driver = TDVP(
        state=FullSumState(h.space, model, parallel=parallel),
        operator=h,
        integrator=integrators.RK23(dt=0.01, adaptive=False),
        solver=solvers.Spectral(hard_cutoff=1e-12),
    )
    assert driver.step().rhs_evals == 4
    if not parallel.rank:
        driver._invalidate_runtime_caches()
    assert driver.step().rhs_evals == 4
    assert driver.step().rhs_evals == 3
