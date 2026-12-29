"""TDVP tangents and solvers on exact complex wavefunctions with nodes."""

import numpy as np
import pytest
import torch
from scipy.linalg import expm
from torch import nn

from nqs_torch import Q
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import TDVPContractError, integrators, solvers
from nqs_torch.dynamics._tangent import (
    FullSumTangentMap,
    MCTangentMap,
    compute_mc_raw_variance,
    projection_residual,
)
from nqs_torch.dynamics.integrators import phase_aligned_ray_distance
from nqs_torch.gradient import energy_gradient, weighted_vjp
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Space
from nqs_torch.models import NNBF
from nqs_torch.optimizer import QGT, MatrixFreeSR
from nqs_torch.optimizer import MinSR as BaseMinSR
from nqs_torch.sampler import ExactSampler, SampleBatch
from nqs_torch.vqs import FullSumState, MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate
from tests._fixtures.tdvp import (
    HolomorphicComplexRBM,
    LogStateVector,
    _build_hofstadter_obc,
    _build_ising,
    _build_single_spin_op,
    _kronecker_matrix,
)


def test_u1_weighted_target_and_solvers():
    torch.manual_seed(101)
    rng = np.random.default_rng(101)
    vacuum, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    space = Space([(vacuum, occupied)] * 4, sector={0: 2})
    x = space.index.unrank(torch.arange(6))
    model = NNBF(space, hidden_sizes=(2,), n_determinants=2, complex_phase=True)

    # Non-uniform normalized global weights and complex local energies
    w_np = rng.uniform(0.2, 1.5, size=6)
    w_np /= w_np.sum()
    e_np = rng.normal(size=6) + 1j * rng.normal(size=6)
    mean_np = np.sum(w_np * e_np)
    de_np = e_np - mean_np

    derivs = LogDerivatives(model, x, chunk_size=3)
    O_t = derivs.jacobian()
    O_np = O_t.numpy()
    D_np = O_np - (w_np @ O_np)[None, :]
    S_np = (D_np.conj().T * w_np) @ D_np
    G_np = S_np.real
    F_np = (D_np.conj().T * w_np) @ de_np

    w_t = torch.from_numpy(w_np)
    e_t = torch.from_numpy(e_np)
    de_t = torch.from_numpy(de_np)
    qgt = QGT(O_t, w_t)

    # Check exact sign/conjugation/factor-2 contracts for VMC, real TDVP, imag TDVP
    np.testing.assert_allclose(qgt.dense().numpy(), G_np, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(qgt.force(de_t).numpy(), 2.0 * F_np.real, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(qgt.rhs(-1j * de_t).numpy(), F_np.imag, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(qgt.rhs(-de_t).numpy(), -F_np.real, atol=1e-12, rtol=1e-10)

    # Check weighted_vjp (no factor 2) vs energy_gradient (factor 2)
    g_real = flatten(weighted_vjp(model, x, w_t, -1j * de_t, chunk_size=3))
    g_imag = flatten(weighted_vjp(model, x, w_t, -de_t, chunk_size=3))
    g_vmc = flatten(energy_gradient(model, x, w_t, de_t, chunk_size=3))
    np.testing.assert_allclose(g_real.numpy(), F_np.imag, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(g_imag.numpy(), -F_np.real, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(g_vmc.numpy(), 2.0 * F_np.real, atol=1e-12, rtol=1e-10)

    # Scalar ridge: Dense, Spectral, MinSR (factored NNBF & dense), MatrixFree all match NumPy
    lam = 0.07
    v_ref_real = np.linalg.solve(G_np + lam * np.eye(G_np.shape[0]), F_np.imag)
    v_ref_imag = np.linalg.solve(G_np + lam * np.eye(G_np.shape[0]), -F_np.real)
    v_ref_vmc = np.linalg.solve(G_np + lam * np.eye(G_np.shape[0]), 2.0 * F_np.real)

    est = MonteCarloEstimate(SampleBatch(x), e_t, w_t, torch.tensor(mean_np))
    # Legacy VMC MinSR.solve preserves factor of 2
    vmc_minsr = BaseMinSR(diag_shift=lam).solve(qgt, de_t)
    np.testing.assert_allclose(vmc_minsr.direction.numpy(), v_ref_vmc, atol=1e-10, rtol=1e-9)

    # TDVP real and imag across factored MinSR, dense QGT, Spectral, MatrixFree
    for prop, target, v_ref in (("real", -1j * de_t, v_ref_real), ("imag", -de_t, v_ref_imag)):
        # Factored NNBF MinSR target solve
        res_factored, rhs_f = BaseMinSR(diag_shift=lam).direction_target(
            model, est, target, chunk_size=3, parallel=SampleParallel()
        )
        np.testing.assert_allclose(res_factored.direction.numpy(), v_ref, atol=1e-10, rtol=1e-9)
        np.testing.assert_allclose(
            rhs_f.numpy(), F_np.imag if prop == "real" else -F_np.real, atol=1e-12, rtol=1e-10
        )
        # Dense QGT MinSR target solve
        res_dual = BaseMinSR(diag_shift=lam).solve_target(qgt, target)
        np.testing.assert_allclose(res_dual.direction.numpy(), v_ref, atol=1e-10, rtol=1e-9)
        # MatrixFree target solve
        res_mf, _ = MatrixFreeSR(diag_shift=lam, tolerance=1e-10, max_steps=200).direction_target(
            model, est, target, chunk_size=3, parallel=SampleParallel()
        )
        np.testing.assert_allclose(res_mf.direction.numpy(), v_ref, atol=1e-8, rtol=1e-7)

    # General positive diagonal R = lam * I + rho * diag(G) + r_extra:
    # verify Dense, MatrixFree, AND whitened Woodbury dual MinSR all agree with NumPy
    rho = 0.25
    r_extra = rng.uniform(0.01, 0.2, size=G_np.shape[0])
    R_diag = lam + rho * np.diag(G_np) + r_extra
    v_ref_diag = np.linalg.solve(G_np + np.diag(R_diag), F_np.imag)
    r_extra_t = torch.from_numpy(r_extra)

    res_qgt_diag = qgt.solve_rhs(
        qgt.rhs(-1j * de_t), diag_shift=lam, diag_scale=rho, diag_regularization=r_extra_t
    )
    res_dual_diag = BaseMinSR(diag_shift=lam).solve_target(
        qgt, -1j * de_t, diag_scale=rho, diag_regularization=r_extra_t
    )
    res_mf_diag, _ = MatrixFreeSR(diag_shift=0.0, tolerance=1e-10, max_steps=200).direction_target(
        model,
        est,
        -1j * de_t,
        diag_regularization=torch.from_numpy(R_diag),
        chunk_size=3,
        parallel=SampleParallel(),
    )
    np.testing.assert_allclose(res_qgt_diag.direction.numpy(), v_ref_diag, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(res_dual_diag.direction.numpy(), v_ref_diag, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(res_mf_diag.direction.numpy(), v_ref_diag, atol=1e-8, rtol=1e-7)

    # Singular metric rejected by SPD solvers (Cholesky / MinSR / MatrixFree)
    with pytest.raises(TDVPContractError):
        solvers.Dense(diag_shift=0.0)
    with pytest.raises(TDVPContractError):
        solvers.MinSR(diag_shift=0.0)
    with pytest.raises(TDVPContractError):
        solvers.MatrixFree(diag_shift=0.0)

    # Unified Euclidean TangentMap adjoint identity <v, adjoint(r)>_R == Re<jvp(v), r>_C
    # including non-uniform weights, ZERO weights, and counts (no division by sqrt(w))
    w_zero = torch.tensor([0.0, 0.25, 0.0, 0.35, 0.40, 0.0], dtype=torch.float64)
    est_zero = MonteCarloEstimate(SampleBatch(x, weights=w_zero), e_t, w_zero, (w_zero * e_t).sum())
    mc_state_u1 = MCState(model, ExactSampler(space), n_samples=6, seed=1)
    t_mc_zero = MCTangentMap(mc_state_u1, est_zero, est_zero, chunk_size=3)
    v_rand = torch.from_numpy(rng.normal(size=t_mc_zero.n_parameters))
    r_rand = torch.from_numpy(rng.normal(size=len(x)) + 1j * rng.normal(size=len(x)))
    lhs_mc = float(v_rand.dot(t_mc_zero.adjoint(r_rand)).item())
    rhs_mc = float(torch.vdot(t_mc_zero.jvp(v_rand), r_rand).real.item())
    np.testing.assert_allclose(lhs_mc, rhs_mc, atol=1e-12, rtol=1e-11)
    # metric_matvec matches adjoint(jvp(v)) and exact NumPy G v even with zero weights
    G_zero_np = ((O_np - (w_zero.numpy() @ O_np)[None, :]).conj().T * w_zero.numpy()) @ (
        O_np - (w_zero.numpy() @ O_np)[None, :]
    )
    np.testing.assert_allclose(
        t_mc_zero.metric_matvec(v_rand).numpy(), np.real(G_zero_np) @ v_rand.numpy(), atol=1e-12
    )
    # Euclidean target solve through factored MinSR, dense QGT, MatrixFree, and direct SVD on zero-weight batch
    target_euc_zero = w_zero.sqrt() * (-1j * est_zero.centered_values)
    from nqs_torch.dynamics._protocols import TangentProblem

    prob_zero = TangentProblem(
        tangent=t_mc_zero,
        target=target_euc_zero,
        propagation="real",
        energy=est_zero.mean,
        variance=compute_mc_raw_variance(est_zero, SampleParallel()),
        metadata={"backend": "mc"},
    )
    v_zero_ref = np.linalg.solve(
        np.real(G_zero_np) + lam * np.eye(G_zero_np.shape[0]),
        np.imag(
            (O_np - (w_zero.numpy() @ O_np)[None, :]).conj().T
            * w_zero.numpy()
            @ est_zero.centered_values.numpy()
        ),
    )
    for slv in (
        solvers.Dense(diag_shift=lam),
        solvers.Spectral(diag_shift=lam, hard_cutoff=1e-14),
        solvers.SVD(diag_shift=lam, hard_cutoff=1e-14),
        solvers.MinSR(diag_shift=lam),
        solvers.MatrixFree(diag_shift=lam, tolerance=1e-10),
    ):
        sol_z, _ = slv.solve(prob_zero)
        np.testing.assert_allclose(sol_z.direction.numpy(), v_zero_ref, atol=1e-8, rtol=1e-7)

    # Direct tangent SVD preserves accuracy on ill-conditioned FullSum problem at lambda=0
    # and enforces memory budget; FullSum MinSR enforces sharded/CG/budget options before Jacobian.
    H_small = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    m_small = HolomorphicComplexRBM(2, 2, seed=105)
    fs_small = FullSumState(H_small.space, m_small)
    ev_small = fs_small.rayleigh_data(H_small)
    t_fs_small = FullSumTangentMap(fs_small, ev_small)
    u_small = -1j * (ev_small.applied - ev_small.energy * ev_small.state)
    prob_fs = TangentProblem(
        tangent=t_fs_small,
        target=u_small,
        propagation="real",
        energy=ev_small.energy,
        variance=ev_small.variance,
        metadata={"backend": "full_sum"},
    )
    # FullSum adjoint identity
    v_fs = torch.from_numpy(rng.normal(size=t_fs_small.n_parameters))
    r_fs = torch.from_numpy(
        rng.normal(size=len(ev_small.state)) + 1j * rng.normal(size=len(ev_small.state))
    )
    np.testing.assert_allclose(
        v_fs.dot(t_fs_small.adjoint(r_fs)).item(),
        torch.vdot(t_fs_small.jvp(v_fs), r_fs).real.item(),
        atol=1e-12,
    )
    sol_svd, _ = solvers.SVD(hard_cutoff=1e-12).solve(prob_fs)
    X_fs_np = t_fs_small.design().numpy()
    q_fs_np = t_fs_small.realify(u_small).numpy()
    v_lstsq, _, _, _ = np.linalg.lstsq(X_fs_np, q_fs_np, rcond=1e-12)
    np.testing.assert_allclose(sol_svd.direction.numpy(), v_lstsq, atol=1e-11, rtol=1e-10)
    with pytest.raises(MemoryError, match="SVD"):
        solvers.SVD(memory_budget_bytes=64).solve(prob_fs)
    # FullSum MinSR: sharded on 1 rank rejected before Jacobian; CG solver genuinely runs; budget enforced
    with pytest.raises(ValueError, match="two ranks"):
        solvers.MinSR(diag_shift=1e-2, gram_storage="sharded", solver="cg").solve(prob_fs)
    with pytest.raises(MemoryError, match="FullSum MinSR"):
        solvers.MinSR(diag_shift=1e-2, memory_budget_bytes=64).solve(prob_fs)
    sol_fs_cg, _ = solvers.MinSR(diag_shift=1e-2, solver="cg", tolerance=1e-11).solve(prob_fs)
    sol_fs_dense, _ = solvers.Dense(diag_shift=1e-2).solve(prob_fs)
    np.testing.assert_allclose(
        sol_fs_cg.direction.numpy(), sol_fs_dense.direction.numpy(), atol=1e-9
    )
    assert sol_fs_cg.dual_residual is not None and sol_fs_cg.dual_residual <= 1e-11

    # Delayed solve(problem) on frozen MC problem after mutating live parameters AND registered buffers:
    # both MinSR (dense & factored) and MatrixFree must match the original stage's NumPy oracle
    # and restore live state on exit with O(1) bind_count per solve!
    class _BufferedMCModel(nn.Module):
        scale: torch.Tensor

        def __init__(self, n_sites: int, seed: int = 119):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.w_re = nn.Parameter(0.2 * torch.randn(n_sites, generator=g, dtype=torch.float64))
            self.w_im = nn.Parameter(0.2 * torch.randn(n_sites, generator=g, dtype=torch.float64))
            self.register_buffer("scale", torch.tensor(1.25, dtype=torch.float64))

        def forward(self, x):
            s = (1.0 - 2.0 * x.to(torch.float64)) * self.scale
            return torch.complex(s @ self.w_re, s @ self.w_im)

    m_buf = _BufferedMCModel(4, seed=119)
    mc_buf = MCState(m_buf, ExactSampler(space), n_samples=6, seed=119)
    est_buf = MonteCarloEstimate(SampleBatch(x), e_t, w_t, torch.tensor(mean_np))
    O_buf0 = LogDerivatives(m_buf, x, chunk_size=3).jacobian().numpy()
    D_buf0 = O_buf0 - (w_np @ O_buf0)[None, :]
    G_buf0 = ((D_buf0.conj().T * w_np) @ D_buf0).real
    F_buf0 = (D_buf0.conj().T * w_np) @ de_np
    v_buf_oracle = np.linalg.solve(G_buf0 + lam * np.eye(G_buf0.shape[0]), F_buf0.imag)

    t_buf = MCTangentMap(mc_buf, est_buf, est_buf, chunk_size=3)
    prob_buf = TangentProblem(
        tangent=t_buf,
        target=w_t.sqrt() * (-1j * de_t),
        propagation="real",
        energy=est_buf.mean,
        variance=compute_mc_raw_variance(est_buf, SampleParallel()),
        metadata={"backend": "mc"},
    )
    # Mutate BOTH live parameters and live registered buffer AFTER constructing problem
    with torch.no_grad():
        m_buf.w_re.add_(3.5)
        m_buf.w_im.sub_(2.0)
        m_buf.scale.fill_(4.0)
        live_w_re = m_buf.w_re.detach().clone()
        live_w_im = m_buf.w_im.detach().clone()
        live_scale = m_buf.scale.detach().clone()

    for slv_delayed in (
        solvers.MinSR(diag_shift=lam),
        solvers.MatrixFree(diag_shift=lam, tolerance=1e-11, max_steps=200),
    ):
        binds_before = t_buf._frozen_state.bind_count
        sol_d, _ = slv_delayed.solve(prob_buf)
        assert t_buf._frozen_state.bind_count == binds_before + 1
        np.testing.assert_allclose(sol_d.direction.numpy(), v_buf_oracle, atol=1e-9, rtol=1e-8)
        assert torch.equal(m_buf.w_re, live_w_re)
        assert torch.equal(m_buf.w_im, live_w_im)
        assert torch.equal(m_buf.scale, live_scale)

    # Also test delayed factored-NNBF MinSR & MatrixFree after mutating live NNBF parameters
    nnbf_del = NNBF(space, hidden_sizes=(2,), n_determinants=2, complex_phase=True)
    mc_nnbf_del = MCState(nnbf_del, ExactSampler(space), n_samples=6, seed=120)
    est_nnbf_del = MonteCarloEstimate(SampleBatch(x), e_t, w_t, torch.tensor(mean_np))
    O_nd0 = LogDerivatives(nnbf_del, x, chunk_size=3).jacobian().numpy()
    D_nd0 = O_nd0 - (w_np @ O_nd0)[None, :]
    G_nd0 = ((D_nd0.conj().T * w_np) @ D_nd0).real
    F_nd0 = (D_nd0.conj().T * w_np) @ de_np
    v_nd_oracle = np.linalg.solve(G_nd0 + lam * np.eye(G_nd0.shape[0]), F_nd0.imag)
    t_nd = MCTangentMap(mc_nnbf_del, est_nnbf_del, est_nnbf_del, chunk_size=3)
    prob_nd = TangentProblem(
        tangent=t_nd,
        target=w_t.sqrt() * (-1j * de_t),
        propagation="real",
        energy=est_nnbf_del.mean,
        variance=compute_mc_raw_variance(est_nnbf_del, SampleParallel()),
        metadata={"backend": "mc"},
    )
    with torch.no_grad():
        for p in nnbf_del.parameters():
            p.add_(0.75)
        saved_nd = [p.detach().clone() for p in nnbf_del.parameters()]
    for slv_nd in (
        solvers.MinSR(diag_shift=lam),
        solvers.MatrixFree(diag_shift=lam, tolerance=1e-10, max_steps=200),
    ):
        b0 = t_nd._frozen_state.bind_count
        sol_nd, _ = slv_nd.solve(prob_nd)
        assert t_nd._frozen_state.bind_count == b0 + 1
        np.testing.assert_allclose(sol_nd.direction.numpy(), v_nd_oracle, atol=1e-8, rtol=1e-7)
        for p, s in zip(nnbf_del.parameters(), saved_nd, strict=True):
            assert torch.equal(p, s)

    # Direct SVD diagonal whitened oracle: X = diag(a_i), R = diag(r_i) > 0
    # sigma_i = |a_i| / sqrt(r_i), f_i = 1 / (1 + (eps_s * sigma_max / sigma_i)^6),
    # v_i = f_i * a_i * q_i / (a_i^2 + r_i).
    a_diag = np.array([2.0, 0.5, 0.04, 1e-4], dtype=np.float64)
    r_diag = np.array([0.25, 1.0, 0.16, 0.04], dtype=np.float64)
    q_diag = np.array([1.3, -0.7, 0.9, 0.5], dtype=np.float64)
    eps_h, eps_s = 1e-2, 0.2
    sigma = np.abs(a_diag) / np.sqrt(r_diag)
    s_max = sigma.max()
    active_d = sigma > eps_h * s_max
    filt_d = np.where(active_d, 1.0 / (1.0 + (eps_s * s_max / np.maximum(sigma, 1e-300)) ** 6), 0.0)
    v_svd_oracle = filt_d * a_diag * q_diag / (a_diag**2 + r_diag)

    # Construct a tiny FullSumTangentMap whose cached realified design X is exactly [diag(a_i); 0]
    m_diag = LogStateVector(
        H_small.space, torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.complex128)
    )
    m_diag.phase.requires_grad_(False)  # 4 active parameters
    fs_diag = FullSumState(H_small.space, m_diag)
    ev_diag = fs_diag.rayleigh_data(H_small)
    t_diag = FullSumTangentMap(fs_diag, ev_diag)
    t_diag._design_cache = torch.cat(
        (torch.diag(torch.from_numpy(a_diag)), torch.zeros((4, 4), dtype=torch.float64)), dim=0
    )
    prob_diag = TangentProblem(
        tangent=t_diag,
        target=torch.from_numpy(q_diag).to(torch.complex128),
        propagation="real",
        energy=ev_diag.energy,
        variance=ev_diag.variance,
        metadata={"backend": "full_sum"},
    )
    sol_diag, rhs_diag = solvers.SVD(
        diag_shift=0.0,
        diag_regularization=torch.from_numpy(r_diag),
        hard_cutoff=eps_h,
        smooth_cutoff=eps_s,
    ).solve(prob_diag)
    np.testing.assert_allclose(sol_diag.direction.numpy(), v_svd_oracle, atol=1e-12, rtol=1e-10)
    assert sol_diag.effective_rank == int(active_d.sum())
    expected_cond = float(s_max / sigma[active_d].min())
    assert sol_diag.condition_number is not None
    np.testing.assert_allclose(sol_diag.condition_number, expected_cond, atol=1e-12, rtol=1e-10)
    # Filtering creates a genuine nonzero residual against original (G + R) v = rhs; must NOT be hidden!
    assert sol_diag.residual > 1e-3
    # Mixed zero and positive diagonal R MUST raise TDVPContractError
    with pytest.raises(TDVPContractError):
        solvers.SVD(
            diag_shift=0.0,
            diag_regularization=torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=torch.float64),
        ).solve(prob_diag)

    # P2-A: Explainable solver planner + chunked diagonal preconditioning + warm start
    rec_spec = solvers.recommend_solver(152, 64, needs_spectral_filter=True)
    assert rec_spec["solver"] == "Spectral"
    rec_svd = solvers.recommend_solver(152, 64, needs_direct_svd=True)
    assert rec_svd["solver"] == "SVD"
    rec_dense = solvers.recommend_solver(152, 64, positive_regularization=True)
    assert rec_dense["solver"] == "Dense"
    rec_minsr = solvers.recommend_solver(8192, 512, positive_regularization=True)
    assert rec_minsr["solver"] == "MinSR"
    rec_mf = solvers.recommend_solver(
        8192, 4096, positive_regularization=True, memory_budget_bytes=1 << 20
    )
    assert rec_mf["solver"] == "MatrixFree"

    # Streaming chunked diagonal matches exact diag(G) without materializing full design
    H_mf = _build_ising(4, [(0, 1), (1, 2), (2, 3), (3, 0)], j_zz=-1.0, h_x=-0.7, h_z=0.1)
    m_mf = HolomorphicComplexRBM(4, 4, seed=71)
    fs_mf = FullSumState(H_mf.space, m_mf, chunk_size=4)
    ev_mf = fs_mf.rayleigh_data(H_mf)
    t_mf = FullSumTangentMap(fs_mf, ev_mf)
    diag_stream = t_mf.diagonal_chunked(memory_budget_bytes=1 << 20)
    assert diag_stream is not None and t_mf._design_cache is None and t_mf._jacobian_cache is None
    torch.testing.assert_close(diag_stream, t_mf.diagonal(), atol=1e-13, rtol=1e-13)
    t_mf.release_caches()
    # Tight budget declines streaming diagonal gracefully
    assert t_mf.diagonal_chunked(memory_budget_bytes=16) is None

    # Preconditioned + warm-started MatrixFree matches Dense reference to tol and saves iterations
    u_mf = -1j * (ev_mf.applied - ev_mf.energy * ev_mf.state)
    from nqs_torch.dynamics._protocols import TangentProblem

    prob_mf = TangentProblem(
        tangent=t_mf,
        target=u_mf,
        propagation="real",
        energy=ev_mf.energy,
        variance=ev_mf.variance,
        metadata={"backend": "full_sum"},
    )
    sol_dense_ref, _ = solvers.Dense(diag_shift=1e-4).solve(prob_mf)
    t_mf.release_caches()
    sol_cg_plain, _ = solvers.MatrixFree(diag_shift=1e-4, tolerance=1e-10, max_steps=400).solve(
        prob_mf
    )
    sol_cg_prec, _ = solvers.MatrixFree(
        diag_shift=1e-4, tolerance=1e-10, max_steps=400, preconditioner="diagonal"
    ).solve(prob_mf)
    torch.testing.assert_close(sol_cg_prec.direction, sol_dense_ref.direction, atol=1e-8, rtol=1e-7)
    assert sol_cg_prec.residual <= 1e-10
    # On heterogeneous diagonal scaling, Jacobi preconditioning reduces CG iterations markedly
    scale_reg = torch.logspace(-4, 2, t_mf.n_parameters, dtype=torch.float64)
    sol_het_plain, _ = solvers.MatrixFree(
        diag_shift=0.0, diag_regularization=scale_reg, tolerance=1e-10, max_steps=400
    ).solve(prob_mf)
    sol_het_prec, _ = solvers.MatrixFree(
        diag_shift=0.0,
        diag_regularization=scale_reg,
        tolerance=1e-10,
        max_steps=400,
        preconditioner="diagonal",
    ).solve(prob_mf)
    torch.testing.assert_close(
        sol_het_prec.direction, sol_het_plain.direction, atol=1e-8, rtol=1e-7
    )
    assert sol_het_prec.iterations < sol_het_plain.iterations
    # Near-exact warm start converges in fewer iterations; bad warm start safely resets to x=0
    prob_warm = TangentProblem(
        tangent=t_mf,
        target=u_mf,
        propagation="real",
        energy=ev_mf.energy,
        variance=ev_mf.variance,
        metadata={
            "backend": "full_sum",
            "warm_start_velocity": sol_dense_ref.direction * (1.0 + 1e-5),
        },
    )
    sol_warm, _ = solvers.MatrixFree(
        diag_shift=1e-4, tolerance=1e-12, max_steps=400, warm_start=True
    ).solve(prob_warm)
    assert sol_warm.residual <= 1e-12
    dv_warm = sol_warm.direction - sol_dense_ref.direction
    assert float(dv_warm.dot(t_mf.metric_matvec(dv_warm)).clamp_min(0.0).sqrt().item()) < 1e-10
    torch.testing.assert_close(sol_warm.direction, sol_dense_ref.direction, atol=1e-8, rtol=1e-7)
    assert sol_warm.iterations < sol_cg_plain.iterations
    prob_bad_warm = TangentProblem(
        tangent=t_mf,
        target=u_mf,
        propagation="real",
        energy=ev_mf.energy,
        variance=ev_mf.variance,
        metadata={
            "backend": "full_sum",
            "warm_start_velocity": 1e6 * torch.ones_like(sol_dense_ref.direction),
        },
    )
    sol_bad, _ = solvers.MatrixFree(
        diag_shift=1e-4, tolerance=1e-10, max_steps=400, preconditioner="diagonal", warm_start=True
    ).solve(prob_bad_warm)
    torch.testing.assert_close(sol_bad.direction, sol_dense_ref.direction, atol=1e-8, rtol=1e-7)
    assert sol_bad.residual <= 1e-10


def test_u2_amplitude_node_and_nonkahler_counterexample(monkeypatch):
    # Part 1: Moving-node oracle psi = (1, x + i y), H = sigma_x at x = y = 0 -> (xdot, ydot) = (0, -1)
    H_x = _build_single_spin_op(1.0, 0.0, 0.0)

    class MovingNodeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.xy = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            s = x[:, 0]
            one = torch.ones_like(s, dtype=torch.complex128)
            z = torch.complex(self.xy[0], self.xy[1]).expand_as(one)
            psi = torch.where(s == 0, one, z)
            scale = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
            return psi * (-scale).exp()

        def forward(self, x):
            # Intentionally return undefined phase (nan imag) at the node to test node-safe path
            amp = self.amplitude(x, log_scale=0.0)
            log_abs = amp.abs().log()
            phase = torch.where(
                amp.abs() == 0,
                torch.full_like(log_abs, float("nan")),
                amp.angle(),
            )
            return torch.complex(log_abs, phase)

    node_model = MovingNodeModel()
    state = FullSumState(H_x.space, node_model)
    tdvp = TDVP(
        state=state,
        operator=H_x,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.Euler(dt=1e-4),
    )
    rhs_res = tdvp.rhs.evaluate(
        0.0, tdvp.layout.flatten(), {"layout": tdvp.layout, "segment_index": 0}
    )
    np.testing.assert_allclose(rhs_res.velocity.numpy(), np.array([0.0, -1.0]), atol=1e-12)
    assert rhs_res.diagnostics["has_node"] is True
    assert rhs_res.diagnostics["tangent_mode"] == "amplitude"
    assert rhs_res.diagnostics["projection_residual"] < 1e-12

    # Without model.amplitude, a node MUST raise ValueError (no clamp/mask/epsilon)
    class LogOnlyNodeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.zeros(1, dtype=torch.float64))

        def forward(self, x):
            return torch.where(
                x[:, 0] == 0,
                self.theta[0].expand(len(x)),
                torch.full((len(x),), -torch.inf, dtype=torch.float64),
            )

    with pytest.raises(ValueError, match="amplitude"):
        TDVP(
            state=FullSumState(H_x.space, LogOnlyNodeModel()),
            operator=H_x,
            solver=solvers.Spectral(),
            integrator=integrators.Euler(dt=1e-3),
        ).step()

    # Away from nodes, amplitude tangent and log tangent agree to machine precision
    with torch.no_grad():
        node_model.xy.copy_(torch.tensor([0.3, -0.4], dtype=torch.float64))
    ev = state.rayleigh_data(H_x)
    t_amp = FullSumTangentMap(state, ev, use_amplitude=True)
    t_log = FullSumTangentMap(state, ev, use_amplitude=False)
    np.testing.assert_allclose(
        t_amp.dense_metric().numpy(), t_log.dense_metric().numpy(), atol=1e-12
    )
    target = -1j * (ev.applied - ev.energy * ev.state)
    np.testing.assert_allclose(
        t_amp.adjoint(target).numpy(), t_log.adjoint(target).numpy(), atol=1e-12
    )

    def unavailable_log(x):
        raise ValueError("outside the domain of the log representation")

    with monkeypatch.context() as patch:
        patch.setattr(node_model, "forward", unavailable_log)
        recovered = state.rayleigh_data(H_x)
        assert not recovered.has_node
        tangent = FullSumTangentMap(state, recovered)
        torch.testing.assert_close(
            tangent.adjoint(target), t_amp.adjoint(target), rtol=0, atol=1e-12
        )

    # Part 2: Non-Kähler restricted-manifold counterexample
    # z(theta) = (cos theta, exp(i theta) sin theta), H = sigma_z, theta = pi/4
    # Exact oracle: G = 5/4, F = -1 + i/2, v = 2/5, dE/dt = 2 Re(F) v = -4/5 != 0
    H_z = _build_single_spin_op(0.0, 0.0, 1.0)

    class NonKahlerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor([np.pi / 4.0], dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            t = self.theta[0]
            c0 = torch.cos(t).to(torch.complex128)
            c1 = torch.polar(torch.sin(t), t)
            psi = torch.where(x[:, 0] == 0, c0.expand(len(x)), c1.expand(len(x)))
            return psi * (-torch.as_tensor(log_scale, dtype=torch.float64)).exp()

        def forward(self, x):
            return torch.log(self.amplitude(x, log_scale=0.0))

    nk_model = NonKahlerModel()
    nk_state = FullSumState(H_z.space, nk_model)
    nk_tdvp = TDVP(
        state=nk_state,
        operator=H_z,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.RK4(dt=1e-4),
    )
    res_nk = nk_tdvp.rhs.evaluate(
        0.0, nk_tdvp.layout.flatten(), {"layout": nk_tdvp.layout, "segment_index": 0}
    )
    np.testing.assert_allclose(res_nk.velocity.numpy(), np.array([0.4]), atol=1e-12)

    # Finite-difference energy rate dE/dt matches -4/5 (confirming genuine non-conservation!)
    e0 = nk_state.expect(H_z).real.item()
    nk_tdvp.step()
    e1 = nk_state.expect(H_z).real.item()
    dE_dt = (e1 - e0) / 1e-4
    np.testing.assert_allclose(dE_dt, -0.8, atol=1e-4)

    # Full regularized residual r^2 = Var(H) + v^T G v - 2 v^T b matches direct ||A v - u||^2
    nk_model.theta.data.fill_(np.pi / 4.0)
    ev_nk = nk_state.rayleigh_data(H_z)
    t_nk = FullSumTangentMap(nk_state, ev_nk)
    u_nk = -1j * (ev_nk.applied - ev_nk.energy * ev_nk.state)
    v_reg = torch.tensor([0.2], dtype=torch.float64)  # arbitrary non-optimal regularized velocity
    r_formula = projection_residual(ev_nk.variance, v_reg, t_nk.adjoint(u_nk), t_nk.metric_matvec)
    r_direct = (t_nk.jvp(v_reg) - u_nk).norm().item()
    np.testing.assert_allclose(r_formula, r_direct, atol=1e-12)


def test_u3_exact_complex_state_holomorphic_and_frozen_layout():
    # Part 1: NetKet 2-spin precession H = -2 sum sigma_z, RK4 dt=0.001, T=0.2
    H_prec = _build_ising(2, [], j_zz=0.0, h_x=0.0, h_z=-2.0)
    H_prec_mat = _kronecker_matrix(2, [(-2.0, {0: "Z"}), (-2.0, {1: "Z"})])
    rng = np.random.default_rng(301)
    psi0 = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi0 /= np.linalg.norm(psi0)

    model_prec = LogStateVector(H_prec.space, torch.from_numpy(psi0))
    state_prec = FullSumState(H_prec.space, model_prec)
    tdvp_prec = TDVP(
        state=state_prec,
        operator=H_prec,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.RK4(dt=0.001),
    )
    e_init = state_prec.expect(H_prec).real.item()
    tdvp_prec.run(t_end=0.2)
    _, z_final, _, _ = state_prec.normalized_state()
    z_exact = torch.from_numpy(expm(-1j * H_prec_mat * 0.2) @ psi0)
    assert phase_aligned_ray_distance(z_final, z_exact, SampleParallel()) < 1e-10
    assert abs(state_prec.expect(H_prec).real.item() - e_init) < 1e-11

    # General 3-spin non-commuting TFIM real-time & imag-time ED checks
    edges3 = [(0, 1), (1, 2), (2, 0)]
    H3 = _build_ising(3, edges3, j_zz=-1.0, h_x=-0.7, h_z=0.1)
    H3_mat = _kronecker_matrix(
        3,
        [(-1.0, {i: "Z", j: "Z"}) for i, j in edges3]
        + [(-0.7, {i: "X"}) for i in range(3)]
        + [(0.1, {i: "Z"}) for i in range(3)],
    )
    psi3 = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi3 /= np.linalg.norm(psi3)
    m3 = LogStateVector(H3.space, torch.from_numpy(psi3))
    s3 = FullSumState(H3.space, m3)
    TDVP(
        state=s3,
        operator=H3,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.RK4(dt=0.005),
    ).run(t_end=0.3)
    _, z3_final, _, _ = s3.normalized_state()
    z3_ed = torch.from_numpy(expm(-1j * H3_mat * 0.3) @ psi3)
    assert phase_aligned_ray_distance(z3_final, z3_ed, SampleParallel()) < 1e-8

    # Imaginary-time propagation matches exp(-H * tau) |psi3> normalized
    m3_im = LogStateVector(H3.space, torch.from_numpy(psi3))
    s3_im = FullSumState(H3.space, m3_im)
    TDVP(
        state=s3_im,
        operator=H3,
        propagation="imag",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.RK4(dt=0.005),
    ).run(t_end=0.2)
    _, z3_im, _, _ = s3_im.normalized_state()
    z3_im_ed = expm(-H3_mat * 0.2) @ psi3
    z3_im_ed /= np.linalg.norm(z3_im_ed)
    assert phase_aligned_ray_distance(z3_im, torch.from_numpy(z3_im_ed), SampleParallel()) < 1e-8

    # Part 2: Complex holomorphic RBM equivalence S zdot = -i F vs realified block system
    rbm = HolomorphicComplexRBM(3, 4, seed=303)
    s_rbm = FullSumState(H3.space, rbm)
    ev = s_rbm.rayleigh_data(H3)
    x_all = ev.samples.configurations
    w_all = ev.state.abs().square().numpy()
    # Local energies from exact H|z> / z
    eloc_np = (ev.applied / ev.state).numpy()
    de_np = eloc_np - np.sum(w_all * eloc_np)

    # Build complex derivatives wrt complex parameters z = x + i y
    # Since model is holomorphic in z, d log psi / d z = d log psi / d x (and d / d y = i d / d x)
    O_full = LogDerivatives(rbm, x_all, chunk_size=8).jacobian().numpy()
    sizes = [p.numel() for p in rbm.parameters()]
    offsets = np.cumsum([0] + sizes)
    # Paired parameters: (w_re, w_im), (b_re, b_im), (a_re, a_im)
    re_idx = np.concatenate(
        [
            np.arange(offsets[0], offsets[1]),
            np.arange(offsets[2], offsets[3]),
            np.arange(offsets[4], offsets[5]),
        ]
    )
    im_idx = np.concatenate(
        [
            np.arange(offsets[1], offsets[2]),
            np.arange(offsets[3], offsets[4]),
            np.arange(offsets[5], offsets[6]),
        ]
    )
    Oz = O_full[:, re_idx]
    np.testing.assert_allclose(O_full[:, im_idx], 1j * Oz, atol=1e-12)
    Dz = Oz - (w_all @ Oz)[None, :]
    S_c = (Dz.conj().T * w_all) @ Dz
    F_c = (Dz.conj().T * w_all) @ de_np
    lam = 1e-3
    zdot = np.linalg.solve(S_c + lam * np.eye(S_c.shape[0]), -1j * F_c)
    # Check real block form [[Re S, -Im S], [Im S, Re S]] [xdot; ydot] = [Im F; -Re F]
    re, im = np.real(S_c), np.imag(S_c)
    block_G = np.block([[re, -im], [im, re]])
    block_rhs = np.concatenate([F_c.imag, -F_c.real])
    block_sol = np.linalg.solve(block_G + lam * np.eye(block_G.shape[0]), block_rhs)
    np.testing.assert_allclose(block_sol[: len(zdot)], zdot.real, atol=1e-11)
    np.testing.assert_allclose(block_sol[len(zdot) :], zdot.imag, atol=1e-11)

    tdvp_rbm = TDVP(
        state=s_rbm,
        operator=H3,
        propagation="real",
        solver=solvers.Dense(diag_shift=lam),
        integrator=integrators.Euler(dt=1e-3),
    )
    v_tdvp = tdvp_rbm.rhs.evaluate(
        0.0, tdvp_rbm.layout.flatten(), {"layout": tdvp_rbm.layout, "segment_index": 0}
    ).velocity.numpy()
    np.testing.assert_allclose(v_tdvp[re_idx], zdot.real, atol=1e-11)
    np.testing.assert_allclose(v_tdvp[im_idx], zdot.imag, atol=1e-11)

    # Paired Re/Im freezing (freeze visible bias a_re, a_im) preserves holomorphic equivalence
    rbm.a_re.requires_grad_(False)
    rbm.a_im.requires_grad_(False)
    a_re_before = rbm.a_re.detach().clone()
    a_im_before = rbm.a_im.detach().clone()
    tdvp_frozen = TDVP(
        state=s_rbm,
        operator=H3,
        propagation="real",
        solver=solvers.Dense(diag_shift=lam),
        integrator=integrators.Euler(dt=1e-3),
    )
    keep = len(re_idx) - 3
    zdot_frozen = np.linalg.solve(S_c[:keep, :keep] + lam * np.eye(keep), -1j * F_c[:keep])
    v_fr = tdvp_frozen.rhs.evaluate(
        0.0, tdvp_frozen.layout.flatten(), {"layout": tdvp_frozen.layout, "segment_index": 0}
    ).velocity.numpy()
    tdvp_frozen.step()
    assert torch.equal(rbm.a_re, a_re_before)
    assert torch.equal(rbm.a_im, a_im_before)
    # Match active indices
    w_len, b_len = sizes[0], sizes[2]
    np.testing.assert_allclose(
        np.concatenate([v_fr[:w_len], v_fr[2 * w_len : 2 * w_len + b_len]]),
        zdot_frozen.real,
        atol=1e-11,
    )

    # Frozen parameter subset on NNBF falls back cleanly from factored MinSR and leaves frozen params bit-exact
    vacuum, occupied = Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",))
    fspace = Space([(vacuum, occupied)] * 4, sector={0: 2})
    H_f = _build_hofstadter_obc(2, 2, 2, t=1.0, alpha=0.25, V=1.0)
    nnbf = NNBF(fspace, hidden_sizes=(4,), n_determinants=1, complex_phase=True)
    for p in nnbf.features.parameters():
        p.requires_grad_(False)
    frozen_before = [p.detach().clone() for p in nnbf.features.parameters()]
    mc_nnbf = MCState(nnbf, ExactSampler(fspace), n_samples=128, seed=11)
    TDVP(
        state=mc_nnbf,
        operator=H_f,
        propagation="real",
        solver=solvers.MinSR(diag_shift=1e-2),
        integrator=integrators.Euler(dt=1e-3),
    ).step()
    for p, before in zip(nnbf.features.parameters(), frozen_before, strict=True):
        assert torch.equal(p, before)

    # Modifying a frozen parameter (requires_grad=False) AFTER constructing a stage tangent
    # MUST raise TDVPContractError rather than silently evaluating at the modified weight.
    fs_frz = FullSumState(H3.space, rbm)
    ev_frz = fs_frz.rayleigh_data(H3)
    t_fs_frz = FullSumTangentMap(fs_frz, ev_frz)
    with torch.no_grad():
        rbm.a_re.add_(1.0)
    with pytest.raises(TDVPContractError, match="frozen parameter"):
        t_fs_frz.metric_matvec(torch.ones(t_fs_frz.n_parameters, dtype=torch.float64))
    with torch.no_grad():
        rbm.a_re.copy_(a_re_before)

    raw_frz = mc_nnbf.estimate(H_f)
    t_mc_frz = MCTangentMap(mc_nnbf, raw_frz, raw_frz.for_derivatives, chunk_size=16)
    with torch.no_grad():
        next(nnbf.features.parameters()).add_(0.5)
    with pytest.raises(TDVPContractError, match="frozen parameter"):
        t_mc_frz.jvp(torch.ones(t_mc_frz.n_parameters, dtype=torch.float64))
