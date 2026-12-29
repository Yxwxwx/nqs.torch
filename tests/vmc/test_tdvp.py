"""Focused 9-case scientific and systems regression suite (U1-U9) for TDVP / tVMC."""

from copy import deepcopy
from multiprocessing.process import BaseProcess
from pathlib import Path
from shutil import copyfile
from typing import cast

import h5py
import numpy as np
import pytest
import torch
import torch.distributed as dist
from scipy.linalg import expm
from torch import nn
from torch.multiprocessing.spawn import start_processes

from nqs_torch import HamiltonianDriver, Q
from nqs_torch.checkpoint import _tdvp_identity, load_checkpoint, load_model_state, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import TDVP, VMC
from nqs_torch.dynamics import (
    LowESSError,
    TDVPContractError,
    integrators,
    operators,
    sampling,
    solvers,
)
from nqs_torch.dynamics._tangent import (
    FullSumTangentMap,
    MCTangentMap,
    compute_mc_raw_variance,
    projection_residual,
)
from nqs_torch.dynamics.integrators import phase_aligned_ray_distance
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.gradient import energy_gradient, weighted_vjp
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Space
from nqs_torch.models import NNBF
from nqs_torch.optimizer import QGT, MatrixFreeSR
from nqs_torch.optimizer import MinSR as BaseMinSR
from nqs_torch.sampler import ExactSampler, MetropolisSampler, SampleBatch, SamplerState
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import FullSumState, MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate

# ---------------------------------------------------------------------------
# Independent helper builders (Pauli & spinless-fermion Hamiltonians, models)
# ---------------------------------------------------------------------------


def _pauli_spin_driver(n_sites: int):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(n_sites)
    q0 = driver.Q(0)
    eye = np.eye(2, dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    site_basis = [[(q0, 2)]] * n_sites
    site_ops = [{"": eye, "X": sx, "Y": sy, "Z": sz}] * n_sites
    driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
    return driver


def _build_ising(n_sites: int, edges, *, j_zz: float, h_x: float, h_z: float = 0.0):
    driver = _pauli_spin_driver(n_sites)
    b = driver.expr_builder()
    for i, j in edges:
        b.add_term("ZZ", [i, j], j_zz)
    if h_x != 0.0:
        for i in range(n_sites):
            b.add_term("X", [i], h_x)
    if h_z != 0.0:
        for i in range(n_sites):
            b.add_term("Z", [i], h_z)
    return driver.get_hamiltonian(b.finalize())


def _build_single_spin_op(bx: float, by: float, bz: float, shift: float = 0.0):
    driver = _pauli_spin_driver(1)
    b = driver.expr_builder()
    if bx != 0.0:
        b.add_term("X", [0], bx)
    if by != 0.0:
        b.add_term("Y", [0], by)
    if bz != 0.0:
        b.add_term("Z", [0], bz)
    if shift != 0.0:
        b.add_term("", [], shift)
    return driver.get_hamiltonian(b.finalize())


def _build_hofstadter_obc(nx: int, ny: int, n_fermions: int, *, t=1.0, alpha=0.25, V=2.0, hv=0.0):
    n_sites = nx * ny
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(n_sites, target=driver.Q(n_fermions))
    q0, q1 = driver.Q(0), driver.Q(1)
    eye = np.eye(2, dtype=np.complex128)
    c_dag = (q1, np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128))
    c_ann = (-q1, np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128))
    n_op = (q0, np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128))
    site_basis = [[(q0, 1), (q1, 1)]] * n_sites
    site_ops = [{"": eye, "C": c_dag, "D": c_ann, "N": n_op}] * n_sites
    driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
    b = driver.expr_builder()
    for x in range(nx):
        for y in range(ny):
            i = ny * x + y
            if x + 1 < nx:
                j = ny * (x + 1) + y
                b.add_term("CD", [j, i], -t)
                b.add_term("CD", [i, j], -t)
                if V != 0.0:
                    b.add_term("NN", [i, j], V)
            if y + 1 < ny:
                j = ny * x + (y + 1)
                phase = np.exp(2j * np.pi * alpha * x)
                b.add_term("CD", [j, i], -t * phase)
                b.add_term("CD", [i, j], -t * np.conj(phase))
                if V != 0.0:
                    b.add_term("NN", [i, j], V)
    if hv != 0.0:
        b.add_term("N", [0], hv)
    return driver.get_hamiltonian(b.finalize())


def _kronecker_matrix(n_sites: int, terms):
    """Independent NumPy Kronecker-product oracle for Pauli Hamiltonians."""
    ops = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    dim = 1 << n_sites
    H = np.zeros((dim, dim), dtype=np.complex128)
    for coeff, paulis in terms:
        mat = np.array([[1.0 + 0j]])
        for s in range(n_sites):
            mat = np.kron(mat, ops[paulis.get(s, "I")])
        H += coeff * mat
    return H


class LogStateVector(nn.Module):
    """Exact complete complex state ansatz parameterized by log-amplitude and phase."""

    def __init__(self, space: Space, init_psi: torch.Tensor):
        super().__init__()
        self.space = space
        psi = init_psi.to(torch.complex128)
        psi = psi / psi.norm()
        self.log_amp = nn.Parameter(psi.abs().clamp_min(1e-15).log().to(torch.float64))
        self.phase = nn.Parameter(psi.angle().to(torch.float64))

    def forward(self, x):
        idx = self.space.index.rank(x)
        return torch.complex(self.log_amp[idx], self.phase[idx])

    def amplitude(self, x, *, log_scale=0.0):
        idx = self.space.index.rank(x)
        scale = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return torch.polar((self.log_amp[idx] - scale).exp(), self.phase[idx])


class HolomorphicComplexRBM(nn.Module):
    """Complex RBM parameterized by paired real/imag coordinates (holomorphic in z = x + i y)."""

    def __init__(self, n_sites: int, n_hidden: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.n_sites = n_sites
        self.n_hidden = n_hidden
        self.w_re = nn.Parameter(
            0.15 * torch.randn(n_hidden, n_sites, generator=g, dtype=torch.float64)
        )
        self.w_im = nn.Parameter(
            0.15 * torch.randn(n_hidden, n_sites, generator=g, dtype=torch.float64)
        )
        self.b_re = nn.Parameter(0.1 * torch.randn(n_hidden, generator=g, dtype=torch.float64))
        self.b_im = nn.Parameter(0.1 * torch.randn(n_hidden, generator=g, dtype=torch.float64))
        self.a_re = nn.Parameter(0.1 * torch.randn(n_sites, generator=g, dtype=torch.float64))
        self.a_im = nn.Parameter(0.1 * torch.randn(n_sites, generator=g, dtype=torch.float64))

    def forward(self, x):
        spins = (1.0 - 2.0 * x.to(torch.float64)).to(torch.complex128)
        W = torch.complex(self.w_re, self.w_im)
        b = torch.complex(self.b_re, self.b_im)
        a = torch.complex(self.a_re, self.a_im)
        theta = spins @ W.T + b[None, :]
        # Stable complex log(2 cosh(z)) = z + log(1 + exp(-2z)) for Re(z)>=0 else -z + log(1 + exp(2z))
        pos = theta.real >= 0
        signed = torch.where(pos, theta, -theta)
        log_2cosh = signed + torch.log1p(torch.exp(-2.0 * signed))
        return spins @ a + log_2cosh.sum(dim=-1)


class FrozenBackboneAnsatz(nn.Module):
    """Ordinary nn.Module with a frozen real trunk and trainable complex output head."""

    def __init__(self, n_sites: int, hidden: int = 8, seed: int = 7):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.trunk = nn.Linear(n_sites, hidden, dtype=torch.float64)
        self.head_re = nn.Linear(hidden, 1, dtype=torch.float64)
        self.head_im = nn.Linear(hidden, 1, dtype=torch.float64)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(0.2 * torch.randn(p.shape, generator=g, dtype=torch.float64))

    def forward(self, x):
        s = 1.0 - 2.0 * x.to(torch.float64)
        h = torch.tanh(self.trunk(s))
        return torch.complex(self.head_re(h).squeeze(-1), self.head_im(h).squeeze(-1))


# ---------------------------------------------------------------------------
# U1: Weighted target, realification, dense/dual/whitened/factored/matrix-free
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# U2: Node-safe amplitude tangent oracle & non-Kähler energy non-conservation
# ---------------------------------------------------------------------------


def test_u2_amplitude_node_and_nonkahler_counterexample():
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


# ---------------------------------------------------------------------------
# U3: Exact complex state ED, complex holomorphic Re/Im equivalence, frozen layout
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# U4: ODE convergence order, smooth H(t), piecewise quench, cache revision, adaptive RK23/RK45
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# U5: Regularization spectra, real-force SNR statistics, and unsupported combos
# ---------------------------------------------------------------------------


def test_u5_regularization_snr_and_unsupported_combinations():
    from nqs_torch.optimizer.solver import spectral_solve

    tiny = torch.tensor([1e-310], dtype=torch.float64)
    result = spectral_solve(tiny[:, None], 2 * tiny)
    torch.testing.assert_close(result.direction, torch.full_like(tiny, 2.0))
    with pytest.raises(ValueError, match="psd_tolerance"):
        spectral_solve(tiny[:, None], tiny, psd_tolerance=float("nan"))

    # Independent NumPy spectral filter oracle (hard + 6th-order smooth, zero spectrum, non-PSD)
    rng = np.random.default_rng(501)
    Q_orth, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    eigs = np.array([1e-14, 1e-6, 1e-3, 0.2, 1.0])
    G_np = (Q_orth * eigs) @ Q_orth.T
    b_np = rng.normal(size=5)
    eh, es = 1e-8, 1e-2
    proj = Q_orth.T @ b_np
    active = eigs > eh * eigs.max()
    f = np.zeros_like(eigs)
    f[active] = 1.0 / (1.0 + (es * eigs.max() / eigs[active]) ** 6)
    v_ref = Q_orth @ (np.where(active, f / eigs, 0.0) * proj)

    res_sp = spectral_solve(
        torch.from_numpy(G_np), torch.from_numpy(b_np), hard_cutoff=eh, smooth_cutoff=es
    )
    np.testing.assert_allclose(res_sp.direction.numpy(), v_ref, atol=1e-12)
    assert res_sp.effective_rank == 4

    # Zero spectrum gives zero direction, rank 0, finite
    res_zero = spectral_solve(
        torch.zeros((3, 3), dtype=torch.float64), torch.ones(3, dtype=torch.float64)
    )
    assert res_zero.effective_rank == 0 and torch.all(res_zero.direction == 0)

    # Significantly non-PSD matrix raises NumericalSolverError
    bad_G = torch.diag(torch.tensor([-0.5, 1.0], dtype=torch.float64))
    with pytest.raises(RuntimeError, match="non-PSD"):
        spectral_solve(bad_G, torch.ones(2, dtype=torch.float64))

    # Real-force SNR oracle on IID counts (N = sum(counts), NOT unique U) and MCMC blocks
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    rbm = HolomorphicComplexRBM(2, 2, seed=502)
    x_u = H2.space.index.unrank(torch.arange(4))
    counts = torch.tensor([10, 25, 15, 30], dtype=torch.int64)  # N = 80, U = 4
    batch_counts = SampleBatch(x_u, counts=counts)

    class _FixedSampler:
        iid_samples = True

        def __init__(self, b):
            self._b = b

        def sample(self, model, *, n_samples, generator, state=None):
            return self._b, None

    mc_counts = MCState(rbm, _FixedSampler(batch_counts), n_samples=80, seed=0)
    raw_est = mc_counts.estimate(H2, samples=batch_counts)
    deriv_est = raw_est.for_derivatives
    tangent = MCTangentMap(mc_counts, raw_est, deriv_est, chunk_size=16)

    for prop in ("real", "imag"):
        sample_target = (
            -1j * deriv_est.centered_values if prop == "real" else -deriv_est.centered_values
        )
        target = deriv_est.weights.sqrt() * sample_target
        from nqs_torch.dynamics._protocols import TangentProblem

        prob = TangentProblem(
            tangent=tangent,
            target=target,
            propagation=prop,
            energy=raw_est.mean,
            variance=compute_mc_raw_variance(raw_est, SampleParallel()),
            metadata={
                "backend": "mc",
                "sample_meta": {"reweighted": False},
                "sampler": mc_counts.sampler,
            },
        )
        s0 = 2.0
        # Distinct small diagonal shift breaks exact nullspace degeneracy so NumPy and PyTorch eigh share the unique eigenbasis up to sign.
        reg_break = torch.linspace(1e-3, 2e-3, tangent.n_parameters, dtype=torch.float64)
        sol, _ = solvers.Spectral(
            diag_shift=0.0, diag_regularization=reg_break, hard_cutoff=1e-12, snr_tol=s0
        ).solve(prob)

        # Independent NumPy SNR oracle with exact N = sum(counts) = 80
        O_np = LogDerivatives(rbm, x_u, chunk_size=16).jacobian().numpy()
        c_np = counts.numpy().astype(np.float64)
        N = c_np.sum()
        w_np = c_np / N
        D_np = O_np - (w_np @ O_np)[None, :]
        de_np = raw_est.centered_values.numpy()
        G_reg = ((D_np.conj().T * w_np) @ D_np).real + np.diag(reg_break.numpy())
        mu, V = np.linalg.eigh(G_reg)
        prod = D_np.conj() * de_np[:, None]
        g = prod.imag if prop == "real" else -prod.real
        b_rhs = w_np @ g
        c_proj = g @ V
        mean_c = (c_np[:, None] * c_proj).sum(0) / N
        se_c = np.sqrt((c_np[:, None] * (c_proj - mean_c) ** 2).sum(0) / (N * (N - 1.0)))
        snr_w = np.where(
            np.abs(mean_c) == 0,
            0.0,
            np.where(
                se_c == 0, 1.0, 1.0 / (1.0 + (s0 * se_c / np.maximum(np.abs(mean_c), 1e-300)) ** 6)
            ),
        )
        v_oracle = V @ (snr_w * (V.T @ b_rhs) / mu)
        np.testing.assert_allclose(sol.direction.numpy(), v_oracle, atol=1e-11, rtol=1e-10)

    # MCMC block-means SNR matches independent NumPy block-means oracle
    n_chains, n_steps_c = 6, 8
    idx_mcmc = torch.from_numpy(rng.integers(0, 4, size=n_chains * n_steps_c))
    x_mcmc = x_u[idx_mcmc]
    cids = torch.arange(n_chains * n_steps_c) % n_chains
    tids = 1 + torch.arange(n_chains * n_steps_c) // n_chains
    batch_mcmc = SampleBatch(x_mcmc, chain_ids=cids, time_ids=tids)
    mc_m = MCState(
        rbm, MetropolisSampler(H2.space, n_chains=n_chains), n_samples=len(x_mcmc), seed=1
    )
    est_m = mc_m.estimate(H2, samples=batch_mcmc)
    t_m = MCTangentMap(mc_m, est_m, est_m.for_derivatives, chunk_size=64)
    from nqs_torch.dynamics._protocols import TangentProblem

    prob_m = TangentProblem(
        tangent=t_m,
        target=est_m.for_derivatives.weights.sqrt() * (-1j * est_m.for_derivatives.centered_values),
        propagation="real",
        energy=est_m.mean,
        variance=compute_mc_raw_variance(est_m, SampleParallel()),
        metadata={"backend": "mc", "sample_meta": {"reweighted": False}, "sampler": mc_m.sampler},
    )
    reg_break_m = torch.linspace(1e-3, 2e-3, t_m.n_parameters, dtype=torch.float64)
    sol_m, _ = solvers.Spectral(
        diag_shift=0.0,
        diag_regularization=reg_break_m,
        hard_cutoff=1e-12,
        snr_tol=1.5,
        min_snr_blocks=4,
    ).solve(prob_m)
    # Oracle
    O_m = LogDerivatives(rbm, x_mcmc, chunk_size=64).jacobian().numpy()
    w_m = np.full(len(x_mcmc), 1.0 / len(x_mcmc))
    D_m = O_m - O_m.mean(0, keepdims=True)
    de_m = est_m.centered_values.numpy()
    G_m = ((D_m.conj().T * w_m) @ D_m).real + np.diag(reg_break_m.numpy())
    mu_m, V_m = np.linalg.eigh(G_m)
    g_m = (D_m.conj() * de_m[:, None]).imag
    c_m = g_m @ V_m
    blocks = np.stack([c_m[cids.numpy() == cid].mean(0) for cid in range(n_chains)], axis=0)
    mc_mean = blocks.mean(0)
    mc_se = np.sqrt(((blocks - mc_mean) ** 2).sum(0) / (n_chains * (n_chains - 1.0)))
    w_snr = 1.0 / (1.0 + (1.5 * mc_se / np.abs(mc_mean)) ** 6)
    v_m_oracle = V_m @ (w_snr * (V_m.T @ g_m.mean(0)) / mu_m)
    np.testing.assert_allclose(sol_m.direction.numpy(), v_m_oracle, atol=1e-11, rtol=1e-10)

    # Unsupported Phase-1 combinations MUST be rejected upfront or at solve time
    mc_plain = MCState(rbm, ExactSampler(H2.space), n_samples=64, seed=2)
    fs_plain = FullSumState(H2.space, rbm)
    with pytest.raises(TDVPContractError):
        TDVP(state=mc_plain, operator=H2, integrator=integrators.RK23(adaptive=True))
    with pytest.raises(TDVPContractError):
        TDVP(state=fs_plain, operator=H2, solver=solvers.Spectral(snr_tol=2.0))
    with pytest.raises(TDVPContractError):
        TDVP(
            state=mc_plain,
            operator=H2,
            solver=solvers.Spectral(snr_tol=2.0),
            sampling=sampling.ReweightWithinStep(),
        )
    with pytest.raises(TDVPContractError):
        TDVP(
            state=MCState(rbm, MetropolisSampler(H2.space, sampling_power=1.5), n_samples=64),
            operator=H2,
            solver=solvers.Spectral(snr_tol=2.0),
        )
    with pytest.raises(TDVPContractError):
        TDVP(
            state=mc_plain,
            operator=H2,
            estimator=LocalEnergyEstimator(method="direct", threshold=1e-2),
        )
    with pytest.raises(TDVPContractError):
        TDVP(
            state=mc_plain,
            operator=H2,
            estimator=LocalEnergyEstimator(method="semistochastic", threshold=1e-2),
        )

    # Custom sampler missing chain_ids/time_ids and not IID -> rejected by SNR
    class _OpaqueSampler:
        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(x_u), None

    with pytest.raises(TDVPContractError):
        TDVP(
            state=MCState(rbm, _OpaqueSampler(), n_samples=4),
            operator=H2,
            solver=solvers.Spectral(diag_shift=1e-2, snr_tol=2.0),
            integrator=integrators.Euler(dt=1e-3),
        ).step()

    # Non-equal importance weights rejected by SNR
    class _WeightedSampler:
        iid_samples = True

        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(
                x_u, weights=torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
            ), None

    with pytest.raises(TDVPContractError):
        TDVP(
            state=MCState(rbm, _WeightedSampler(), n_samples=4),
            operator=H2,
            solver=solvers.Spectral(diag_shift=1e-2, snr_tol=2.0),
            integrator=integrators.Euler(dt=1e-3),
        ).step()


# ---------------------------------------------------------------------------
# U6: Stage sampling, anchor reweighting, ESS, raw vs merged variance, MC scaling
# ---------------------------------------------------------------------------


def test_u6_stage_sampling_reweight_ess_and_raw_statistics():
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    x_u = H2.space.index.unrank(torch.arange(4))
    counts = torch.tensor([4, 2, 3, 1], dtype=torch.int64)  # N = 10, U = 4
    base_w = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)

    # Uncompressed equivalent: repeat each row by its count and keep its per-occurrence base_w
    x_raw = torch.repeat_interleave(x_u, counts, dim=0)
    w_raw = torch.repeat_interleave(base_w, counts, dim=0)

    class _DeclaredSampler:
        declares_raw_weight_semantics = True

        def __init__(self, batch):
            self._batch = batch

        def sample(self, model, *, n_samples, generator, state=None):
            return self._batch, None

    # Verify equal base weights at r=1 give ESS == N (sum(counts)), NOT unique U
    rbm_eq = HolomorphicComplexRBM(2, 2, seed=601)
    b_eq = SampleBatch(x_u, counts=counts)
    st_eq = MCState(rbm_eq, _DeclaredSampler(b_eq), n_samples=10, seed=0)
    pol_eq = sampling.ReweightWithinStep(min_ess_fraction=0.5)
    ctx_eq = {"stage_index": 0, "attempt_state": {}}
    _, meta0 = pol_eq.stage_samples(st_eq, context=ctx_eq)
    np.testing.assert_allclose(meta0["ess"], 10.0, atol=1e-12)
    np.testing.assert_allclose(meta0["ess_fraction"], 1.0, atol=1e-12)

    # Verify non-equal base weights preserve a0 at r=1 and compressed == uncompressed at stage 1
    rbm_c = HolomorphicComplexRBM(2, 2, seed=602)
    rbm_r = deepcopy(rbm_c)
    st_c = MCState(
        rbm_c,
        _DeclaredSampler(SampleBatch(x_u, weights=base_w, counts=counts)),
        n_samples=10,
        seed=0,
    )
    st_r = MCState(rbm_r, _DeclaredSampler(SampleBatch(x_raw, weights=w_raw)), n_samples=10, seed=0)
    pol = sampling.ReweightWithinStep(min_ess_fraction=0.1)
    ctx_c, ctx_r = {"stage_index": 0, "attempt_state": {}}, {"stage_index": 0, "attempt_state": {}}
    _, m_c0 = pol.stage_samples(st_c, context=ctx_c)
    _, m_r0 = pol.stage_samples(st_r, context=ctx_r)
    ess0_oracle = (counts.double() * base_w).sum().pow(2) / (counts.double() * base_w.pow(2)).sum()
    np.testing.assert_allclose(m_c0["ess"], ess0_oracle.item(), atol=1e-12)
    np.testing.assert_allclose(m_r0["ess"], ess0_oracle.item(), atol=1e-12)

    # Perturb parameters for stage 1 and check compressed vs uncompressed reweighting
    delta = 0.05
    with torch.no_grad():
        for p_c, p_r in zip(rbm_c.parameters(), rbm_r.parameters(), strict=True):
            p_c.add_(delta)
            p_r.add_(delta)
    ctx_c["stage_index"] = 1
    ctx_r["stage_index"] = 1
    sb_c, m_c1 = pol.stage_samples(st_c, context=ctx_c)
    sb_r, m_r1 = pol.stage_samples(st_r, context=ctx_r)
    np.testing.assert_allclose(m_c1["ess"], m_r1["ess"], atol=1e-12)
    est_c = st_c.estimate(H2, samples=sb_c)
    est_r = st_r.estimate(H2, samples=sb_r)
    np.testing.assert_allclose(est_c.mean.item(), est_r.mean.item(), atol=1e-12)

    # Low ESS fails and rolls back (on_low_ess="error"), and retries whole step (on_low_ess="resample_step")
    rbm_lo = HolomorphicComplexRBM(2, 2, seed=603)
    st_lo = MCState(rbm_lo, ExactSampler(H2.space), n_samples=128, seed=603)
    snap_p = [p.detach().clone() for p in rbm_lo.parameters()]
    tdvp_err = TDVP(
        state=st_lo,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-3),
        integrator=integrators.Heun(dt=0.5),
        sampling=sampling.ReweightWithinStep(min_ess_fraction=0.999999, on_low_ess="error"),
    )
    with pytest.raises(LowESSError):
        tdvp_err.step()
    for p, before in zip(rbm_lo.parameters(), snap_p, strict=True):
        assert torch.equal(p, before)
    assert tdvp_err.time == 0.0 and tdvp_err.step_index == 0

    tdvp_retry = TDVP(
        state=st_lo,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-3),
        integrator=integrators.Heun(dt=0.5),
        sampling=sampling.ReweightWithinStep(
            min_ess_fraction=0.999999, on_low_ess="resample_step", max_resample_retries=1
        ),
    )
    rec_retry = tdvp_retry.step()
    assert rec_retry.resample_retries == 1 and tdvp_retry.step_index == 1

    # Raw variance preserves within-center spread (for_derivatives collapses repeated centers!)
    x_dup = torch.tensor([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=torch.int64)
    vals_noisy = torch.tensor([1.0, 3.0, 2.0, 2.0], dtype=torch.complex128)
    w_dup = torch.full((4,), 0.25, dtype=torch.float64)
    raw_dup = MonteCarloEstimate(SampleBatch(x_dup), vals_noisy, w_dup, vals_noisy.mean())
    merged_dup = raw_dup.for_derivatives
    var_raw = compute_mc_raw_variance(raw_dup, SampleParallel()).item()
    var_merged = compute_mc_raw_variance(merged_dup, SampleParallel()).item()
    np.testing.assert_allclose(var_raw, 0.5, atol=1e-12)
    np.testing.assert_allclose(var_merged, 0.0, atol=1e-12)

    # MC statistical convergence across 3 sample sizes x 8 seeds on small regularized problem
    rbm_stat = HolomorphicComplexRBM(2, 2, seed=604)
    fs_stat = FullSumState(H2.space, rbm_stat)
    v_exact = (
        TDVP(state=fs_stat, operator=H2, solver=solvers.Dense(diag_shift=0.05))
        .rhs.evaluate(
            0.0,
            TDVP(
                state=fs_stat, operator=H2, solver=solvers.Dense(diag_shift=0.05)
            ).layout.flatten(),
            {
                "layout": TDVP(
                    state=fs_stat, operator=H2, solver=solvers.Dense(diag_shift=0.05)
                ).layout,
                "segment_index": 0,
            },
        )
        .velocity
    )
    rms_by_n = []
    for n_samp in (256, 1024, 4096):
        errs = []
        for sd in range(8):
            st_s = MCState(rbm_stat, ExactSampler(H2.space), n_samples=n_samp, seed=700 + sd)
            drv_s = TDVP(state=st_s, operator=H2, solver=solvers.Dense(diag_shift=0.05))
            v_mc = drv_s.rhs.evaluate(
                0.0, drv_s.layout.flatten(), {"layout": drv_s.layout, "segment_index": 0}
            ).velocity
            errs.append((v_mc - v_exact).norm().item() ** 2)
        rms_by_n.append(float(np.sqrt(np.mean(errs))))
    assert rms_by_n[2] < rms_by_n[1] < rms_by_n[0]


# ---------------------------------------------------------------------------
# U7: Transactional rollback, dynamics checkpoint, independent RNG, VMC v2 compat
# ---------------------------------------------------------------------------


def _chain_rows(state: object) -> torch.Tensor:
    assert isinstance(state, SamplerState)
    return state.configurations


def _check_sampler_retries(driver):
    from nqs_torch.driver._tdvp_state import _sampler_restore

    class Chain:
        def __init__(self):
            self.rows = torch.tensor([3])

        def get_state(self):
            return self.rows

        def set_state(self, rows):
            self.rows = rows

    chain = Chain()
    saved = _sampler_restore(chain)
    nested = {"rows": chain.rows}
    saved_nested = _sampler_restore(nested)
    built_in = SamplerState(chain.rows, sweeps=7)
    saved_builtin = _sampler_restore(built_in)
    for _ in range(2):
        chain.rows.zero_()
        assert saved() is chain and chain.rows.item() == 3
        restored = saved_nested()
        assert restored["rows"].item() == 3
        restored["rows"].zero_()
        standard = saved_builtin()
        assert standard.sweeps == 7 and standard.configurations.item() == 3
        standard.configurations.zero_()

    class Incomplete:
        def get_state(self):
            return 1

    driver.measurement_sampler_state = Incomplete()
    driver.state.model.train()
    with pytest.raises(TDVPContractError, match="set_state"):
        driver.measure({"invalid": None})
    assert driver.state.model.training
    driver.measurement_sampler_state = None


def test_u7_transactional_rollback_checkpoint_independent_rng_and_vmc_compat(tmp_path: Path):
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    Mx = _build_ising(2, [], j_zz=0.0, h_x=0.5)

    # Part 1: Inject failure at RK4 stage 3 -> verify full rollback of params, time, RNG, chains
    model_rb = HolomorphicComplexRBM(2, 2, seed=701)
    st_rb = MCState(
        model_rb,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=701,
    )
    drv_rb = TDVP(
        state=st_rb,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.RK4(dt=0.01),
    )
    _check_sampler_retries(drv_rb)
    drv_rb.step()  # establish non-trivial chains and time > 0
    params_before = [p.detach().clone() for p in model_rb.parameters()]
    chains_before = _chain_rows(st_rb.sampler_state).clone()
    srng_before = st_rb.sampler_rng.get_state().clone()
    erng_before = st_rb.estimator_rng.get_state().clone()
    t_before, step_before = drv_rb.time, drv_rb.step_index

    orig_eval = drv_rb.rhs.evaluate

    def failing_stage3(time, parameters, context):
        if context["stage_index"] == 2:
            raise RuntimeError("injected stage 3 failure")
        return orig_eval(time, parameters, context)

    drv_rb.rhs.evaluate = failing_stage3
    with pytest.raises(RuntimeError, match="injected stage 3 failure"):
        drv_rb.step()
    for p, b in zip(model_rb.parameters(), params_before, strict=True):
        assert torch.equal(p, b)
    assert torch.equal(_chain_rows(st_rb.sampler_state), chains_before)
    assert torch.equal(st_rb.sampler_rng.get_state(), srng_before)
    assert torch.equal(st_rb.estimator_rng.get_state(), erng_before)
    assert drv_rb.time == t_before and drv_rb.step_index == step_before

    # Part 1b: Closed transaction boundary on endpoint measurement AND shadow validation failures!
    drv_rb.rhs.evaluate = orig_eval
    mrng_before = drv_rb.measurement_rng.get_state().clone()
    vrng_before = drv_rb.validation_rng.get_state().clone()
    rhs_cnt_before = drv_rb.total_rhs_evals

    def failing_obs(state_obj, batch):
        raise RuntimeError("injected measurement failure")

    with pytest.raises(RuntimeError, match="injected measurement failure"):
        drv_rb.step(observe={"bad": failing_obs})
    for p, b in zip(model_rb.parameters(), params_before, strict=True):
        assert torch.equal(p, b)
    assert drv_rb.time == t_before and drv_rb.step_index == step_before
    assert drv_rb.total_rhs_evals == rhs_cnt_before
    assert torch.equal(drv_rb.measurement_rng.get_state(), mrng_before)
    assert torch.equal(st_rb.sampler_rng.get_state(), srng_before)

    drv_rb.shadow_validation = True
    orig_shadow = drv_rb._compute_shadow_residual

    def failing_shadow(H, velocity):
        raise RuntimeError("injected shadow failure")

    drv_rb._compute_shadow_residual = failing_shadow
    with pytest.raises(RuntimeError, match="injected shadow failure"):
        drv_rb.step()
    drv_rb._compute_shadow_residual = orig_shadow
    drv_rb.shadow_validation = False
    for p, b in zip(model_rb.parameters(), params_before, strict=True):
        assert torch.equal(p, b)
    assert drv_rb.time == t_before and drv_rb.step_index == step_before
    assert torch.equal(drv_rb.validation_rng.get_state(), vrng_before)

    # Part 1b2: Standalone measure() transactional rollback & retry parity!
    # Case 1: Sampling succeeds, observable callback fails -> accepted dynamics state untouched,
    # measurement RNG/chains rolled back; retry after clearing fault matches clean twin bit-for-bit.
    m_meas_a = HolomorphicComplexRBM(2, 2, seed=715)
    m_meas_b = deepcopy(m_meas_a)
    st_ma = MCState(
        m_meas_a,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=715,
    )
    st_mb = MCState(
        m_meas_b,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=715,
    )
    drv_ma = TDVP(
        state=st_ma,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    drv_mb = TDVP(
        state=st_mb,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    drv_ma.step()
    drv_mb.step()
    # Warm up measurement chains once identically on both twins
    obs0_a = drv_ma.measure({"Mx": Mx})
    obs0_b = drv_mb.measure({"Mx": Mx})
    assert obs0_a is not None and obs0_b is not None
    np.testing.assert_allclose(obs0_a["Mx"], obs0_b["Mx"], atol=1e-14)
    prod_p_before = [p.detach().clone() for p in m_meas_a.parameters()]
    prod_rng_before = st_ma.sampler_rng.get_state().clone()
    prod_erng_before = st_ma.estimator_rng.get_state().clone()
    prod_chains_before = _chain_rows(st_ma.sampler_state).clone()
    meas_rng_before = drv_ma.measurement_rng.get_state().clone()
    meas_erng_before = drv_ma.measurement_estimator_rng.get_state().clone()
    meas_chains_before = drv_ma.measurement_sampler_state.configurations.clone()
    t_acc_before, step_acc_before = drv_ma.time, drv_ma.step_index

    with pytest.raises(RuntimeError, match="standalone obs boom"):
        drv_ma.measure(
            {
                "bad": lambda st_obj, batch: (_ for _ in ()).throw(
                    RuntimeError("standalone obs boom")
                )
            }
        )
    # Accepted step & production state untouched; measurement stream rolled back!
    assert drv_ma.time == t_acc_before and drv_ma.step_index == step_acc_before
    for p, b in zip(m_meas_a.parameters(), prod_p_before, strict=True):
        assert torch.equal(p, b)
    assert torch.equal(st_ma.sampler_rng.get_state(), prod_rng_before)
    assert torch.equal(st_ma.estimator_rng.get_state(), prod_erng_before)
    assert torch.equal(_chain_rows(st_ma.sampler_state), prod_chains_before)
    assert torch.equal(drv_ma.measurement_rng.get_state(), meas_rng_before)
    assert torch.equal(drv_ma.measurement_estimator_rng.get_state(), meas_erng_before)
    assert torch.equal(drv_ma.measurement_sampler_state.configurations, meas_chains_before)

    # Case 2: Estimator consumes measurement_estimator_rng then raises -> estimator_rng reference
    # restored to production RNG and measurement_estimator_rng rolled back!
    orig_prod_est_rng_obj = st_ma.estimator_rng

    class _ConsumingFailingEstimator:
        def __call__(self, H_op, model_obj, configs, *, generator):
            _ = torch.rand(4, generator=generator, device=configs.device)
            raise RuntimeError("estimator consumed rng then failed")

    orig_drv_est = drv_ma.estimator
    drv_ma.estimator = _ConsumingFailingEstimator()
    with pytest.raises(RuntimeError, match="estimator consumed rng then failed"):
        drv_ma.measure({"Mx": Mx})
    drv_ma.estimator = orig_drv_est
    assert st_ma.estimator_rng is orig_prod_est_rng_obj
    assert torch.equal(drv_ma.measurement_rng.get_state(), meas_rng_before)
    assert torch.equal(drv_ma.measurement_estimator_rng.get_state(), meas_erng_before)
    assert torch.equal(drv_ma.measurement_sampler_state.configurations, meas_chains_before)
    assert torch.equal(st_ma.estimator_rng.get_state(), prod_erng_before)

    # Retry after clearing faults matches clean twin bit-for-bit!
    obs1_a = drv_ma.measure({"Mx": Mx})
    obs1_b = drv_mb.measure({"Mx": Mx})
    assert obs1_a is not None and obs1_b is not None
    np.testing.assert_allclose(obs1_a["Mx"], obs1_b["Mx"], atol=1e-14, rtol=0.0)
    assert torch.equal(
        drv_ma.measurement_sampler_state.configurations,
        drv_mb.measurement_sampler_state.configurations,
    )

    # Part 1c: Custom EvolutionRHS returning empty diagnostics={} succeeds cleanly
    from nqs_torch.dynamics import RHSResult

    class _MinimalCustomRHS:
        def evaluate(self, time, parameters, context):
            return RHSResult(velocity=torch.full_like(parameters, 0.5), diagnostics={})

    m_cust = HolomorphicComplexRBM(2, 1, seed=709)
    theta_c0 = torch.cat([p.detach().reshape(-1) for p in m_cust.parameters()])
    drv_cust = TDVP(
        state=FullSumState(H2.space, m_cust),
        operator=H2,
        rhs=_MinimalCustomRHS(),
        integrator=integrators.Heun(dt=0.02),
    )
    rec_cust = drv_cust.step()
    assert rec_cust.energy is None and rec_cust.variance is None
    assert rec_cust.projection_residual is None and rec_cust.linear_residual is None
    torch.testing.assert_close(drv_cust.layout.flatten(), theta_c0 + 0.01, atol=1e-13, rtol=1e-13)

    # Part 2: Independent measurement & shadow validation do NOT perturb production trajectory/RNG
    m_plain = HolomorphicComplexRBM(2, 2, seed=702)
    m_obs = deepcopy(m_plain)
    s_plain = MCState(
        m_plain,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=702,
    )
    s_obs = MCState(
        m_obs,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=702,
    )
    d_plain = TDVP(
        state=s_plain,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    d_obs = TDVP(
        state=s_obs,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
        shadow_validation=True,
    )
    d_plain.run(n_steps=3)
    h_obs = d_obs.run(n_steps=3, observe={"Mx": Mx})
    assert h_obs[-1].observables is not None and "Mx" in h_obs[-1].observables
    assert h_obs[-1].shadow_residual is not None and h_obs[-1].shadow_residual >= 0.0
    for p1, p2 in zip(m_plain.parameters(), m_obs.parameters(), strict=True):
        assert torch.equal(p1, p2)
    assert torch.equal(s_plain.sampler_rng.get_state(), s_obs.sampler_rng.get_state())
    assert torch.equal(_chain_rows(s_plain.sampler_state), _chain_rows(s_obs.sampler_state))

    # Part 3: Dynamics checkpoint round-trip (continuous 4 steps == 2 steps + save/load + 2 steps)
    # Also tests frozen parameters and mismatch rejection!
    class IdentifiedBackbone(FrozenBackboneAnsatz):
        activation = "tanh"

        def checkpoint_identity(self):
            return {"activation": self.activation}

    m_cont = IdentifiedBackbone(2, hidden=4, seed=703)
    for p in m_cont.trunk.parameters():
        p.requires_grad_(False)
    m_split = deepcopy(m_cont)
    m_resume = deepcopy(m_cont)
    s_cont = MCState(
        m_cont,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=6, n_discard=2),
        n_samples=24,
        seed=703,
    )
    s_split = MCState(
        m_split,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=6, n_discard=2),
        n_samples=24,
        seed=703,
    )
    s_res = MCState(
        m_resume,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=6, n_discard=2),
        n_samples=24,
        seed=999,
    )

    d_cont = TDVP(
        state=s_cont,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    d_split = TDVP(
        state=s_split,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    d_res = TDVP(
        state=s_res,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )

    d_cont.run(n_steps=4, observe={"Mx": Mx})
    d_split.run(n_steps=2, observe={"Mx": Mx})
    chk = tmp_path / "tdvp.chk"
    save_checkpoint(d_split, chk, fingerprint="u7-tdvp-test")
    # load_model_state works on dynamics checkpoint
    loaded_sd = load_model_state(chk)
    assert set(loaded_sd.keys()) == set(m_split.state_dict().keys())
    # Mismatched fingerprint is rejected
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(d_res, chk, fingerprint="wrong-fp")
    m_resume.activation = "different"
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(d_res, chk, fingerprint="u7-tdvp-test")
    m_resume.activation = "tanh"

    legacy = tmp_path / "tdvp-v1.chk"
    copyfile(chk, legacy)
    with h5py.File(legacy, "r+") as file:
        file.attrs["version"] = 1
        file.attrs["identity"] = _tdvp_identity(d_split, "u7-tdvp-test", version=1)
    load_checkpoint(d_res, legacy, fingerprint="u7-tdvp-test")
    assert d_res.step_index == d_split.step_index and d_res.time == d_split.time
    load_checkpoint(d_res, chk, fingerprint="u7-tdvp-test")
    d_res.run(n_steps=2, observe={"Mx": Mx})
    for p1, p2 in zip(m_cont.parameters(), m_resume.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-13, rtol=1e-13)
    assert abs(d_cont.time - d_res.time) < 1e-14 and d_cont.step_index == d_res.step_index

    # Part 4: Legacy VMC v2 checkpoint remains 100% functional
    m_vmc = HolomorphicComplexRBM(2, 2, seed=704)
    st_vmc = FullSumState(H2.space, m_vmc)
    opt_vmc = torch.optim.SGD(m_vmc.parameters(), lr=0.01)
    vmc = VMC(H2, state=st_vmc, optimizer=opt_vmc)
    vmc.step()
    vmc_chk = tmp_path / "vmc.chk"
    save_checkpoint(vmc, vmc_chk, fingerprint="u7-vmc-v2")
    m_vmc2 = HolomorphicComplexRBM(2, 2, seed=705)
    vmc2 = VMC(
        H2,
        state=FullSumState(H2.space, m_vmc2),
        optimizer=torch.optim.SGD(m_vmc2.parameters(), lr=0.01),
    )
    load_checkpoint(vmc2, vmc_chk, fingerprint="u7-vmc-v2")
    assert vmc2.iteration == 1
    for p1, p2 in zip(m_vmc.parameters(), m_vmc2.parameters(), strict=True):
        assert torch.equal(p1, p2)


# ---------------------------------------------------------------------------
# U8: Multi-rank global weights, uneven + empty ranks, distributed checkpoint & failure sync
# ---------------------------------------------------------------------------


def _u8_worker(rank: int, world_size: int, store_path: str, chk_path: str, ref_params: dict):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        parallel = SampleParallel(dist.group.WORLD)
        H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
        x_all = H2.space.index.unrank(torch.arange(4))

        # Partition 4 states unevenly across 3 ranks: rank 0 gets 3, rank 1 gets 1, rank 2 is EMPTY (0)!
        slices = [(0, 3), (3, 4), (4, 4)]
        lo, hi = slices[rank]
        weights_global = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)

        class _PartitionedSampler:
            declares_raw_weight_semantics = True

            def sample(self, model, *, n_samples, generator, state=None):
                return SampleBatch(x_all[lo:hi], weights=weights_global[lo:hi]), None

        # Compare Spectral, replicated MinSR, sharded CG MinSR, MatrixFree on identical global draws
        for solver_name, solver in (
            ("spectral", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
            (
                "minsr_rep",
                solvers.MinSR(diag_shift=0.05, gram_storage="replicated", solver="cholesky"),
            ),
            (
                "minsr_shard",
                solvers.MinSR(
                    diag_shift=0.05, gram_storage="sharded", solver="cg", tolerance=1e-10
                ),
            ),
            ("matrix_free", solvers.MatrixFree(diag_shift=0.05, tolerance=1e-10)),
        ):
            model = HolomorphicComplexRBM(2, 2, seed=801)
            st = MCState(model, _PartitionedSampler(), n_samples=4, seed=10, parallel=parallel)
            drv = TDVP(state=st, operator=H2, solver=solver, integrator=integrators.Heun(dt=0.02))
            drv.run(n_steps=2)
            actual = drv.layout.flatten().numpy()
            np.testing.assert_allclose(actual, ref_params[solver_name], atol=1e-8, rtol=1e-8)

        # Distributed FullSum TDVP matches single-rank FullSum TDVP (Spectral, sharded CG MinSR, SVD)
        for fs_key, fs_solver in (
            ("full_sum", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
            (
                "full_sum_minsr",
                solvers.MinSR(
                    diag_shift=0.05, gram_storage="sharded", solver="cg", tolerance=1e-10
                ),
            ),
            ("full_sum_svd", solvers.SVD(diag_shift=0.05, hard_cutoff=1e-12)),
        ):
            model_fs = HolomorphicComplexRBM(2, 2, seed=801)
            st_fs = FullSumState(H2.space, model_fs, parallel=parallel)
            drv_fs = TDVP(
                state=st_fs,
                operator=H2,
                solver=fs_solver,
                integrator=integrators.RK4(dt=0.02),
            )
            drv_fs.run(n_steps=2)
            np.testing.assert_allclose(
                drv_fs.layout.flatten().numpy(), ref_params[fs_key], atol=1e-9, rtol=1e-9
            )

        # Empty-rank MCMC SNR: rank-local disjoint chains (rank 0: chains 0..3, rank 1: chains 4..5, rank 2: EMPTY!)
        rng_m = np.random.default_rng(808)
        n_c, n_t = 6, 4
        idx_m = torch.from_numpy(rng_m.integers(0, 4, size=n_c * n_t))
        x_m = x_all[idx_m]
        c_m = torch.arange(n_c * n_t) % n_c
        t_m = 1 + torch.arange(n_c * n_t) // n_c
        if rank == 0:
            mask_r = c_m < 4
        elif rank == 1:
            mask_r = c_m >= 4
        else:
            mask_r = torch.zeros_like(c_m, dtype=torch.bool)

        class _EmptyRankMCMCSampler:
            def sample(self, model, *, n_samples, generator, state=None):
                if not bool(mask_r.any()):
                    return SampleBatch(x_m[mask_r]), None
                return SampleBatch(x_m[mask_r], chain_ids=c_m[mask_r], time_ids=t_m[mask_r]), None

        m_snr = HolomorphicComplexRBM(2, 2, seed=801)
        reg_snr = torch.linspace(
            0.02, 0.04, sum(p.numel() for p in m_snr.parameters()), dtype=torch.float64
        )
        drv_snr = TDVP(
            state=MCState(
                m_snr, _EmptyRankMCMCSampler(), n_samples=len(x_m), seed=5, parallel=parallel
            ),
            operator=H2,
            solver=solvers.Spectral(
                diag_shift=0.0,
                diag_regularization=reg_snr,
                hard_cutoff=1e-12,
                snr_tol=1.5,
                min_snr_blocks=4,
            ),
            integrator=integrators.Euler(dt=0.02),
        )
        drv_snr.step()
        np.testing.assert_allclose(
            drv_snr.layout.flatten().numpy(), ref_params["mcmc_snr"], atol=1e-9, rtol=1e-9
        )

        # Empty-rank stage_discard > 0 with tempered Metropolis (collective _born_weights) — NO hang!
        m_temp = HolomorphicComplexRBM(2, 2, seed=801)
        temp_sampler = MetropolisSampler(
            H2.space,
            rule=LocalRule(),
            n_chains=2,
            sweep_size=1,
            n_discard=1,
            sampling_power=1.5,
            parallel=parallel,
        )
        # n_samples=2 across 3 ranks -> rank 0 gets 1, rank 1 gets 1, rank 2 gets 0 (empty!)
        drv_temp = TDVP(
            state=MCState(m_temp, temp_sampler, n_samples=2, seed=12, parallel=parallel),
            operator=H2,
            solver=solvers.Dense(diag_shift=0.1),
            integrator=integrators.Heun(dt=0.01),
            sampling=sampling.ResampleEachStage(stage_discard=2),
        )
        drv_temp.run(n_steps=2)

        # Distributed checkpoint save + load matches continuous run across all ranks
        model_fs = HolomorphicComplexRBM(2, 2, seed=801)
        drv_fs = TDVP(
            state=FullSumState(H2.space, model_fs, parallel=parallel),
            operator=H2,
            solver=solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12),
            integrator=integrators.RK4(dt=0.02),
        )
        drv_fs.run(n_steps=2)
        save_checkpoint(drv_fs, chk_path, fingerprint="u8-dist-chk")
        model_fs2 = HolomorphicComplexRBM(2, 2, seed=999)
        drv_fs2 = TDVP(
            state=FullSumState(H2.space, model_fs2, parallel=parallel),
            operator=H2,
            solver=solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12),
            integrator=integrators.RK4(dt=0.02),
        )
        load_checkpoint(drv_fs2, chk_path, fingerprint="u8-dist-chk")
        np.testing.assert_allclose(
            drv_fs2.layout.flatten().numpy(), ref_params["full_sum"], atol=1e-12
        )

        # Rank-local failure on rank 1 inside commit/measurement phase -> coordinated rollback on ALL ranks
        before_obs_fail = drv_fs.layout.flatten().clone()
        t_obs_fail = drv_fs.time

        def rank1_obs_fail(state_obj):
            if rank == 1:
                raise RuntimeError("rank-1 endpoint observe boom")
            return 0.0

        obs_raised = False
        try:
            drv_fs.step(observe={"boom": rank1_obs_fail})
        except RuntimeError:
            obs_raised = True
        assert obs_raised
        torch.testing.assert_close(drv_fs.layout.flatten(), before_obs_fail)
        assert drv_fs.time == t_obs_fail

        # Rank-local failure on rank 1 only during stage 2 -> cleanly coordinated & rolled back on ALL ranks without hang
        before_fail = drv_fs.layout.flatten().clone()
        orig_op_at = drv_fs.operator_schedule.operator_at
        call_count = {"n": 0}

        def rank1_fail_op(t, *, segment_index=None):
            call_count["n"] += 1
            if rank == 1 and call_count["n"] == 2:
                raise RuntimeError("rank-1 local boom")
            return orig_op_at(t, segment_index=segment_index)

        drv_fs.operator_schedule.operator_at = rank1_fail_op
        raised = False
        try:
            drv_fs.step()
        except RuntimeError:
            raised = True
        assert raised
        torch.testing.assert_close(drv_fs.layout.flatten(), before_fail)

        # Rank-local failure on rank 1 inside diagnostic sampling (measurement & shadow) with
        # rank_local ExactSampler -> ALL ranks coordinate exit before estimate() collectives & roll back!
        m_diag = HolomorphicComplexRBM(2, 2, seed=801)
        exact_s = ExactSampler(H2.space)
        orig_exact_sample = exact_s.sample
        fail_mode = {"which": None, "calls": 0}

        def guarded_exact_sample(model, *, n_samples, generator, state=None):
            fail_mode["calls"] += 1
            # During Euler step: call 1 = production stage 0, call 2 = shadow or measurement
            if rank == 1 and fail_mode["which"] == "step_diag" and fail_mode["calls"] == 2:
                raise RuntimeError("rank-1 diagnostic sampling boom")
            if rank == 1 and fail_mode["which"] == "standalone_measure":
                raise RuntimeError("rank-1 standalone measure sampling boom")
            return orig_exact_sample(model, n_samples=n_samples, generator=generator, state=state)

        exact_s.sample = guarded_exact_sample
        st_diag = MCState(m_diag, exact_s, n_samples=6, seed=88, parallel=parallel)
        drv_diag = TDVP(
            state=st_diag,
            operator=H2,
            solver=solvers.Dense(diag_shift=0.1),
            integrator=integrators.Euler(dt=0.01),
            shadow_validation=False,
        )
        # 1) Measurement sampling failure inside step(observe=...)
        p_diag0 = drv_diag.layout.flatten().clone()
        t_diag0 = drv_diag.time
        mrng_diag0 = drv_diag.measurement_rng.get_state().clone()
        fail_mode["which"], fail_mode["calls"] = "step_diag", 0
        diag_meas_raised = False
        try:
            drv_diag.step(observe={"H": H2})
        except RuntimeError:
            diag_meas_raised = True
        assert diag_meas_raised
        torch.testing.assert_close(drv_diag.layout.flatten(), p_diag0)
        assert drv_diag.time == t_diag0
        assert torch.equal(drv_diag.measurement_rng.get_state(), mrng_diag0)

        # 2) Shadow validation sampling failure inside step() with shadow_validation=True
        drv_diag.shadow_validation = True
        vrng_diag0 = drv_diag.validation_rng.get_state().clone()
        fail_mode["which"], fail_mode["calls"] = "step_diag", 0
        diag_sh_raised = False
        try:
            drv_diag.step()
        except RuntimeError:
            diag_sh_raised = True
        drv_diag.shadow_validation = False
        assert diag_sh_raised
        torch.testing.assert_close(drv_diag.layout.flatten(), p_diag0)
        assert drv_diag.time == t_diag0
        assert torch.equal(drv_diag.validation_rng.get_state(), vrng_diag0)

        # 3) Standalone measure() sampling failure on rank 1 -> coordinated rollback without touching accepted step
        fail_mode["which"], fail_mode["calls"] = None, 0
        drv_diag.step()
        p_after_step = drv_diag.layout.flatten().clone()
        t_after_step = drv_diag.time
        mrng_after = drv_diag.measurement_rng.get_state().clone()
        fail_mode["which"], fail_mode["calls"] = "standalone_measure", 0
        standalone_raised = False
        try:
            drv_diag.measure({"H": H2})
        except RuntimeError:
            standalone_raised = True
        assert standalone_raised
        torch.testing.assert_close(drv_diag.layout.flatten(), p_after_step)
        assert drv_diag.time == t_after_step
        assert torch.equal(drv_diag.measurement_rng.get_state(), mrng_after)
    finally:
        dist.destroy_process_group()


def test_u8_distributed_global_weights_uneven_and_empty_ranks(tmp_path: Path):
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    x_all = H2.space.index.unrank(torch.arange(4))
    weights_global = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)

    class _AllSampler:
        declares_raw_weight_semantics = True

        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(x_all, weights=weights_global), None

    ref = {}
    for name, solver in (
        ("spectral", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
        ("minsr_rep", solvers.MinSR(diag_shift=0.05, gram_storage="replicated", solver="cholesky")),
        (
            "minsr_shard",
            solvers.MinSR(diag_shift=0.05, gram_storage="replicated", solver="cg", tolerance=1e-10),
        ),
        ("matrix_free", solvers.MatrixFree(diag_shift=0.05, tolerance=1e-10)),
    ):
        m = HolomorphicComplexRBM(2, 2, seed=801)
        d = TDVP(
            state=MCState(m, _AllSampler(), n_samples=4, seed=10),
            operator=H2,
            solver=solver,
            integrator=integrators.Heun(dt=0.02),
        )
        d.run(n_steps=2)
        ref[name] = d.layout.flatten().numpy()

    for fs_key, fs_solver in (
        ("full_sum", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
        ("full_sum_minsr", solvers.MinSR(diag_shift=0.05, solver="cg", tolerance=1e-10)),
        ("full_sum_svd", solvers.SVD(diag_shift=0.05, hard_cutoff=1e-12)),
    ):
        m_fs = HolomorphicComplexRBM(2, 2, seed=801)
        d_fs = TDVP(
            state=FullSumState(H2.space, m_fs),
            operator=H2,
            solver=fs_solver,
            integrator=integrators.RK4(dt=0.02),
        )
        d_fs.run(n_steps=2)
        ref[fs_key] = d_fs.layout.flatten().numpy()

    # Single-rank MCMC SNR reference for empty-rank comparison
    rng_m = np.random.default_rng(808)
    n_c, n_t = 6, 4
    idx_m = torch.from_numpy(rng_m.integers(0, 4, size=n_c * n_t))
    x_m = x_all[idx_m]
    c_m = torch.arange(n_c * n_t) % n_c
    t_m = 1 + torch.arange(n_c * n_t) // n_c

    class _AllMCMCSampler:
        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(x_m, chain_ids=c_m, time_ids=t_m), None

    m_snr_ref = HolomorphicComplexRBM(2, 2, seed=801)
    reg_snr = torch.linspace(
        0.02, 0.04, sum(p.numel() for p in m_snr_ref.parameters()), dtype=torch.float64
    )
    d_snr_ref = TDVP(
        state=MCState(m_snr_ref, _AllMCMCSampler(), n_samples=len(x_m), seed=5),
        operator=H2,
        solver=solvers.Spectral(
            diag_shift=0.0,
            diag_regularization=reg_snr,
            hard_cutoff=1e-12,
            snr_tol=1.5,
            min_snr_blocks=4,
        ),
        integrator=integrators.Euler(dt=0.02),
    )
    d_snr_ref.step()
    ref["mcmc_snr"] = d_snr_ref.layout.flatten().numpy()

    from time import perf_counter

    store = str(tmp_path / "gloo_store")
    chk = str(tmp_path / "dist_tdvp.chk")
    ctx = start_processes(_u8_worker, args=(3, store, chk, ref), nprocs=3, join=False)
    assert ctx is not None
    try:
        deadline = perf_counter() + 120.0
        while not ctx.join(timeout=max(0.1, deadline - perf_counter())):
            if perf_counter() >= deadline:
                raise TimeoutError("U8 distributed worker timed out (possible collective hang)")
    except BaseException:
        for proc in cast(list[BaseProcess], ctx.processes):
            if proc.is_alive():
                proc.terminate()
        raise


# ---------------------------------------------------------------------------
# U9: Manual Hamiltonian conventions, Hofstadter Peierls phases & Fermi signs, manifest
# ---------------------------------------------------------------------------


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
