"""Spin adaptation, transition matrices and physical Ritz roots."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import (
    OneBodyOperator,
    estimate_subspace,
    solve_generalized_ritz,
    subspace_principal_angles,
)
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import (
    NNBF,
    ProductWavefunction,
    SpinAdaptedNNBF,
    StateCollection,
    Transformer,
)
from nqs_torch.models.spin import Couple, Spin, SpinExpansion, prepare_spin_expansion
from nqs_torch.objective import NES
from nqs_torch.sampler import ExactSum, MeasureBatch
from nqs_torch.vqs import MultiState

from ._dense import _DenseOp, _independent_spin_square, _TableState
from ._excited import _make_hubbard_3orb


def test_spin_and_orbital_sets(monkeypatch):
    from nqs_torch.models._ops._spin_slater import grouped_spin_capacity, grouped_spin_row_tile

    # All three sets fit at 48 rows. Two sets fit at 49 under the same cap.
    matrix_bytes = 64 * 4**2 + 128
    gathered_row = 8 * 3 * 4**2
    budget = 48 * (3 * 5 * matrix_bytes + gathered_row)
    assert grouped_spin_row_tile(137, 49, 5, 3, 4, budget) == 48
    assert grouped_spin_row_tile(47, 49, 5, 3, 4, budget) == 49
    assert grouped_spin_row_tile(3, 1, 5, 3, 4, 10 * matrix_bytes + gathered_row) == 1
    assert grouped_spin_capacity(4, budget, 48 * gathered_row) >= 48 * 3 * 5
    assert grouped_spin_capacity(4, budget, 49 * gathered_row) < 49 * 3 * 5
    many_sets_budget = 256 << 20
    rows = grouped_spin_row_tile(21672, 5461, 1, 18, 16, many_sets_budget)
    gathered_many = 8 * rows * 18 * 16**2
    matrix_batch = grouped_spin_capacity(16, many_sets_budget, gathered_many)
    assert gathered_many + matrix_batch * (64 * 16**2 + 128) <= many_sets_budget
    assert matrix_batch >= rows

    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))
    s2_ref = _independent_spin_square(x_all, 3)

    tight = SpinAdaptedNNBF(
        space,
        two_s=0,
        n_orbital_sets=18,
        decomposition="real_interpolation",
        determinant_chunk_size=1,
        memory_budget_bytes=800,
    )
    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr("nqs_torch.models._ops._spin_slater.nvidia_arch", lambda device: (7, 0))
        actual = tight.amplitude(x_all)
        tight.execution = "torch"
        torch.testing.assert_close(actual, tight.amplitude(x_all), atol=1e-13, rtol=1e-13)

    class InvalidBackbone(nn.Module):
        def forward(self, x):
            return (x,)

    invalid = SpinAdaptedNNBF(space, two_s=0, two_sz=0, backbone=InvalidBackbone())
    with pytest.raises(ValueError, match="backbone must return"):
        invalid(x_all[:1])

    for left, right, two_s, ms2 in (
        (8, 8, 2, 2),
        (5, 5, 0, 0),
        (4, 4, 2, 2),
        (2, 2, 4, 0),
        (5, 3, 2, 0),
        (3, 5, 2, 0),
    ):
        tree = Couple(Spin(left), Spin(right), two_s)
        real = prepare_spin_expansion(
            left + right,
            two_s=two_s,
            two_sz=ms2,
            spin_tree=tree,
            decomposition="real_interpolation",
        )
        fourier = prepare_spin_expansion(
            left + right, two_s=two_s, two_sz=ms2, spin_tree=tree, decomposition="fourier"
        )
        assert not real.coefficients.is_complex() and real.factors.shape[0] <= min(left, right) + 1
        beta = (left + right - ms2) // 2
        coeff = np.zeros(right + 2)
        mult = np.zeros_like(coeff)
        for k in range(right + 1):
            j = beta - k
            if not 0 <= j <= left:
                continue
            spins = np.array([1] * j + [0] * (left - j) + [1] * k + [0] * (right - k))
            values = [
                (
                    exp.factors.numpy()[:, np.arange(left + right), spins].prod(1)
                    @ exp.coefficients.numpy()
                )
                for exp in (real, fourier)
            ]
            np.testing.assert_allclose(values[0], values[1], atol=1e-12, rtol=1e-12)
            mult[k] = math.comb(left, j) * math.comb(right, k)
            coeff[k] = values[0]
        residual = np.zeros_like(coeff)
        for k in range(right + 1):
            if mult[k] == 0:
                continue
            j = beta - k
            # S² at fixed projection flips unlike spins in the same or opposite leaves.
            diagonal = (ms2 / 2) ** 2 + (left + right) / 2 + j * (left - j) + k * (right - k)
            residual[k] = (diagonal - two_s * (two_s + 2) / 4) * coeff[k]
            residual[k] += j * (right - k) * coeff[k + 1] + (left - j) * k * coeff[k - 1]
        assert abs(float(mult @ coeff**2) - 1) < 1e-11
        assert np.linalg.norm(mult**0.5 * residual) < 1e-11

    # Subcase U5.1: D=1 compatibility & D=2,3 exact sum + complex phase + FD + exact S^2 residual
    torch.manual_seed(51)
    sa_d1 = SpinAdaptedNNBF(
        space, two_s=0, hidden_sizes=(8,), n_orbital_sets=1, dtype=torch.float64
    )
    assert sa_d1.n_orbital_sets == 1 and "n_orbital_sets" not in sa_d1._identity

    # Custom complex backbone returning [B, D, sites, columns] verifying exact sum over D single-set models
    class _ComplexMultiSetBackbone(nn.Module):
        def __init__(self, sites, cols, d_sets):
            super().__init__()
            self.re = nn.Parameter(torch.randn(d_sets, sites, cols, dtype=torch.float64))
            self.im = nn.Parameter(torch.randn(d_sets, sites, cols, dtype=torch.float64))

        def forward(self, occ):
            base = torch.complex(self.re, self.im)
            return base[None] * (1.0 + 0.15 * occ[:, None, :, None])

    bb = _ComplexMultiSetBackbone(3, 2, 3)
    sa_d3 = SpinAdaptedNNBF(space, two_s=0, n_orbital_sets=3, backbone=bb, dtype=torch.float64)
    assert sa_d3.n_orbital_sets == 3 and sa_d3._identity.get("n_orbital_sets") == 3

    sa_real_spin = SpinAdaptedNNBF(
        space,
        two_s=0,
        n_orbital_sets=3,
        backbone=bb,
        dtype=torch.float64,
        decomposition="real_interpolation",
        determinant_chunk_size=1,
    )
    scales = torch.linspace(-3, 3, len(x_all), dtype=torch.float64)
    val_fourier = sa_d3.amplitude(x_all, log_scale=scales)
    val_real = sa_real_spin.amplitude(x_all, log_scale=scales)
    torch.testing.assert_close(val_real, val_fourier, atol=1e-11, rtol=1e-11)
    assert (
        SpinExpansion.from_state_dict(sa_real_spin.state_dict()).decomposition
        == "real_interpolation"
    )
    cotangent = val_fourier.detach() * (0.15 - 0.2j)
    g_fourier = torch.autograd.grad(val_fourier, (bb.re, bb.im), grad_outputs=cotangent)
    g_real = torch.autograd.grad(val_real, (bb.re, bb.im), grad_outputs=cotangent)
    torch.testing.assert_close(g_fourier, g_real, atol=1e-9, rtol=1e-9)

    # Verify sum of 3 individual D=1 models equals sa_d3 to machine precision
    amps_d3 = sa_d3.amplitude(x_all, log_scale=0.0)
    sum_single = torch.zeros_like(amps_d3)
    for d_idx in range(3):

        class _SliceBB(nn.Module):
            def __init__(self, re_d, im_d):
                super().__init__()
                self.re = nn.Parameter(re_d.detach().clone())
                self.im = nn.Parameter(im_d.detach().clone())

            def forward(self, occ):
                return torch.complex(self.re, self.im)[None] * (1.0 + 0.15 * occ[:, :, None])

        sa_1 = SpinAdaptedNNBF(
            space, two_s=0, n_orbital_sets=1, backbone=_SliceBB(bb.re[d_idx], bb.im[d_idx])
        )
        sum_single = sum_single + sa_1.amplitude(x_all, log_scale=0.0)
    assert float((amps_d3 - sum_single).abs().max().item()) < 1e-13, "[U5.1] D-set sum mismatch"

    # Spin purity S=0 exact residual r_S = ||(S^2 - 0) psi|| / ||psi|| < 1e-13
    psi_np = amps_d3.detach().numpy()
    r_s = np.linalg.norm(s2_ref @ psi_np) / np.linalg.norm(psi_np)
    assert r_s < 1e-13, f"[U5.1] SpinAdaptedNNBF D=3 spin residual={r_s}"

    # Verify JVP and VJP against finite difference on D=3 SpinAdaptedNNBF
    u_re = torch.randn_like(bb.re)
    u_im = torch.randn_like(bb.im)
    v_cot = torch.complex(
        torch.randn(len(x_all), dtype=torch.float64), torch.randn(len(x_all), dtype=torch.float64)
    )
    val = sa_d3.amplitude(x_all, log_scale=0.0)
    g_re, g_im = torch.autograd.grad(val, (bb.re, bb.im), grad_outputs=v_cot)
    eps = 1e-6
    with torch.no_grad():
        bb.re.add_(eps * u_re)
        bb.im.add_(eps * u_im)
        vp = sa_d3.amplitude(x_all, log_scale=0.0)
        bb.re.sub_(2 * eps * u_re)
        bb.im.sub_(2 * eps * u_im)
        vm = sa_d3.amplitude(x_all, log_scale=0.0)
        bb.re.add_(eps * u_re)
        bb.im.add_(eps * u_im)
    fd_dir = (vp - vm) / (2 * eps)
    lhs = float((v_cot.conj() * fd_dir).real.sum().item())
    rhs = float(((g_re * u_re).sum() + (g_im * u_im).sum()).item())
    assert abs(lhs - rhs) < 1e-6, f"[U5.1] D=3 VJP/FD mismatch: {lhs} vs {rhs}"

    # Subcase U5.2: Built-in D=2 SpinAdaptedNNBF in NES (K=2 states, D_orb=2 independent of K!)
    sa_fam = StateCollection(
        [
            SpinAdaptedNNBF(
                space, two_s=0, hidden_sizes=(12,), n_orbital_sets=2, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    st_sa = MultiState(space, model=sa_fam, sampling=ExactSum())
    ExcitedVMC(
        H, state=st_sa, objective=NES(), optimizer=torch.optim.Adam(sa_fam.parameters(), lr=0.03)
    ).run(n_steps=40)
    est_sa = estimate_subspace(H, states=sa_fam, sampling=ExactSum(), measure_spin=True)
    assert est_sa.spin_squared is not None
    assert float(est_sa.spin_squared.abs().max().item()) < 1e-12, (
        f"[U5.2] SA singlet S^2={est_sa.spin_squared}"
    )
    assert est_sa.spin_variances is not None
    assert float(est_sa.spin_variances.abs().max().item()) < 1e-12

    # Subcase U5.3: Fixed Ms != pure S on Transformer & spin-dependent correlator; total-occ correlator preserves S
    torch.manual_seed(53)
    tr = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    est_tr = estimate_subspace(H, states=[tr], sampling=ExactSum(), measure_spin=True)
    assert est_tr.spin_squared is not None
    assert est_tr.spin_squared[0].item() > 1e-3, (
        "[U5.3] random Transformer in Ms=0 is not spin-pure"
    )

    class _TotalOccCorrelator(nn.Module):
        def forward(self, x):
            n_tot = ((x & 1) + (x >> 1)).to(torch.float64)
            return 0.2 * (n_tot * torch.tensor([1.0, -0.5, 0.3], dtype=torch.float64)).sum(dim=1)

    sa_corr = ProductWavefunction(sa_d1, _TotalOccCorrelator())
    est_corr = estimate_subspace(H, states=[sa_corr], sampling=ExactSum(), measure_spin=True)
    assert est_corr.spin_squared is not None
    assert abs(est_corr.spin_squared[0].item()) < 1e-12, (
        "[U5.3] total-occ correlator must preserve S^2"
    )

    # Subcase U5.4: Projected-CP reports spin_loss separately from measured S^2 residual
    sa_cp = SpinAdaptedNNBF(
        space,
        two_s=0,
        hidden_sizes=(8,),
        n_orbital_sets=2,
        decomposition="projected_cp",
        spin_rank=2,
        spin_tol=1e-4,
    )
    est_cp = estimate_subspace(H, states=[sa_cp], sampling=ExactSum(), measure_spin=True)
    assert est_cp.spin_squared is not None
    assert sa_cp.spin_loss >= 0.0 and torch.isfinite(est_cp.spin_squared).all()


def test_shuffled_chain_ritz_matches_independent_complex_pencils():
    from nqs_torch.estimator._jackknife import _jackknife_ritz
    from nqs_torch.estimator._subspace_statistics import _estimate_mcmc_tau_int

    rng = np.random.default_rng(22735)
    chains = np.repeat([-17, 5, 2**41, 2**44], 6)
    times = np.tile(np.arange(6), 4)
    perm = rng.permutation(len(times))
    weights = rng.dirichlet(np.ones(len(times)))
    f = rng.normal(size=(len(times), 3)) + 1j * rng.normal(size=(len(times), 3))
    hf = rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)
    expected = []
    for omitted in np.unique(chains):
        w = weights * (chains != omitted)
        left = f.conj().T * w
        gram, projected = left @ f, left @ hf
        inv = np.linalg.inv(np.linalg.cholesky(gram))
        white = inv @ ((projected + projected.conj().T) / 2) @ inv.conj().T
        expected.append(np.linalg.eigvalsh(white))

    def shuffled(x):
        return torch.from_numpy(x[perm])

    jk = _jackknife_ritz(
        shuffled(weights),
        shuffled(f),
        shuffled(hf),
        shuffled(chains),
        1e-10,
        2,
        time_ids=shuffled(times),
    )
    assert jk.status == "valid" and jk.energies is not None
    np.testing.assert_allclose(jk.energies.numpy(), expected, atol=1e-12, rtol=1e-12)

    # A short chain is excluded. The two others are truncated to their common length.
    labels = np.repeat([100, -2, 44], [3, 5, 6])
    ticks = np.concatenate([np.arange(n) for n in (3, 5, 6)])
    perm = rng.permutation(len(ticks))
    values = ticks.astype(float)
    values[-1] = 1000
    tau = _estimate_mcmc_tau_int(shuffled(values), shuffled(labels), shuffled(ticks))
    assert tau == pytest.approx(2.0)


def test_ritz_transitions_and_degeneracy():
    H = _make_hubbard_3orb()
    space = H.space
    rng = np.random.default_rng(808)

    # Subcase U8.1: Rank deficiency detection and negative Gram eigenvalue rejection
    S_def = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    H_def = torch.tensor([[2.0, 2.0], [2.0, 2.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="rank-deficient"):
        solve_generalized_ritz(S_def, H_def, require_full_rank=True)
    res_def = solve_generalized_ritz(S_def, H_def, require_full_rank=False)
    assert res_def.rank_deficient and res_def.effective_rank == 1

    S_neg = torch.tensor([[1.0, 0.0], [0.0, -0.5]], dtype=torch.float64)
    with pytest.raises(ValueError, match="negative eigenvalue"):
        solve_generalized_ritz(S_neg, torch.eye(2, dtype=torch.float64))

    # A diagonal reweighting leaves the physical span and complex pencil unchanged.
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    for device in devices:
        bare = torch.tensor([[2, 1j], [-1j, 3]], dtype=torch.complex128, device=device)
        scales = torch.tensor([1.0, 1e-80], dtype=torch.float64, device=device)
        overlap = torch.diag(scales.square()).to(torch.complex128)
        pencil = bare * scales[:, None] * scales[None, :]
        scaled = solve_generalized_ritz(overlap, pencil.conj(), require_full_rank=True)
        golden = bare.real.new_tensor([(5 - np.sqrt(5)) / 2, (5 + np.sqrt(5)) / 2])
        torch.testing.assert_close(scaled.energies, golden, atol=1e-12, rtol=0)
        C = scaled.eigenvectors
        torch.testing.assert_close(C.mH @ overlap @ C, torch.eye(2, dtype=C.dtype, device=device))
        torch.testing.assert_close(scaled.gram_eigenvalues, scales.square().flip((0,)))

        unit = float.fromhex("0x0.0000000000001p-1022")
        subnormal = torch.tensor(
            [[unit, unit], [unit, 2 * unit]], dtype=torch.float64, device=device
        )
        resolved = solve_generalized_ritz(subnormal, 2 * subnormal, require_full_rank=True)
        torch.testing.assert_close(resolved.energies, subnormal.new_tensor([2, 2]))
        with pytest.raises(ValueError, match="negative eigenvalue"):
            indefinite = subnormal.new_tensor([[0, 1], [1, 1]])
            solve_generalized_ritz(indefinite, indefinite)
        subnormal_skew = subnormal.new_full((3, 3), unit).triu(1)
        with pytest.raises(ValueError, match="Hamiltonian matrix anti-Hermitian"):
            identity = torch.eye(3, dtype=subnormal.dtype, device=device)
            solve_generalized_ritz(identity, subnormal_skew, hermitian_tol=unit)
        large = subnormal.new_tensor([[1e308]])
        root = solve_generalized_ritz(torch.ones_like(large), large, compute_nes_direct=False)
        torch.testing.assert_close(root.energies, large.flatten())

        for dtype, off_diagonal in ((torch.float64, 2), (torch.complex128, 2j)):
            eye = 1e200 * torch.eye(2, dtype=dtype, device=device)
            asymmetric = 1e200 * torch.tensor(
                [[1, off_diagonal], [0, 3]], dtype=dtype, device=device
            )
            with pytest.raises(ValueError, match="Hamiltonian matrix anti-Hermitian"):
                solve_generalized_ritz(eye, asymmetric, hermitian_tol=1e-5)
            with pytest.raises(ValueError, match="overlap matrix anti-Hermitian"):
                solve_generalized_ritz(asymmetric, eye, hermitian_tol=1e-5)
            ritz = solve_generalized_ritz(eye, asymmetric, hermitian_tol=0.4)
            assert ritz.anti_hermitian_H_norm == pytest.approx(np.sqrt(2) * 1e200)

            tiny_defect = torch.tensor(
                [[1e150, 0.5e-20 * off_diagonal], [0, 1e150]], dtype=dtype, device=device
            )
            for tolerance in (0, 1e-200):
                with pytest.raises(ValueError, match="Hamiltonian matrix anti-Hermitian"):
                    solve_generalized_ritz(eye, tiny_defect, hermitian_tol=tolerance)
            ritz = solve_generalized_ritz(eye, tiny_defect, hermitian_tol=1e-100)
            assert ritz.anti_hermitian_H_norm == pytest.approx(1e-20 / np.sqrt(2), abs=0)

    # Subcase U8.2: Non-Hermitian NES direct matrix preserves complex eigenvalues (no silent .real)
    S_nh = torch.eye(2, dtype=torch.complex128)
    H_nh = torch.tensor([[1.0, 1.0], [-1.0, 1.0]], dtype=torch.complex128)
    res_nh = solve_generalized_ritz(S_nh, H_nh, compute_nes_direct=True)
    assert res_nh.anti_hermitian_H_norm > 1.0
    assert res_nh.nes_direct_eigenvalues is not None
    assert float(res_nh.nes_direct_eigenvalues.imag.abs().max().item()) > 0.5, (
        "[U8.2] complex NES direct eigenvalues were silently truncated"
    )

    # Subcase U8.3: Complex transition observable invariance under common scale Z_u & non-unitary basis transform
    d = space.index.dimension
    psi_cols = rng.normal(size=(d, 3)) + 1j * rng.normal(size=(d, 3))
    fam1 = StateCollection(
        [_TableState(space, psi_cols[:, a].real, psi_cols[:, a].imag) for a in range(3)]
    )
    M_nonu = np.array([[1.2, 0.3j, -0.4], [-0.2, 0.9, 0.5], [0.1j, -0.3, 1.4]])
    psi_tr = psi_cols @ M_nonu
    fam2 = StateCollection(
        [_TableState(space, psi_tr[:, a].real, psi_tr[:, a].imag) for a in range(3)]
    )

    h1_obs = np.array([[0.2, 0.4 + 0.3j, 0.0], [0.4 - 0.3j, -0.1, 0.5], [0.0, 0.5, 0.3]])
    ob = OneBodyOperator(space, h1_obs)
    est1 = estimate_subspace(H, states=fam1, sampling=ExactSum(), observables={"dipole": ob})
    est2 = estimate_subspace(H, states=fam2, sampling=ExactSum(), observables={"dipole": ob})
    assert float((est1.energies - est2.energies).abs().max().item()) < 1e-11
    # Transition magnitudes |O^{Ritz}_{ab}| are gauge-invariant under arbitrary root phases!
    assert (
        float(
            (est1.observables["dipole"].abs() - est2.observables["dipole"].abs()).abs().max().item()
        )
        < 1e-11
    )
    assert est1.orthonormality_error < 1e-12

    # Subcase U8.4: Degenerate subspace principal angles
    U_true = torch.eye(4, dtype=torch.complex128)[:, :2]
    rot = torch.tensor([[0.6, 0.8j], [-0.8, 0.6j]], dtype=torch.complex128)
    U_rot = U_true @ rot
    angles, dist_p = subspace_principal_angles(U_true, U_rot)
    assert float(angles.max().item()) < 1e-12 and dist_p < 1e-12

    # A collapsed pair can share one exact root without spanning the full doublet.
    collapsed = U_true[:, :1] * torch.tensor([1.0, 2.0j], dtype=U_true.dtype)
    angles, dist_p = subspace_principal_angles(U_true, collapsed)
    assert angles.shape == (1,) and angles.item() < 1e-7
    assert dist_p == pytest.approx(1.0)
    scaled = U_true * torch.tensor([1e-140, 1e140], dtype=torch.float64)
    angles, dist_p = subspace_principal_angles(scaled, U_true[:, :1])
    assert angles.shape == (1,) and dist_p == pytest.approx(1.0)
    angles, dist_p = subspace_principal_angles(U_true, torch.zeros_like(U_true))
    assert angles.numel() == 0 and dist_p == pytest.approx(2**0.5)

    # Subcase U8.5 (R3): Short-sample return contract (B=1,2,3), disabled jackknife,
    # mandatory 2-state rank-dropping counterexample, unequal chains, coalesced batch, and valid SE dims
    x_all_h = space.index.unrank(torch.arange(space.index.dimension))
    m_short = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    for b_short in (1, 2, 3):
        mb_s = MeasureBatch(x_all_h[:b_short], torch.zeros(b_short, dtype=torch.float64))
        est_s = estimate_subspace(H, states=[m_short], sampling=mb_s)
        assert torch.isfinite(est_s.energies).all()
        assert est_s.energy_errors is None and est_s.gap_errors is None
        assert est_s.sampling_diagnostics["statistical_status"] == "insufficient_samples"

    est_dis = estimate_subspace(
        H,
        states=[m_short],
        sampling=MeasureBatch(x_all_h[:8], torch.zeros(8, dtype=torch.float64)),
        n_jackknife_blocks=1,
    )
    assert est_dis.energy_errors is None
    assert est_dis.sampling_diagnostics["statistical_status"] == "disabled"

    # Mandatory 2-state rank-dropping counterexample: independent NumPy oracle + real _jackknife_ritz & estimate_subspace!
    from nqs_torch.estimator._jackknife import _jackknife_ritz

    H2_np = np.array([[0.0, 1.0], [1.0, 0.0]])
    f_np = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    h_np = f_np @ H2_np
    w_np = np.full(4, 0.25)
    S_np = (w_np[:, None] * f_np).T @ f_np
    H_sub_np = (w_np[:, None] * f_np).T @ h_np
    assert np.allclose(np.linalg.eigvalsh(2.0 * H_sub_np), [-1.0, 1.0])
    for blk_idx in (np.array([0, 1]), np.array([2, 3])):
        S_loo_np = S_np - (w_np[blk_idx, None] * f_np[blk_idx]).T @ f_np[blk_idx]
        assert np.linalg.matrix_rank(S_loo_np) == 1

    jk_drop = _jackknife_ritz(
        torch.tensor(w_np, dtype=torch.float64),
        torch.tensor(f_np, dtype=torch.float64),
        torch.tensor(h_np, dtype=torch.float64),
        torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        rank_tol=1e-10,
        n_blocks=2,
        requested_rank=2,
        target_rank=2,
    )
    assert jk_drop.energy_errors is None and jk_drop.gap_errors is None
    assert jk_drop.status == "rank_unstable"
    assert jk_drop.requested_rank == 2 and jk_drop.full_rank == 2 and jk_drop.min_replica_rank == 1
    assert jk_drop.invalid_blocks == 2 and "replica_rank_drop" in jk_drop.invalid_reasons

    # Remove a dominant chain without rounding away a genuinely present weak direction.
    weak_f = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1e-9]], dtype=torch.float64)
    weak_h = weak_f * weak_f.new_tensor([1, 3])
    jk_weak = _jackknife_ritz(
        weak_f.new_full((4,), 0.25),
        weak_f,
        weak_h,
        torch.tensor([0, 0, 1, 1]),
        rank_tol=1e-10,
        n_blocks=2,
        requested_rank=2,
        target_rank=2,
    )
    assert jk_weak.status == "valid" and jk_weak.min_replica_rank == 2
    torch.testing.assert_close(jk_weak.energy_errors, weak_f.new_zeros(2), atol=1e-13, rtol=0)

    # Same 2-state counterexample through real estimate_subspace()!
    space2 = Space([[Q(groups=())] * 2])
    H2_op = _DenseOp(space2, H2_np)
    fam_2drop = StateCollection(
        [_TableState(space2, np.array([1.0, 0.0])), _TableState(space2, np.array([0.0, 1.0]))]
    )
    mb_2drop = MeasureBatch(
        torch.tensor([[0], [0], [1], [1]], dtype=torch.int64),
        torch.zeros(4, dtype=torch.float64),
        chain_ids=torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        time_ids=torch.tensor([0, 1, 0, 1], dtype=torch.int64),
    )
    est_2drop = estimate_subspace(H2_op, states=fam_2drop, sampling=mb_2drop, n_jackknife_blocks=2)
    torch.testing.assert_close(
        est_2drop.energies, torch.tensor([-1.0, 1.0], dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
    assert est_2drop.energy_errors is None and est_2drop.gap_errors is None
    assert est_2drop.jackknife_energies is None and est_2drop.energy_sum_error is None
    assert est_2drop.sampling_diagnostics["ritz_max_jackknife_variance_share"] is None
    assert est_2drop.sampling_diagnostics["statistical_status"] == "rank_unstable"
    assert est_2drop.sampling_diagnostics["min_replica_rank"] == 1
    assert est_2drop.sampling_diagnostics["state_importance_ess"] == [2.0, 2.0]
    assert est_2drop.sampling_diagnostics["state_chain_importance_ess"] == [1.0, 1.0]

    # Unequal chain lengths, coalesced batch, and single-chain missing time_ids -> unavailable/invalid SE
    mb_uneq = MeasureBatch(
        x_all_h[:6],
        torch.zeros(6, dtype=torch.float64),
        chain_ids=torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int64),
    )
    est_uneq = estimate_subspace(H, states=[m_short], sampling=mb_uneq)
    assert est_uneq.energy_errors is None
    assert est_uneq.sampling_diagnostics["statistical_status"] == "invalid_blocks"
    assert est_uneq.sampling_diagnostics["state_chain_importance_ess"] is None

    mb_coal = MeasureBatch(
        x_all_h[:4],
        torch.zeros(4, dtype=torch.float64),
        counts=torch.tensor([2, 2, 2, 2], dtype=torch.int64),
    )
    est_coal = estimate_subspace(H, states=[m_short], sampling=mb_coal)
    assert est_coal.energy_errors is None
    assert est_coal.sampling_diagnostics["statistical_status"] == "unavailable_metadata"

    mb_1c_notime = MeasureBatch(
        x_all_h[:8],
        torch.zeros(8, dtype=torch.float64),
        chain_ids=torch.zeros(8, dtype=torch.int64),
        time_ids=None,
    )
    est_1c_notime = estimate_subspace(H, states=[m_short], sampling=mb_1c_notime)
    assert est_1c_notime.energy_errors is None
    assert est_1c_notime.sampling_diagnostics["statistical_status"] == "unavailable_metadata"

    # Valid multi-state jackknife returns SE matching reported root & gap dimensions
    mb_valid = MeasureBatch(
        x_all_h[torch.arange(16) % len(x_all_h)],
        torch.zeros(16, dtype=torch.float64),
        chain_ids=torch.repeat_interleave(torch.arange(4, dtype=torch.int64), 4),
        time_ids=torch.arange(4, dtype=torch.int64).repeat(4),
    )
    est_val = estimate_subspace(H, states=fam1, sampling=mb_valid)
    assert est_val.sampling_diagnostics["statistical_status"] == "valid"
    assert (
        est_val.energy_errors is not None and est_val.energy_errors.shape == est_val.energies.shape
    )
    assert est_val.gap_errors is not None and len(est_val.gap_errors) == len(est_val.energies) - 1

    # Duplicate configurations can share exact actions but never their sample weights.
    repeated = mb_valid.configurations.repeat_interleave(2, dim=0)
    for offsets in (torch.zeros(2), torch.tensor([-0.25, 0.5])):
        shared = MeasureBatch(
            repeated,
            offsets.double().repeat(16),
            weights=torch.arange(32, dtype=torch.float64),
            chain_ids=torch.arange(4).repeat_interleave(8),
            time_ids=torch.arange(8).repeat(4),
        )
        compact = estimate_subspace(H, states=fam1, sampling=shared, observables={"H": H})
        direct = estimate_subspace(
            H, states=fam1, sampling=shared, observables={"H": H}, execution="torch"
        )
        torch.testing.assert_close(compact.overlap, direct.overlap)
        torch.testing.assert_close(compact.hamiltonian, direct.hamiltonian)
        torch.testing.assert_close(compact.jackknife_energies, direct.jackknife_energies)
        for key in ("n_distinct_physical_rows_local", "n_static_chains", "ritz_importance_ess"):
            np.testing.assert_allclose(
                compact.sampling_diagnostics[key], direct.sampling_diagnostics[key]
            )

    # Independent leave-one-chain-out solves retain the covariance between roots.
    assert mb_valid.chain_ids is not None and est_val.jackknife_energies is not None
    omitted = []
    for chain in range(4):
        keep = mb_valid.chain_ids != chain
        subset = MeasureBatch(mb_valid.configurations[keep], mb_valid.log_measure[keep])
        omitted.append(
            estimate_subspace(H, states=fam1, sampling=subset, n_jackknife_blocks=1).energies
        )
    replicas = torch.stack(omitted)
    torch.testing.assert_close(est_val.jackknife_energies, replicas)
    # Omitting one high-influence chain can dominate uncertainty even at high weight ESS.
    from nqs_torch.estimator._jackknife import _jackknife_variance_share

    delta = replicas.numpy() - replicas.numpy().mean(axis=0)
    sq = delta**2
    share = est_val.sampling_diagnostics["ritz_max_jackknife_variance_share"]
    for root, denom in enumerate(sq.sum(axis=0)):
        if denom > 1e-20:
            np.testing.assert_allclose(share[root], sq[:, root].max() / denom, atol=1e-9)
    extreme = torch.tensor([[1e-200, 8.0]] * 3 + [[2e-200, 8.0]], dtype=torch.float64)
    measured = _jackknife_variance_share(extreme)
    assert measured is not None and measured[0] == pytest.approx(0.75) and measured[1] is None
    trace_se = replicas.sum(dim=1).std(unbiased=False) * math.sqrt(3)
    assert est_val.energy_sum_error is not None
    torch.testing.assert_close(est_val.energy_sum_error, trace_se)
    torch.testing.assert_close(
        est_val.energy_errors, replicas.std(dim=0, unbiased=False) * math.sqrt(3)
    )
    gaps = replicas[:, 1:] - replicas[:, :1]
    torch.testing.assert_close(est_val.gap_errors, gaps.std(dim=0, unbiased=False) * math.sqrt(3))

    # Subcase U8.6 (C1.2): Shift-invariant degeneracy clustering under energy-zero shifts (e.g. ecore)
    from nqs_torch.estimator._jackknife import _find_degenerate_clusters

    e_pair = torch.tensor([-1.0, -0.9995], dtype=torch.float64)
    for shift in (0.0, 1000.0, -1000.0):
        assert _find_degenerate_clusters(e_pair + shift, gap_tol=1e-5) == ((0,), (1,))
        assert _find_degenerate_clusters(e_pair + shift, gap_tol=1e-3) == ((0, 1),)
    # Exact degeneracy and both sides of threshold
    e_mixed = torch.tensor([-149.67, -149.453, -149.453, -149.4475], dtype=torch.float64)
    for shift in (0.0, 128.9971992380356, -500.0):
        assert _find_degenerate_clusters(e_mixed + shift, gap_tol=1e-5) == ((0,), (1, 2), (3,))
    e_sides = torch.tensor([0.0, 5e-5, 2.5e-4], dtype=torch.float64)
    assert _find_degenerate_clusters(e_sides, gap_tol=1e-4) == ((0, 1), (2,))
    assert _find_degenerate_clusters(e_sides + 1000.0, gap_tol=1e-4) == ((0, 1), (2,))

    # Adding/removing ecore in estimate_subspace leaves clusters & Ritz subspace invariant and shifts energies by ecore
    drv_ec = HamiltonianDriver()
    drv_ec.set_symmetry_groups("U1Fermi", "U1")
    drv_ec.initialize_system(3, target=drv_ec.Q(2, 0))
    h1_ec = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    g2_ec = np.zeros((3,) * 4)
    for idx_i in range(3):
        g2_ec[idx_i, idx_i, idx_i, idx_i] = 2.0
    ecore_shift = -128.997
    H_shifted = drv_ec.get_qc_hamiltonian(h1e=h1_ec, g2e=g2_ec, ecore=ecore_shift)
    est_base = estimate_subspace(H, states=fam1, sampling=ExactSum(), degeneracy_gap_tol=1e-5)
    assert est_base.jackknife_energies is None and est_base.energy_sum_error is None
    assert est_base.sampling_diagnostics["ritz_max_jackknife_variance_share"] is None
    est_sh = estimate_subspace(H_shifted, states=fam1, sampling=ExactSum(), degeneracy_gap_tol=1e-5)
    torch.testing.assert_close(
        est_sh.energies - ecore_shift, est_base.energies, atol=1e-11, rtol=1e-11
    )
    assert (
        est_sh.sampling_diagnostics["degenerate_clusters"]
        == est_base.sampling_diagnostics["degenerate_clusters"]
    )
    assert est_sh.sampling_diagnostics["degeneracy_gap_tol"] == 1e-5
    assert (
        est_sh.sampling_diagnostics["degeneracy_clustering_basis"] == "point_estimate_absolute_gap"
    )
    assert "mc_unresolved_adjacent_pairs" in est_val.sampling_diagnostics
