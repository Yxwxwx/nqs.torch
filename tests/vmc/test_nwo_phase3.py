"""Focused Phase 3 NWO regressions (9 collected cases covering real/complex algebra,
SDS contraction, split audit, segmented resume, and lock enforcement).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.linalg import block_diag, eigh

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    audit_nwo_split_abc,
    build_protected_external_transform,
    build_sds_basis_map,
    check_projected_curvature,
    compute_c_screen,
    decompose_p_residual,
    eval_split_panel_vy,
    pattern_mean_diagonal,
    solve_anchor_galerkin,
    subspace_overlap_cos2,
    track_roots_by_u,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_preconditioned_design_and_target,
    nwo_block_jacobi_metric_and_pullback,
    unpreconditioned_tangent_change,
)
from nqs_torch.local_energy import apply_operator, apply_operator_pair
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, prepare_spin_expansion
from nqs_torch.sampler import ExcitationRankMeasure, MeasureBatch

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.validation.nwo_phase2.cases import CaseSpec  # noqa: E402
from tools.validation.nwo_phase3.compare import paired_gap_bootstrap  # noqa: E402
from tools.validation.nwo_phase3.lock import build_production_lock, validate_lock  # noqa: E402
from tools.validation.nwo_phase3.nes_runner import Phase3NESRunner, run_nes_segment  # noqa: E402
from tools.validation.nwo_phase3.prepare import estimate_anchor_kzz  # noqa: E402
from tools.validation.nwo_phase3.runner import (  # noqa: E402
    Phase3NWOTrainer,
    compute_phase3_pilot_scales,
    run_nwo_segment,
)


def _tiny_h4_system():
    """Small 4-orbital, 4-electron (2a, 2b) singlet synthetic QC Hamiltonian (dim=36)."""
    rng = np.random.default_rng(31415)
    n = 4
    h1 = rng.normal(scale=0.3, size=(n, n))
    h1 = 0.5 * (h1 + h1.T) + np.diag([-1.2, -0.8, 0.5, 1.1])
    g2 = np.zeros((n, n, n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            val = 0.4 / (1.0 + abs(i - j))
            g2[i, i, j, j] = val
    g2 = 0.5 * (g2 + g2.transpose(2, 3, 0, 1))
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(n, target=drv.Q(4, 0))
    H = drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.25)
    pats = [(2, 2, 0, 0), (2, 1, 1, 0), (2, 1, 0, 1), (1, 2, 1, 0), (1, 2, 0, 1)]
    ref = NWOReference.from_patterns(H, pats, two_s=0, tile_size=16, device="cpu")
    blk0 = ref.initial(n_roots=2, downshift=0.3, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0, min_denom_tol=1e-4)
    spec = CaseSpec(
        case_id="TinyH4",
        input_dir=Path("."),
        ncas=4,
        nelec=(2, 2),
        two_s=0,
        n_roots=2,
        n_guard=1,
        downshift=0.3,
        rhf_row=(3, 3, 0, 0),
        non_enumerative_required=False,
        representation="electron",
        spin_tree=(2, 2, 0),
        hamiltonian_digest=ref.hamiltonian_digest,
        reference_digest=ref.digest,
        anchor_digest=anc.digest,
        block0_digest=blk0.digest,
    )
    tree = Couple(Spin(2), Spin(2), 0)
    plan = prepare_spin_expansion(
        tree.slots, two_s=0, two_sz=0, spin_tree=tree, decomposition="fourier"
    )
    heads = []
    for k in range(2):
        torch.manual_seed(100 + k)
        heads.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=0,
                two_sz=0,
                spin_tree=tree,
                spin_expansion=plan,
                decomposition=plan.decomposition,
                representation="electron",
                hidden_sizes=(8,),
                n_orbital_sets=1,
                dtype=torch.float64,
            )
        )
    fam = StateCollection(heads)
    return H, spec, ref, anc, blk0, fam


def test_p3_spin_pattern_q_mask_node_tangent_and_core_hf() -> None:
    """1. Full spin pattern, Q mask, node tangent preservation, and nonzero HF on core rows."""
    H, _, ref, anc, _, fam = _tiny_h4_system()
    assert ref.spin_complete and ref.mask_exact
    assert ref.orthogonality_error < 1e-11
    q_fam = QProjectedFamily(fam, ref)
    all_rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension, dtype=torch.int64))
    ell = torch.zeros(2, dtype=torch.float64)
    f_all = q_fam.amplitude(all_rows, log_scale=ell.reshape(1, 2))
    core_mask = ref.is_core_mask(all_rows)
    assert float(f_all[core_mask].abs().max().item()) == 0.0
    # HF on core rows is generally nonzero even though F vanishes on core!
    hf_core = apply_operator(H, q_fam, ref.core_rows, log_scale=ell.reshape(1, 2), method="exact")
    assert float(hf_core.abs().max().item()) > 1e-6

    # Node tangent preservation: a linear amplitude model with an exact zero retains nonzero grad.
    class _ZeroNodeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float64))

        def amplitude(self, x, log_scale=0.0):
            return self.w * (x[:, 0].to(torch.float64) + 1.0)

    m_node = _ZeroNodeModel()
    lay = RealParameterLayout(m_node)
    ext_rows = all_rows[~core_mask][:4]
    x_pre, _, _, _ = build_nwo_preconditioned_design_and_target(
        m_node,
        ext_rows,
        torch.ones(4, dtype=torch.float64),
        torch.ones(4, dtype=torch.bool),
        0.0,
        lay,
        metric_col=torch.ones(4, dtype=torch.float64),
        pullback_col=torch.ones(4, dtype=torch.float64),
        deduplicate_centers=False,
    )
    assert float(x_pre.abs().max().item()) > 0.5


def test_p3_split_columns_rank_guard_and_ritz_inclusion() -> None:
    """2. Split columns, protected rank guard (F=0 & F=Z0*M), and Ritz inclusion (real & complex)."""
    for is_complex in (False, True):
        rng = np.random.default_rng(2026 + int(is_complex))
        p, q, m = 12, 20, 3

        def _rand(r, c):
            a = rng.normal(size=(r, c))
            return (a + 1j * rng.normal(size=(r, c))) / np.sqrt(2.0) if is_complex else a

        def _herm_mat(eigs):
            u, _ = np.linalg.qr(_rand(len(eigs), len(eigs)))
            return (u * eigs) @ u.conj().T

        A = _herm_mat(np.r_[[-0.6, -0.45, -0.3], np.linspace(0.2, 1.5, p - m)])
        C = _herm_mat(np.linspace(0.5, 3.0, q))
        B = 0.25 * _rand(q, p) / np.sqrt(q)
        H_mat = np.block([[A, B.conj().T], [B, C]])
        eps, u_all = eigh(A)
        z0 = -B @ u_all[:, :m] / (np.diag(C).real[:, None] - (eps[:m] - 0.5))
        f = _rand(q, m) * 0.2

        V = block_diag(np.eye(p, dtype=H_mat.dtype), np.hstack((z0, f)))
        S = V.conj().T @ V
        K = V.conj().T @ H_mat @ V

        # Duplicate F = Z0 @ M must drop F and retain Z0 completely.
        f_dup = z0 @ _rand(m, m) + 1e-14 * _rand(q, m)
        s_dup = np.hstack((z0, f_dup)).conj().T @ np.hstack((z0, f_dup))
        r_dup, info_dup = build_protected_external_transform(s_dup, m=m)
        assert info_dup["r_z0"] == m and info_dup["r_f"] == 0 and r_dup.shape == (2 * m, m)

        # F = 0 must also retain Z0 completely.
        s_zero = np.hstack((z0, np.zeros_like(f))).conj().T @ np.hstack((z0, np.zeros_like(f)))
        _, info_zero = build_protected_external_transform(s_zero, m=m)
        assert info_zero["r_z0"] == m and info_zero["r_f"] == 0

        # Ritz variational inclusion across modes.
        e_by_mode = {}
        for mode in ("anchor", "rigid", "full", "preliminary", "sds"):
            bm = build_sds_basis_map(S, K, eps, u_all, m=m, mode=mode)
            assert bm.status == "ok" and bm.L is not None
            sp = 0.5 * (bm.L.conj().T @ S @ bm.L + (bm.L.conj().T @ S @ bm.L).conj().T)
            kp = 0.5 * (bm.L.conj().T @ K @ bm.L + (bm.L.conj().T @ K @ bm.L).conj().T)
            ev, _ = eigh(kp, sp)
            e_by_mode[mode] = ev[:m]

        for parent in ("anchor", "rigid", "sds", "preliminary"):
            assert np.all(e_by_mode["full"] <= e_by_mode[parent] + 1e-10)
        assert np.all(e_by_mode["sds"] <= e_by_mode["preliminary"] + 1e-10)


def test_p3_sds_exact_backsub_one_shot_and_unsafe_gap_rejection() -> None:
    """3. Exact internal back-sub, one-shot SDS, unsafe gap rejection, and P-residual split."""
    for is_complex in (False, True):
        rng = np.random.default_rng(7700 + int(is_complex))
        p, q, m = 14, 24, 3

        def _rand(r, c):
            a = rng.normal(size=(r, c))
            return (a + 1j * rng.normal(size=(r, c))) / np.sqrt(2.0) if is_complex else a

        def _herm(eigs):
            u, _ = np.linalg.qr(_rand(len(eigs), len(eigs)))
            return (u * eigs) @ u.conj().T

        A = _herm(np.r_[[-0.5, -0.4, -0.28], np.linspace(0.25, 1.8, p - m)])
        C = _herm(np.linspace(0.6, 3.2, q))
        B = 0.25 * _rand(q, p) / np.sqrt(q)
        H_mat = np.block([[A, B.conj().T], [B, C]])
        eps, u_all = eigh(A)
        z0 = -B @ u_all[:, :m] / (np.diag(C).real[:, None] - (eps[:m] - 0.4))
        f = _rand(q, m) * 0.15
        V = block_diag(np.eye(p, dtype=H_mat.dtype), np.hstack((z0, f)))
        S = V.conj().T @ V
        K = V.conj().T @ H_mat @ V

        bm_sds = build_sds_basis_map(S, K, eps, u_all, m=m, mode="sds")
        assert bm_sds.status == "ok" and bm_sds.L is not None and bm_sds.r_sec == m
        L = bm_sds.L
        ev_sds, vec_sds = eigh(
            0.5 * (L.conj().T @ K @ L + (L.conj().T @ K @ L).conj().T),
            0.5 * (L.conj().T @ S @ L + (L.conj().T @ S @ L).conj().T),
        )
        c_raw = L @ vec_sds[:, :m]
        e_sds = ev_sds[:m]
        u_sds = c_raw[:p, :]
        d_sds = c_raw[p:, :]
        # Exact P-residual decomposition identity: total_P^2 = primary^2 + Theta^2 + omitted^2.
        q_theta = u_all[:, m:].conj().T @ L[:p, m + bm_sds.r_ext :]
        b_dag_y = K[:p, p:] @ d_sds
        dec = decompose_p_residual(A, b_dag_y, u_sds, e_sds, A_evecs=u_all, m=m, Q_theta=q_theta)
        # By Ritz orthogonality, primary_Phi and secondary_Theta components vanish!
        assert max(dec["primary_Phi_mEh"]) < 1e-8
        assert max(dec["secondary_Theta_mEh"]) < 1e-8
        np.testing.assert_allclose(dec["total_P_mEh"], dec["omitted_Ps_mEh"], atol=1e-7)

        # Unsafe secondary gap rejection (intruder state below preliminary energy).
        eps_bad = eps.copy()
        eps_bad[m] = eps[0] - 0.5
        bm_bad = build_sds_basis_map(S, K, eps_bad, u_all, m=m, mode="sds")
        assert bm_bad.status == "sds_unresolved" and bm_bad.L is None


def test_p3_anchor_galerkin_unit_finite_diff_shift_and_neg_curv() -> None:
    """4. Anchor Galerkin orthogonality, finite-difference slope, shift identity, neg-curv reject."""
    for is_complex in (False, True):
        rng = np.random.default_rng(9100 + int(is_complex))
        p, q, m = 8, 18, 2

        def _rand(r, c):
            a = rng.normal(size=(r, c))
            return (a + 1j * rng.normal(size=(r, c))) / np.sqrt(2.0) if is_complex else a

        u_c, _ = np.linalg.qr(_rand(q, q))
        C = (u_c * np.linspace(0.6, 2.5, q)) @ u_c.conj().T
        B = 0.2 * _rand(q, p)
        U = np.eye(p, m, dtype=C.dtype)
        sigma = np.array([-0.2, -0.1])
        z0 = -B @ U / (np.diag(C).real[:, None] - sigma[None, :])
        s_zz = z0.conj().T @ z0
        k_zz = z0.conj().T @ C @ z0
        z0_b = z0.conj().T @ B

        a_mat, diag = solve_anchor_galerkin(s_zz, k_zz, z0_b, U, sigma)
        assert a_mat is not None and diag["status"] == "ok"
        for i in range(m):
            L_i = C - sigma[i] * np.eye(q)
            g0_i = B @ U[:, i] + L_i @ (z0 @ a_mat[:, i])
            assert np.linalg.norm(z0.conj().T @ g0_i) < 1e-11
            # Finite-difference directional derivative check.
            y0 = z0 @ a_mat[:, i]
            d = -g0_i / np.linalg.norm(g0_i)
            t = 1e-5

            def obj(y):
                return float((0.5 * np.vdot(y, L_i @ y) + np.vdot(y, B @ U[:, i])).real)

            slope = (obj(y0 + t * d) - obj(y0 - t * d)) / (2.0 * t)
            assert abs(slope + np.linalg.norm(g0_i)) < 1e-9

        # Negative curvature rejection (sigma above C spectrum).
        a_bad, diag_bad = solve_anchor_galerkin(s_zz, k_zz, z0_b, U, np.array([1.5, 1.8]))
        assert a_bad is None and diag_bad["status"] == "unresolved"
        curv = check_projected_curvature(s_zz, k_zz, np.array([1.5, 1.8]))
        assert not curv["positive"]


def test_p3_stratified_weights_dedup_primal_dual_minsr_and_tangent_cap() -> None:
    """5. Stratified weights, center dedup, primal/dual MinSR, and unpreconditioned tangent cap."""
    H, spec, ref, anc, blk0, fam = _tiny_h4_system()
    pol = ExcitationRankMeasure(
        rhf_row=spec.rhf_row,
        n_outer=32,
        core_rows=ref.core_rows,
        include_core=True,
        rank_start=0,
        zero_core_in_random_ranks=True,
        uniform_floor=0.2,
    )
    bat, meta = pol.draw_with_metadata(H.space, 42, device="cpu")
    w = (-bat.log_measure).exp()
    assert torch.isfinite(w).all() and float(w.min().item()) >= 0.0
    assert int(meta["n_core"]) == ref.n_core_rows

    # Center dedup must yield identical X^T X and X^T t_pre, and primal == dual MinSR.
    x = bat.configurations
    outside = ~ref.is_core_mask(x)
    dbar = pattern_mean_diagonal(H, x)
    diag_pre = (dbar[:, None] - blk0.sigma[None, :]).clamp(min=0.1)
    res = torch.randn((len(x), 2), dtype=torch.float64)
    metric, pullback = nwo_block_jacobi_metric_and_pullback(res, diag_pre, None)
    lay = RealParameterLayout(fam.states[0])
    x_raw, t_raw, sm_raw, _ = build_nwo_preconditioned_design_and_target(
        fam.states[0],
        x,
        w,
        outside,
        0.0,
        lay,
        metric_col=metric[:, 0],
        pullback_col=pullback[:, 0],
        space=H.space,
        deduplicate_centers=False,
    )
    x_ded, t_ded, sm_ded, _ = build_nwo_preconditioned_design_and_target(
        fam.states[0],
        x,
        w,
        outside,
        0.0,
        lay,
        metric_col=metric[:, 0],
        pullback_col=pullback[:, 0],
        space=H.space,
        deduplicate_centers=True,
    )
    torch.testing.assert_close(x_raw.T @ x_raw, x_ded.T @ x_ded, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(x_raw.T @ t_raw, x_ded.T @ t_ded, atol=1e-10, rtol=1e-10)

    # Primal vs dual MinSR equality & physical tangent norm identity.
    lam = 1e-2
    d_dual = x_ded.T @ torch.linalg.solve(
        x_ded @ x_ded.T + lam * torch.eye(len(x_ded), dtype=torch.float64), t_ded
    )
    d_primal = torch.linalg.solve(
        x_ded.T @ x_ded + lam * torch.eye(lay.n_parameters, dtype=torch.float64), x_ded.T @ t_ded
    )
    torch.testing.assert_close(d_dual, d_primal, atol=1e-10, rtol=1e-10)
    t_vec = unpreconditioned_tangent_change(x_ded, d_dual, sm_ded, is_complex=False)
    t_norm = torch.linalg.vector_norm(t_vec)
    expected_norm = torch.linalg.vector_norm((x_ded @ d_dual) / sm_ded)
    torch.testing.assert_close(t_norm, expected_norm, atol=1e-12, rtol=1e-12)


def test_p3_semistochastic_action_dual_replica_and_negative_signed_r2() -> None:
    """6. Semistochastic action vs direct, dual-replica unbiasedness, and signed negative r^2."""
    H, _, ref, _, _, fam = _tiny_h4_system()
    q_fam = QProjectedFamily(fam, ref)
    x = ref.space.index.unrank(torch.arange(min(12, ref.space.index.dimension), dtype=torch.int64))
    ell = torch.zeros((1, 2), dtype=torch.float64)
    hf_exact = apply_operator(H, q_fam, x, log_scale=ell, method="exact")

    g1 = torch.Generator().manual_seed(101)
    g2 = torch.Generator().manual_seed(202)
    acc = torch.zeros_like(hf_exact)
    n_rep = 24
    for _ in range(n_rep):
        h1, h2 = apply_operator_pair(
            H,
            q_fam,
            x,
            log_scale=ell,
            method="semistochastic",
            threshold=0.05,
            n_draws=32,
            generator=g1,
            generator2=g2,
        )
        acc += 0.5 * (h1 + h2)
    assert float((acc / n_rep - hf_exact).abs().max().item()) < 0.15

    # Negative signed r^2 must be preserved as None in point_mEh (never clamped to 0).
    rng = np.random.default_rng(555)
    d = rng.uniform(0.8, 1.2, size=(16, 2))
    n_neg = rng.normal(0.0, 0.002, size=(16, 2)) - 5e-4
    scr = compute_c_screen(n_neg, d, looks=1, alpha=0.05, threshold_mEh=10.0)
    if scr["status"] == "estimated":
        assert any(v < 0.0 for v in scr["signed_r2_Eh2"])
        assert any(v is None for v in scr["point_mEh"])


def test_p3_a1_a2_holdout_u_tracking_and_atomic_refresh_rollback() -> None:
    """7. Holdout S_v overlap, U tracking alignment, and atomic refresh rollback."""
    rng = np.random.default_rng(4242)
    d_dim, m = 10, 3
    a_tmp = rng.normal(size=(d_dim, d_dim))
    s_v = a_tmp.T @ a_tmp + np.eye(d_dim)
    c1 = rng.normal(size=(d_dim, m))
    rot, _ = np.linalg.qr(rng.normal(size=(m, m)))
    assert abs(subspace_overlap_cos2(c1, c1 @ rot, s_v) - 1.0) < 1e-11

    # U tracking recovers permutation and sign flips.
    u_old, _ = np.linalg.qr(rng.normal(size=(8, m)))
    perm_true = np.array([2, 0, 1])
    signs_true = np.array([-1.0, 1.0, -1.0])
    u_new = u_old[:, perm_true] * signs_true[None, :]
    e_new = np.array([-1.0, -2.0, -3.0])[perm_true]
    _, _, u_al, e_al, min_ov, ok = track_roots_by_u(u_old, u_new, e_new)
    assert ok and min_ov > 0.999999
    np.testing.assert_allclose(u_al, u_old, atol=1e-12)
    np.testing.assert_allclose(e_al, [-1.0, -2.0, -3.0], atol=1e-12)

    # Atomic refresh rollback when refresh fails (e.g. impossible shift).
    H, spec, ref, anc, blk0, fam = _tiny_h4_system()
    kzz = estimate_anchor_kzz(H, spec, ref, anc, n_groups=2, n_outer=16, device="cpu")
    ell, _, _ = compute_phase3_pilot_scales(spec, ref, anc, fam, seed=11, n_outer_pilot=16)
    tr = Phase3NWOTrainer(
        spec,
        H,
        ref,
        anc,
        blk0,
        fam,
        ell,
        arm="sds",
        seed=11,
        anchor_kzz=kzz,
        action_method="exact",
        train_outer=16,
        check_period=0,
        refresh_period=1,
        refresh_groups=2,
        refresh_outer=16,
        secondary_min_gap=1e6,  # force SDS secondary gap rejection!
    )
    old_digest = tr.block.digest
    tr.step()
    rf = tr.maybe_refresh(total_attempts=5)
    assert rf["triggered"] and not rf["accepted"]
    assert tr.block.digest == old_digest and tr.refresh_version == 0


def test_p3_segmented_vs_continuous_resume_nwo_and_nes(tmp_path: Path) -> None:
    """8. Exact segmented vs continuous equivalence for Phase3NWOTrainer and Phase3NESRunner."""
    H, spec, ref, anc, blk0, fam1 = _tiny_h4_system()
    _, _, _, _, _, fam2 = _tiny_h4_system()
    kzz = estimate_anchor_kzz(H, spec, ref, anc, n_groups=2, n_outer=16, device="cpu")
    ell, _, _ = compute_phase3_pilot_scales(spec, ref, anc, fam1, seed=11, n_outer_pilot=16)

    def _mk_nwo(f_mod):
        return Phase3NWOTrainer(
            spec,
            H,
            ref,
            anc,
            blk0,
            f_mod,
            ell,
            arm="sds",
            seed=11,
            anchor_kzz=kzz,
            action_method="semistochastic",
            threshold=0.05,
            train_weak_draws=16,
            train_outer=16,
            check_period=2,
            check_groups=2,
            check_outer=12,
            refresh_period=3,
            refresh_groups=2,
            refresh_outer=16,
        )

    t_cont = _mk_nwo(fam1)
    s_cont = run_nwo_segment(
        t_cont,
        out_dir=tmp_path / "nwo_cont",
        total_attempts=6,
        save_attempts=(0, 3, 6),
        width=8,
        sets=1,
    )
    t_seg = _mk_nwo(fam2)
    run_nwo_segment(
        t_seg,
        out_dir=tmp_path / "nwo_seg",
        total_attempts=6,
        save_attempts=(0, 3, 6),
        width=8,
        sets=1,
        max_segment_attempts=3,
    )
    t_seg2 = _mk_nwo(_tiny_h4_system()[5])
    s_seg = run_nwo_segment(
        t_seg2,
        out_dir=tmp_path / "nwo_seg",
        total_attempts=6,
        save_attempts=(0, 3, 6),
        width=8,
        sets=1,
    )
    assert s_cont["attempt"] == s_seg["attempt"] == 6
    assert s_cont["accepted_steps"] == s_seg["accepted_steps"]
    assert s_cont["model_digest"] == s_seg["model_digest"]

    # NES segmented resume smoke check (ensures attempts/accepts match & no implicit cutoff).
    nes1 = Phase3NESRunner(
        spec,
        H,
        seed=11,
        width=8,
        sets=1,
        n_tuples=8,
        n_chains=4,
        sweep_size=2,
        n_discard=2,
        action_method="exact",
    )
    r1 = run_nes_segment(
        nes1,
        out_dir=tmp_path / "nes_seg",
        total_attempts=4,
        save_attempts=(0, 4),
        max_segment_attempts=2,
    )
    assert r1["attempt"] == 2 and not r1["complete"]
    nes2 = Phase3NESRunner(
        spec,
        H,
        seed=11,
        width=8,
        sets=1,
        n_tuples=8,
        n_chains=4,
        sweep_size=2,
        n_discard=2,
        action_method="exact",
    )
    r2 = run_nes_segment(nes2, out_dir=tmp_path / "nes_seg", total_attempts=4, save_attempts=(0, 4))
    assert r2["attempt"] == 4 and r2["complete"] and r2["accepted_steps"] == 4


def test_p3_lock_validation_tamper_rejection_and_split_audit_e2e(tmp_path: Path) -> None:
    """9. Lock creation/tamper rejection, split A/B/C audit, and paired bootstrap."""
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({"case_id": "Fe20"}), encoding="utf-8")
    cfg = {
        "schema": "nwo-phase3-design-v1",
        "status": "proposed",
        "design": {
            "arms": ["sds", "full", "nes"],
            "paired_seeds": [731, 743, 757],
            "tuning_seeds": [411, 423],
            "diagnostic_seeds": [11, 23, 37],
            "reserved_legacy": list(range(601, 611)),
            "primary_attempt": 4000,
        },
        "audit": {"outer_per_group": 2048, "groups": {"B": 16, "C": 32}},
    }
    lock_p = tmp_path / "lock.json"
    lk = build_production_lock(
        lock_id="test_lock",
        resolved_config=cfg,
        input_manifest_path=manifest_p,
        pilot_report={"ok": True},
        calibration_report=None,
        dmrg_protocol={"status": "ok"},
        repo_root=Path.cwd(),
        out_path=lock_p,
    )
    validate_lock(lk, input_manifest_path=manifest_p)
    # Tampering with config must fail validation!
    tampered = json.loads(lock_p.read_text(encoding="utf-8"))
    tampered["resolved_config"]["design"]["primary_attempt"] = 100
    with pytest.raises(ValueError, match="resolved_config_sha256 mismatch"):
        validate_lock(tampered, input_manifest_path=manifest_p)

    # End-to-end split audit on TinyH4 + constant shift invariance.
    H, spec, ref, anc, _, fam = _tiny_h4_system()
    all_rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension, dtype=torch.int64))
    exact_bat = MeasureBatch(
        all_rows,
        torch.zeros(len(all_rows), dtype=torch.float64),
        guide_identity="exact",
        n_draws_local=len(all_rows),
        n_draws_global=len(all_rows),
    )
    q_fam = QProjectedFamily(fam, ref)
    ell = torch.zeros(2, dtype=torch.float64)
    v0, w0, y0, _, _ = eval_split_panel_vy(
        H, ref, q_fam, ell, exact_bat, anchor=anc, action_method="exact", energy_shift=0.0
    )
    v1, _, y1, _, _ = eval_split_panel_vy(
        H, ref, q_fam, ell, exact_bat, anchor=anc, action_method="exact", energy_shift=-1.5
    )
    torch.testing.assert_close(y1, y0 + 1.5 * v0, atol=1e-12, rtol=1e-12)

    aud = audit_nwo_split_abc(
        H,
        reference=ref,
        anchor=anc,
        states=fam,
        log_scales=ell,
        n_roots=2,
        panels_m=[exact_bat, exact_bat],
        panels_m_repeat=[exact_bat, exact_bat],
        panels_a1=[exact_bat, exact_bat],
        panels_a1_repeat=[exact_bat, exact_bat],
        panels_a2=[exact_bat, exact_bat, exact_bat, exact_bat],
        panels_b=[exact_bat, exact_bat, exact_bat, exact_bat],
        panels_c=[exact_bat, exact_bat, exact_bat, exact_bat],
        primary_mode="sds",
        action_method="exact",
        holdout_a2_groups=2,
        n_guard=1,
    )
    assert aud["status"] == "ok"
    assert aud["modes"]["full"]["status"] == "ok"
    assert aud["modes"]["sds"]["status"] == "ok"

    # Paired bootstrap check.
    na = np.tile(np.array([-1.0, -0.5, -0.2]), (8, 1)) + np.random.default_rng(1).normal(
        0, 1e-4, (8, 3)
    )
    nb = np.tile(np.array([-1.0, -0.51, -0.21]), (8, 1)) + np.random.default_rng(2).normal(
        0, 1e-4, (8, 3)
    )
    da = np.ones((8, 3))
    boot = paired_gap_bootstrap(na, da, nb, da, np.array([-1.0, -0.51, -0.21]), n_replicates=500)
    assert boot["status"] == "ok" and boot["point_diff_A_minus_B_mEh"] > 5.0
