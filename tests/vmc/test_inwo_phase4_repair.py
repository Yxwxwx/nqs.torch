"""Focused Phase 4-Repair regression suite (<= 9 collected cases, Section 5 contract)."""

from __future__ import annotations

import pytest
import torch

from nqs_torch.estimator import (
    compute_cross_replica_residual,
    compute_residual_coupling,
    evaluate_paired_validation_groups,
    fit_frozen_projection,
    protect_and_orthonormalize,
    solve_inwo_variational_ritz,
)


def test_repair_real_complex_anchor_recovery_and_coupling_identity() -> None:
    """Verify exact anchor recovery when F=0 or F in span(B0), J = R0^H Xi = R0^H F, phase & cluster rotation."""
    for is_complex in (False, True):
        gen = torch.Generator().manual_seed(505 + int(is_complex))

        def rand(*shape: int) -> torch.Tensor:
            x = torch.randn(shape, generator=gen, dtype=torch.float64)
            if is_complex:
                x = torch.complex(x, torch.randn(shape, generator=gen, dtype=torch.float64))
            return x

        n, p, m = 40, 10, 3
        H_mat = rand(n, n)
        H_mat = 0.5 * (H_mat + H_mat.mH)
        B0 = rand(n, p)
        HB0 = H_mat @ B0
        r0 = solve_inwo_variational_ritz(B0, HB0, n_roots=m, n_protected=0)
        assert r0.status == "ok"
        X0 = B0 @ r0.coefficients
        HX0 = HB0 @ r0.coefficients
        R0 = HX0 - X0 * r0.energies[None, :]

        # Exact anchor Ritz satisfies B0^H R0 == 0, hence J = R0^H Xi == R0^H F!
        assert float((B0.mH @ R0).norm().item()) < 1e-10
        F_raw = rand(n, m)
        proj = fit_frozen_projection(B0, F_raw)
        Xi = F_raw - B0 @ proj.C_F
        c_xi = compute_residual_coupling(R0, Xi)
        c_raw = compute_residual_coupling(R0, F_raw)
        torch.testing.assert_close(c_xi.J, c_raw.J, rtol=1e-10, atol=1e-10)

        # Global scale invariance & unitary cluster rotation invariance of whitened singular values.
        c_scaled = compute_residual_coupling(R0, 7.3 * Xi)
        torch.testing.assert_close(
            c_xi.whitened_singular_values, c_scaled.whitened_singular_values, rtol=1e-10, atol=1e-10
        )
        u_rot, _ = torch.linalg.qr(rand(m, m))
        c_rot = compute_residual_coupling(R0, Xi @ u_rot)
        torch.testing.assert_close(
            c_xi.whitened_singular_values, c_rot.whitened_singular_values, rtol=1e-10, atol=1e-10
        )

        # Zero F and F strictly inside span(B0) yield exact zero coupling and exact B0 Ritz recovery.
        c_zero = compute_residual_coupling(R0, torch.zeros_like(Xi))
        assert c_zero.effective_rank == 0 and c_zero.excited_cluster_coupling == 0.0

        F_in_b0 = B0 @ rand(p, m)
        r_dep = solve_inwo_variational_ritz(
            torch.cat((B0, F_in_b0), dim=1),
            torch.cat((HB0, H_mat @ F_in_b0), dim=1),
            n_roots=m,
            n_protected=0,
        )
        assert r_dep.status == "ok" and r_dep.effective_rank == p
        torch.testing.assert_close(r_dep.energies, r0.energies, rtol=1e-10, atol=1e-10)


def test_repair_paired_validation_invariance_and_edge_cases() -> None:
    """Verify paired L/N/D is invariant to fake A energies, handles teacher==student, student==old, L~=0."""
    gen = torch.Generator().manual_seed(77)
    n_g, m = 4, 3
    old_g, teach_g, stu_g = [], [], []
    base_e_o = torch.tensor([-10.0, -9.0, -8.8], dtype=torch.float64)
    base_e_t = torch.tensor([-10.01, -9.05, -8.85], dtype=torch.float64)
    base_e_s = torch.tensor([-10.008, -9.04, -8.84], dtype=torch.float64)

    for _ in range(n_g):
        s_mat = torch.eye(m, dtype=torch.float64)
        noise = 0.001 * torch.randn(m, generator=gen, dtype=torch.float64)
        old_g.append((s_mat, torch.diag(base_e_o + noise)))
        teach_g.append((s_mat, torch.diag(base_e_t + noise)))
        stu_g.append((s_mat, torch.diag(base_e_s + noise)))

    # 1. Standard case: positive L, N, and D = N - 0.70 L > 0 (zero noise cancellation -> tiny SE).
    pv = evaluate_paired_validation_groups(old_g, teach_g, stu_g, keep_fraction=0.70)
    assert pv.status == "ok"
    assert abs(pv.L_trace_mEh - 110.0) < 1e-8
    assert abs(pv.N_trace_mEh - 88.0) < 1e-8
    assert abs(pv.D_trace_070_mEh - (88.0 - 0.70 * 110.0)) < 1e-8
    assert pv.L_trace_se_mEh < 1e-10  # identical shared noise cancels exactly in paired groups!

    # 2. teacher == student (Cycle-1 lossless fold): L == N exactly!
    pv_eq = evaluate_paired_validation_groups(old_g, teach_g, teach_g, keep_fraction=0.70)
    assert abs(pv_eq.L_trace_mEh - pv_eq.N_trace_mEh) < 1e-12
    assert abs(pv_eq.D_trace_070_mEh - 0.30 * pv_eq.L_trace_mEh) < 1e-12

    # 3. student == old: N == 0, gs_drift == 0!
    pv_old = evaluate_paired_validation_groups(old_g, teach_g, old_g, keep_fraction=0.70)
    assert abs(pv_old.N_trace_mEh) < 1e-12 and abs(pv_old.gs_drift_mEh) < 1e-12

    # 4. L ~= 0 (unresolved teacher): NEVER divides by L or raises ZeroDivisionError!
    pv_zero = evaluate_paired_validation_groups(old_g, old_g, old_g, keep_fraction=0.70)
    assert (
        pv_zero.status == "ok"
        and abs(pv_zero.L_trace_mEh) < 1e-12
        and abs(pv_zero.D_trace_070_mEh) < 1e-12
    )

    # 5. Rank-deficient Gram in a group is cleanly marked unresolved (never silently clamped).
    bad_g = [(torch.zeros((m, m), dtype=torch.float64), torch.zeros((m, m), dtype=torch.float64))]
    pv_bad = evaluate_paired_validation_groups(bad_g, bad_g, bad_g)
    assert pv_bad.status == "unresolved"


def test_repair_c_shared_replica_bias_vs_independent_replicas() -> None:
    """Verify independent two-replica C is unbiased while accidentally shared replicas are positively biased."""
    gen = torch.Generator().manual_seed(123)
    n_rows, m = 40, 3
    X = torch.randn(n_rows, m, generator=gen, dtype=torch.float64)
    E_B = torch.tensor([-5.0, -4.0, -3.5], dtype=torch.float64)
    # Exact eigenstate (true residual == 0), perturbed by zero-mean weak-edge noise eps!
    HX_exact = X * E_B[None, :]
    w = torch.ones(n_rows, dtype=torch.float64)
    eps1 = torch.randn(n_rows, m, generator=gen, dtype=torch.float64) * 0.5
    eps2 = torch.randn(n_rows, m, generator=gen, dtype=torch.float64) * 0.5

    # Independent replicas average to exact 0.0
    Xs, Has, Hbs, Ws = [], [], [], []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            Xs.append(X)
            Has.append(HX_exact + s1 * eps1)
            Hbs.append(HX_exact + s2 * eps2)
            Ws.append(w)
    c_indep = compute_cross_replica_residual(Xs, Has, Hbs, Ws, E_B)
    assert float(c_indep.signed_res2_Eh2.abs().max().item()) < 1e-12

    # Shared replica (buggy reuse of same noise) introduces large positive bias ||eps1||^2 / ||X||^2!
    c_shared = compute_cross_replica_residual(
        [X, X], [HX_exact + eps1, HX_exact - eps1], [HX_exact + eps1, HX_exact - eps1], [w, w], E_B
    )
    assert bool((c_shared.signed_res2_Eh2 > 0.1).all())


def test_repair_singular_column_protection_raises_on_protected_loss() -> None:
    """Verify protected columns cannot silently lose rank while optional singular columns are dropped."""
    B = torch.randn(20, 4, dtype=torch.float64)
    B[:, 1] = B[:, 0]  # rank loss in leading protected columns!
    with pytest.raises(ValueError, match="Protected columns lost rank"):
        protect_and_orthonormalize(B, n_protected=2)

    # Optional trailing duplicate column is dropped cleanly without disturbing protected span.
    B2 = torch.randn(20, 4, dtype=torch.float64)
    B2[:, 3] = B2[:, 0]
    res = protect_and_orthonormalize(B2, n_protected=2)
    assert res.rank == 3 and res.protected_residual < 1e-12
