"""CPU regressions for the development-only physical corrections and replay."""

import numpy as np
import pytest
import torch

from tests.vmc.test_nwo_phase3 import _tiny_h4_system
from tools.validation.nwo_phase3.prepare import estimate_anchor_kzz
from tools.validation.nwo_phase3.runner import Phase3NWOTrainer, compute_phase3_pilot_scales
from tools.validation.nwo_phase3_repair.correct import Correction, rayleigh, trace_force
from tools.validation.nwo_phase3_repair.diagnose import diagnose_refresh
from tools.validation.nwo_phase3_repair.pooling import self_check
from tools.validation.nwo_phase3_repair.replay import demo


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_pullback_orthogonal_invariance_and_rank_deficient_w(dtype):
    gen = torch.Generator().manual_seed(1003)

    def a(i, j):
        return torch.randn(i, j, dtype=dtype, generator=gen)

    h = a(19, 19)
    h = (h + h.mH) / 2
    z, f, w = a(19, 3), a(19, 3), a(3, 3)
    w[2] = 0

    def evaluate(f):
        x = z + f @ w
        return rayleigh(x.mH @ x, x.mH @ h @ x)[0]

    x = z + f @ w
    force, influence, tr, _ = trace_force(x, h @ x, x.mH @ x, x.mH @ h @ x, w)
    assert float(influence[2]) == 0
    assert float(force[:, 2].norm()) == 0
    d = a(19, 3)
    eps = 1e-5
    fd = (evaluate(f + eps * d) - evaluate(f - eps * d)) / (2 * eps)
    torch.testing.assert_close(fd, (d.conj() * force).sum().real, rtol=1e-7, atol=1e-8)
    r = a(3, 3) + 3 * torch.eye(3, dtype=dtype)
    y = x @ r
    grad2, _, tr2, _ = trace_force(y, h @ y, y.mH @ y, y.mH @ h @ y, w @ r)
    torch.testing.assert_close(force, grad2)
    torch.testing.assert_close(tr, tr2)


def test_singular_state_gram_rejected():
    with pytest.raises(ValueError, match="unresolved"):
        rayleigh(torch.ones((2, 2), dtype=torch.float64), torch.eye(2, dtype=torch.float64))


def test_joint_readout_same_span():
    for case in demo()["cases"]:
        assert case["original"]["A2_fit"]["max_offdiag_abs"] > 0.95
        np.testing.assert_allclose(case["joint_three"]["B"]["gaps_mEh"], [60.0, 62.0])


def test_node_safe_conditional_weights():
    for result in self_check().values():
        assert result["max_moment_error"] < 1e-13
        assert result["lost_residual_without_node_support"] > 0


def test_positive_external_block_with_negative_row_witness():
    c = np.array([[1.0, -0.8], [-0.8, 1.0]])
    v = np.array([1.0, 2.0])
    h = c + 0.30 * np.eye(2)
    assert np.linalg.eigvalsh(h)[0] > 0.49
    assert (h @ v)[0] / v[0] == pytest.approx(-0.30)
    assert v @ h @ v / (v @ v) == pytest.approx(0.66)


def test_shifted_correction_with_both_stable_and_unstable_modes():
    a = np.array([0.5, -0.05])
    s = 0.3
    b = np.array([0.1, -0.07])
    y0 = np.array([-0.1, 0.2])
    ynew = y0 - (a * y0 + b) / (a + s)
    optimum = -b / a
    np.testing.assert_allclose((a + s) * ynew, -b + s * y0)
    ratio = (ynew - optimum) / (y0 - optimum)
    np.testing.assert_allclose(ratio, s / (s + a))
    assert ratio[0] < 1 < ratio[1]


def test_tiny_h4_legacy_capture_and_semistochastic_correction():
    H, spec, ref, anc, blk, fam = _tiny_h4_system()
    kzz = estimate_anchor_kzz(H, spec, ref, anc, n_groups=2, n_outer=16, device="cpu")
    ell, _, _ = compute_phase3_pilot_scales(spec, ref, anc, fam, seed=11, n_outer_pilot=16)
    t = Phase3NWOTrainer(
        spec,
        H,
        ref,
        anc,
        blk,
        fam,
        ell,
        arm="sds",
        seed=11,
        anchor_kzz=kzz,
        action_method="semistochastic",
        train_weak_draws=16,
        threshold=0.05,
        train_outer=16,
        check_period=0,
        refresh_period=1,
        refresh_groups=4,
        refresh_outer=64,
    )
    with pytest.raises(ValueError, match="PRE-refresh"):
        diagnose_refresh(t, total_attempts=4)
    t.step()
    result, raw = diagnose_refresh(t, total_attempts=4, groups=3, outer=64, weak_draws=16)
    assert result["replay"]["triggered"] and raw["K_V"].shape[0] == 3
    p = Correction(t, groups=4, outer=96, pool=3)
    fit = p.fit(0)
    assert len(fit["W_singular_values"]) == spec.n_roots
    before = t._snapshot_params()
    step = p.step(1)
    if not step["accepted"]:
        for x, y in zip(before, t._snapshot_params(), strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    else:
        assert step["paired_trial_delta_mEh"][-1] < 0
    assert p.work["jacobian_rows"] > 0 and np.isfinite(p.measure(2, "check-final")["trace_Eh"])


def test_anchor_orthogonal_moment_control_and_gate():
    from tools.validation.nwo_phase3_repair.blocks import independent_projection, replace

    rng = np.random.default_rng(120)
    z = rng.normal(size=(15, 2))
    f = z * 0.2 + rng.normal(size=(15, 2))
    s = np.column_stack([z, f]).T @ np.column_stack([z, f])
    ss = np.array([s] * 6)
    control = {
        "A": np.zeros((0, 0)),
        "K_TD": np.zeros((0, 4)),
        "S_ZZ": s[:2, :2],
        "S_ZF": s[:2, 2:],
        "K_ZZ": 2 * s[:2, :2],
    }
    sm, km = replace(ss, 2 * ss, control, -116.5, "orthogonal")
    np.testing.assert_allclose(sm, ss, atol=1e-12)
    np.testing.assert_allclose(km, 2 * ss, atol=1e-10)
    est = independent_projection(sm, km, 0, 1.9, [0.0, 0.3])
    np.testing.assert_allclose(est["candidate_margins_Eh"], [0.1, 0.4], atol=1e-10)
    bad = ss.copy()
    bad[:, 2:, 2:] = 0.0
    bad[:, :2, 2:] = 0.0
    bad[:, 2:, :2] = 0.0
    assert independent_projection(bad, km, 0, 1.9, [0.3])["status"] == "unresolved_gram"
    for d in (bad, ss):
        a, _ = replace(d, 2 * d, control, -116.5, "orthogonal")
        assert np.linalg.eigvalsh(a).min() > -1e-12


def test_compensated_source_pullback_and_anchor_orthogonal_control():
    from nqs_torch.estimator._nwo_sds import apply_anchor_orthogonal_control
    from nqs_torch.gradient._nwo import compensated_source_pullback
    from tools.validation.nwo_phase3_repair.compensated import CompensatedSourceCorrection

    # 1. Finite-difference verification of Plan 3.1 compensated-source pullback (real & complex).
    for dtype in (torch.float64, torch.complex128):
        gen = torch.Generator().manual_seed(2026)

        def rand(i, j):
            return torch.randn(i, j, dtype=dtype, generator=gen)

        n_rows, m = 13, 3
        c_op = rand(n_rows, n_rows)
        c_op = 0.5 * (c_op + c_op.mH)
        outside = torch.ones(n_rows, dtype=torch.bool)
        outside[:2] = False
        q_mask = outside.to(dtype)[:, None]
        c_q = q_mask * c_op * q_mask.T

        bu = q_mask * rand(n_rows, m)
        z0 = q_mask * rand(n_rows, m)
        az = rand(m, m)
        f0 = q_mask * rand(n_rows, m)
        f_th = q_mask * rand(n_rows, m)
        w_mix = rand(m, m)
        w_mix[2] = 0.0  # rank-deficient W: never invert W
        energies = torch.tensor([-2.5, -1.9, -1.7], dtype=torch.float64)
        shifts = torch.tensor([0.6, 0.6, 0.6], dtype=torch.float64)

        y_frozen = z0 @ az + f0 @ w_mix

        def functional(f_mat):
            y = q_mask * (z0 @ az + f_mat @ w_mix)
            hy = c_q @ y
            quad = 0.5 * (y.conj() * (hy - y * energies.to(dtype))).sum().real
            src = (y.conj() * bu).sum().real
            prox = 0.5 * ((y - y_frozen).abs().square() * shifts.to(torch.float64)).sum()
            return quad + src + prox

        y_th = z0 @ az + f_th @ w_mix
        g_f, d_th = compensated_source_pullback(
            bu, y_th, c_q @ y_th, y_frozen, energies, shifts, w_mix, outside_mask=outside
        )
        assert float(g_f[:, 2].norm()) == 0.0
        assert float(d_th[~outside].norm()) == 0.0
        delta = q_mask * rand(n_rows, m)
        eps = 1e-6
        fd = (functional(f_th + eps * delta) - functional(f_th - eps * delta)) / (2.0 * eps)
        torch.testing.assert_close(fd, (delta.conj() * g_f).sum().real, rtol=1e-7, atol=1e-8)

        # At Y_theta == Y_frozen, shift term vanishes identically (matches s=0 physical residual).
        _, d_at_k = compensated_source_pullback(
            bu, y_frozen, c_q @ y_frozen, y_frozen, energies, shifts, w_mix, outside_mask=outside
        )
        _, d_s0 = compensated_source_pullback(
            bu,
            y_frozen,
            c_q @ y_frozen,
            y_frozen,
            energies,
            torch.zeros_like(shifts),
            w_mix,
            outside_mask=outside,
        )
        torch.testing.assert_close(d_at_k, d_s0, rtol=0.0, atol=1e-13)

    # 2. Native apply_anchor_orthogonal_control rank/condition diagnostics.
    rng = np.random.default_rng(77)
    z_np = rng.normal(size=(16, 2))
    f_np = 0.3 * z_np + rng.normal(size=(16, 2))
    s_blk = np.column_stack([z_np, f_np]).T @ np.column_stack([z_np, f_np])
    s_grp = np.stack([s_blk] * 4)
    s_out, k_out, diag = apply_anchor_orthogonal_control(
        s_grp,
        2.0 * s_grp,
        S_zz=s_blk[:2, :2],
        K_zz=2.0 * s_blk[:2, :2],
        S_zf=s_blk[:2, 2:],
        K_td=np.zeros((0, 4)),
        p=0,
        energy_center=-1.5,
    )
    assert diag["external_full_rank"] and diag["external_rank"] == 4
    np.testing.assert_allclose(s_out, s_grp, atol=1e-12)
    np.testing.assert_allclose(k_out, 2.0 * s_grp, atol=1e-10)

    # 3. End-to-end tiny-H4 CompensatedSourceCorrection with atomic rollback.
    H, spec, ref, anc, blk, fam = _tiny_h4_system()
    kzz = estimate_anchor_kzz(H, spec, ref, anc, n_groups=2, n_outer=16, device="cpu")
    ell, _, _ = compute_phase3_pilot_scales(spec, ref, anc, fam, seed=11, n_outer_pilot=16)
    tr = Phase3NWOTrainer(
        spec,
        H,
        ref,
        anc,
        blk,
        fam,
        ell,
        arm="sds",
        seed=11,
        anchor_kzz=kzz,
        action_method="semistochastic",
        train_weak_draws=16,
        threshold=0.05,
        train_outer=16,
        check_period=0,
        refresh_period=1,
        refresh_groups=4,
        refresh_outer=64,
    )
    comp = CompensatedSourceCorrection(tr, downshift=0.6, groups=4, outer=96, pool=3, lr=0.2)
    fit = comp.fit(0)
    assert len(fit["w_norm_fraction"]) == spec.n_roots
    before = tr._snapshot_params()
    rec = comp.step(1)
    if not rec["accepted"]:
        for x, y in zip(before, tr._snapshot_params(), strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert comp.work["jacobian_rows"] > 0 and np.isfinite(comp.measure(2, "check-end")["trace_Eh"])
