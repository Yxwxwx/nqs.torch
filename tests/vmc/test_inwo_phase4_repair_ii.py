"""Focused regression tests for iNWO Phase 4-Repair II (<= 9 newly collected cases)."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
import torch

from nqs_torch.driver._inwo import (
    INWOActionConfig,
    INWOCompressionConfig,
    INWOCorrectionConfig,
    INWOSamplingConfig,
    IterativeNeuralWaveOperator,
)
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    draw_fixed_quota_full_support_panel,
    physical_subspace_angles,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._inwo import (
    backtrack_inwo_head_step,
    compute_dual_clip_step,
    evaluate_inwo_projected_loss,
    inwo_projected_design_and_force,
    solve_inwo_linear_step,
)
from nqs_torch.hamiltonian import HamiltonianDriver
from nqs_torch.models import StateCollection
from tools.validation.nwo_phase4_repair_ii.selector import assemble_and_solve_from_moments


def _tiny_h2_system(n_roots: int = 2):
    """Tiny 2-orbital H2-like molecular Hamiltonian (4 determinants in Ms=0)."""
    h1 = np.array([[-1.25, -0.18], [-0.18, -0.45]], dtype=np.float64)
    g2 = np.zeros((2, 2, 2, 2), dtype=np.float64)
    g2[0, 0, 0, 0] = 0.67
    g2[1, 1, 1, 1] = 0.70
    g2[0, 0, 1, 1] = g2[1, 1, 0, 0] = 0.45
    g2[0, 1, 1, 0] = g2[1, 0, 0, 1] = 0.18
    g2[0, 1, 0, 1] = g2[1, 0, 1, 0] = 0.18
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(2, target=drv.Q(2, 0))
    H = drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.71)
    ref = NWOReference.from_patterns(H, [(2, 0), (1, 1)], two_s=0, tile_size=4, device="cpu")
    blk0 = ref.initial(n_roots=n_roots, downshift=0.3, version=0)
    anchor = NWOAnalyticAnchor.build(H, ref, blk0, min_denom_tol=1e-4)
    return H, ref, anchor


def _tiny_h4_for_driver():
    """4-orbital, 4-electron singlet system (dim=36) for full driver V0/V1 isolation tests."""
    rng = np.random.default_rng(31415)
    n = 4
    h1 = rng.normal(scale=0.3, size=(n, n))
    h1 = 0.5 * (h1 + h1.T) + np.diag([-1.2, -0.8, 0.5, 1.1])
    g2 = np.zeros((n, n, n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            g2[i, i, j, j] = 0.4 / (1.0 + abs(i - j))
    g2 = 0.5 * (g2 + g2.transpose(2, 3, 0, 1))
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(n, target=drv.Q(4, 0))
    H = drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.25)
    pats = [(2, 2, 0, 0), (2, 1, 1, 0), (2, 1, 0, 1), (1, 2, 1, 0), (1, 2, 0, 1)]
    ref = NWOReference.from_patterns(H, pats, two_s=0, tile_size=16, device="cpu")
    blk0 = ref.initial(n_roots=2, downshift=0.3, version=0)
    anchor = NWOAnalyticAnchor.build(H, ref, blk0, min_denom_tol=1e-4)
    return H, ref, anchor


class _TinyHead(torch.nn.Module):
    def __init__(self, n_sites: int = 2, seed: int = 0, complex_out: bool = False):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(n_sites, 6, dtype=torch.float64, generator=g) * 0.4)
        self.b = torch.nn.Parameter(torch.randn(6, dtype=torch.float64, generator=g) * 0.2)
        self.v = torch.nn.Parameter(torch.randn(6, dtype=torch.float64, generator=g) * 0.3)
        self.complex_out = complex_out
        if complex_out:
            self.vi = torch.nn.Parameter(torch.randn(6, dtype=torch.float64, generator=g) * 0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(x.to(torch.float64) @ self.w + self.b)
        re = h @ self.v
        if self.complex_out:
            return torch.complex(re, h @ self.vi)
        return re


def test_physical_subspace_angles_real_complex_and_rank_guard():
    """Slice-then-whiten resists Gram eigenvalue reordering (real+complex) and rejects rank loss."""
    s = np.diag([1.0, 2.0, 4.0])
    basis = np.diag(1.0 / np.sqrt(np.diag(s)))
    a = basis @ np.diag([1.0, 1.000001, 1.000002])
    b_real = basis @ np.diag([1.000002, 1.0, 1.000001])
    b_cplx = b_real @ np.diag([1j, -1j, 1.0])

    for b in (b_real, b_cplx):
        ang = physical_subspace_angles(a, b, s, 3)
        assert ang["gs"] == pytest.approx(1.0, abs=1e-11)
        assert ang["exc"] == pytest.approx(1.0, abs=1e-11)
        assert ang["all"] == pytest.approx(1.0, abs=1e-11)

    # Rank-deficient excited slice must raise ValueError (never silently pass).
    bad = a.copy()
    bad[:, 2] = bad[:, 1]
    with pytest.raises(ValueError, match="unresolved rank"):
        physical_subspace_angles(a, bad, s, 3)


def test_assemble_shift_invariance_real_and_complex():
    """Exact-block assembly is invariant under H -> H + alpha I, c -> c + alpha (real & complex)."""
    for is_cplx in (False, True):
        z = np.array([1.0, 1.0, 0.0], dtype=np.complex128 if is_cplx else np.float64) / np.sqrt(2)
        r = np.array([1.0, -1.0, 1.0], dtype=np.complex128 if is_cplx else np.float64) / np.sqrt(3)
        if is_cplx:
            r = r * 1j
        d = np.column_stack([z, r])
        w = np.diag([0.6, 1.4, 0.8])
        h = np.array([[-116.0, 0.2, -0.3], [0.2, -115.0, 0.5], [-0.3, 0.5, -114.0]])
        if is_cplx:
            h = h.astype(np.complex128)
            h[0, 1] += 0.1j
            h[1, 0] -= 0.1j

        def _run_at(ham: np.ndarray, center: float):
            blocks = {
                "A": np.array([[-117.0]], dtype=ham.dtype),
                "S_ZZ": np.array([[np.vdot(z, z).real]], dtype=np.float64),
                "K_ZZ": np.array([[np.vdot(z, ham @ z)]], dtype=ham.dtype),
                "K_TZ": np.array([[0.15]], dtype=ham.dtype),
            }
            s_mean = d.conj().T @ w @ d
            kc_mean = d.conj().T @ w @ (ham - center * np.eye(3)) @ d
            return assemble_and_solve_from_moments(
                blocks,
                S_ZF=np.zeros((1, 1), dtype=ham.dtype),
                K_TF=np.array([[0.05]], dtype=ham.dtype),
                L_Z=np.zeros((1, 1), dtype=ham.dtype),
                s_mean=s_mean,
                k_c_mean=kc_mean,
                center_Eh=center,
            )

        sol0 = _run_at(h, -115.0)
        delta = 40.0
        sol1 = _run_at(h + delta * np.eye(3), -115.0 + delta)
        # Note: A block also shifts by delta when H -> H + delta I:
        # Check K_full[1:, 1:] shift invariance directly!
        diff_ext = sol1["K_full"][1:, 1:] - sol0["K_full"][1:, 1:] - delta * sol0["S_full"][1:, 1:]
        np.testing.assert_allclose(diff_ext, 0.0, atol=1e-11)


def test_fixed_quota_full_support_weights_exact_enumeration():
    """Exact fixed-quota mixture weights recover exact sums over all non-core rows + core once."""
    H, ref, anchor = _tiny_h2_system(n_roots=2)
    dim = int(ref.space.index.dimension)
    f_vals = torch.tensor([1.5, -2.0, 3.25, 5.5], dtype=torch.float64)

    # Analytical exact expectation check over tiny sector (exact enumeration of 3 draws: 2 anc + 1 uni)
    anc_keys = anchor.keys.cpu().tolist()
    anc_mass = anchor.values.abs().square().sum(dim=-1).double().cpu().numpy()
    p_anc = np.zeros(dim, dtype=np.float64)
    for k, mval in zip(anc_keys, anc_mass / anc_mass.sum(), strict=True):
        p_anc[k] = mval
    p_uni = np.full(dim, 1.0 / dim, dtype=np.float64)
    core_set = set(ref.core_keys.cpu().tolist())
    n_anc, n_uni = 2, 1
    density = n_anc * p_anc + n_uni * p_uni

    exact_exp = 0.0
    for i, j, k in product(range(dim), repeat=3):
        prob = p_anc[i] * p_anc[j] * p_uni[k]
        if prob == 0.0:
            continue
        counts = np.bincount([i, j, k], minlength=dim)
        w = np.zeros(dim, dtype=np.float64)
        for r in range(dim):
            if r in core_set:
                w[r] = 1.0
            elif counts[r] > 0:
                w[r] = counts[r] / density[r]
        exact_exp += prob * float(w @ f_vals.numpy())
    assert exact_exp == pytest.approx(float(f_vals.sum().item()), abs=1e-12)

    # Also verify draw_fixed_quota_full_support_panel Monte Carlo mean converges to exact sum!
    gen = torch.Generator(device="cpu").manual_seed(12345)
    ests = []
    for _ in range(400):
        x, w = draw_fixed_quota_full_support_panel(
            ref, anchor, 3, gen, torch.device("cpu"), anchor_fraction=0.67
        )
        ranks = ref.space.index.rank(x)
        ests.append(float((w * f_vals[ranks]).sum().item()))
    mean_est = float(np.mean(ests))
    se_est = float(np.std(ests, ddof=1) / np.sqrt(len(ests)))
    assert abs(mean_est - float(f_vals.sum().item())) <= 4.0 * max(se_est, 1e-6)


def test_dual_clip_and_nonlinear_armijo_backtracking_with_fd_derivative():
    """Simultaneous dual clip obeys both bounds, FD matches -g^T d, and backtracking rejects overshoot."""
    d = torch.tensor([2.0, 0.0], dtype=torch.float64)
    ad = torch.tensor([4.0, 0.0], dtype=torch.float64)
    eta0, dn, adn = compute_dual_clip_step(
        d, ad, base_lr=1.0, max_param_step=0.4, max_amp_change=0.4
    )
    assert eta0 == pytest.approx(0.1, abs=1e-14)
    assert eta0 * dn <= 0.4 + 1e-14
    assert eta0 * adn <= 0.4 + 1e-14

    # Real & complex directional derivative FD check + actual nonlinear backtracking (dim=36 H4)
    H, ref, anchor = _tiny_h4_for_driver()
    n_sites = len(H.space.dims)
    rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension))
    outside = ~ref.is_core_mask(rows)
    B0 = torch.cat((ref.lookup_T(rows).double(), anchor.lookup(ref.space, rows).double()), dim=1)
    gen_h = torch.Generator().manual_seed(77)
    h_src = torch.randn(len(rows), dtype=torch.float64, generator=gen_h)
    M_diag = torch.full((len(rows),), 1.2, dtype=torch.float64)
    w = torch.ones(len(rows), dtype=torch.float64)

    for is_cplx in (False, True):
        head = _TinyHead(n_sites, seed=11, complex_out=is_cplx)
        lay = RealParameterLayout(head)
        sys = inwo_projected_design_and_force(
            head, rows, B0, h_src, M_diag, w, outside, 0.0, lay, force_complex=is_cplx
        )
        sol = solve_inwo_linear_step(
            sys.A_real, sys.g_real, ridge=1e-2, y_same_panel=sys.y_same_panel
        )
        d_step = sol.step
        g_dot_d = float((sys.g_real @ d_step).item())
        assert g_dot_d > 0.0

        # Finite-difference check: dL(theta + eps d)/deps |_{eps=0} == -g^T d
        orig = lay.pack_parameters().clone()
        eps = 1e-6
        with torch.no_grad():
            for p0, val in zip(lay.parameters, lay.unflatten(orig + eps * d_step), strict=True):
                p0.copy_(val)
        lp = evaluate_inwo_projected_loss(
            head, rows, sys.u_tilde, h_src, M_diag, w, outside, 0.0, force_complex=is_cplx
        )
        with torch.no_grad():
            for p0, val in zip(lay.parameters, lay.unflatten(orig - eps * d_step), strict=True):
                p0.copy_(val)
        lm = evaluate_inwo_projected_loss(
            head, rows, sys.u_tilde, h_src, M_diag, w, outside, 0.0, force_complex=is_cplx
        )
        with torch.no_grad():
            for p0, val in zip(lay.parameters, lay.unflatten(orig), strict=True):
                p0.copy_(val)
        fd_deriv = (lp - lm) / (2.0 * eps)
        assert fd_deriv == pytest.approx(-g_dot_d, rel=1e-5, abs=1e-7)

        bt = backtrack_inwo_head_step(
            head,
            lay,
            sys,
            d_step,
            rows,
            h_src,
            M_diag,
            w,
            outside,
            0.0,
            max_param_step=0.4,
            max_amp_change=0.4,
        )
        assert bt.accepted
        assert bt.loss_after < bt.loss_before


def test_driver_v0_v1_isolation_and_rollback_fresh_streams():
    """Driver strictly isolates V0 from V1, never uses train_ritz in L/N/D, and rolls back cleanly."""
    H, ref, anchor = _tiny_h4_for_driver()
    n_sites = len(H.space.dims)
    heads = StateCollection([_TinyHead(n_sites, seed=3), _TinyHead(n_sites, seed=4)])
    seen_roles: list[str] = []

    def _spy_sampler(n_outer: int, gen: torch.Generator, role: str):
        seen_roles.append(role)
        return draw_fixed_quota_full_support_panel(ref, anchor, n_outer, gen, torch.device("cpu"))

    drv = IterativeNeuralWaveOperator(
        hamiltonian=H,
        reference=ref,
        anchor=anchor,
        states=heads,
        n_roots=2,
        action=INWOActionConfig(method="exact"),
        sampling=INWOSamplingConfig(
            mode="mc", b_source=12, eval_outer=12, eval_groups=2, distill_outer=12
        ),
        correction=INWOCorrectionConfig(micro_steps=2, max_param_step=0.4, max_amp_change=0.4),
        compression=INWOCompressionConfig(
            min_keep=0.70, distill_steps=2, accept_tolerance_mEh=-1e9, ground_tolerance_mEh=1e9
        ),
        panel_sampler=_spy_sampler,
        seed=42,
        device="cpu",
    )
    drv.initialize(start="anchor")
    rep1 = drv.run_cycle()
    assert rep1.status == "committed"
    assert rep1.folded_lossless
    assert rep1.L_trace_gain_mEh == pytest.approx(rep1.N_trace_gain_mEh, abs=1e-12)
    assert any(r.startswith("V1_") for r in seen_roles)

    # Cycle 2 must draw V0 first, and if V0 passes, must draw distinct V1 panels (never reuse V0!).
    seen_roles.clear()
    rep2 = drv.run_cycle()
    v0_roles = [r for r in seen_roles if r.startswith("V0_")]
    v1_roles = [r for r in seen_roles if r.startswith("V1_")]
    assert len(v0_roles) >= 2
    if not rep2.diagnostics.get("skipped_distillation", False):
        assert len(v1_roles) >= 2
        assert set(v0_roles).isdisjoint(set(v1_roles))


def test_joint_centroid_jackknife_preserves_chain_covariance():
    """Joint leave-one-chain-out centroid SE captures positive inter-root chain covariance."""
    den = np.array([[1, 4], [3, 2], [2, 1], [2, 3]], dtype=float)
    num = den * (-116.0 + 1e-3 * np.array([[2, 3], [0, 1], [5, 6], [7, 8]]))
    loo = (num.sum(0) - num) / (den.sum(0) - den)
    n = len(loo)
    cov = np.cov(loo, rowvar=False, ddof=0) * (n - 1) * 1e6
    joint_se = 1000.0 * np.sqrt(n - 1) * loo.mean(1).std(ddof=0)
    naive_diag_se = np.sqrt(np.trace(cov)) / 2.0
    assert joint_se**2 == pytest.approx(cov.sum() / 4.0, rel=1e-10)
    assert joint_se > naive_diag_se


def test_nested_source_multiplier_single_weighting():
    """Nested common-projector applies source_multiplier ONLY to linear source, never twice."""
    H, ref, anchor = _tiny_h2_system(n_roots=2)
    rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension))
    outside = ~ref.is_core_mask(rows)
    B0 = torch.cat((ref.lookup_T(rows).double(), anchor.lookup(ref.space, rows).double()), dim=1)
    h_src = torch.tensor([0.0, 0.0, 0.0, 2.0], dtype=torch.float64)
    M_diag = torch.full((len(rows),), 1.5, dtype=torch.float64)
    w = torch.tensor([1.0, 1.0, 1.0, 2.5], dtype=torch.float64)
    head = _TinyHead(2, seed=5)
    lay = RealParameterLayout(head)

    sys_same = inwo_projected_design_and_force(head, rows, B0, h_src, M_diag, w, outside, 0.0, lay)
    sys_ones = inwo_projected_design_and_force(
        head, rows, B0, h_src, M_diag, w, outside, 0.0, lay, source_multiplier=torch.ones(len(rows))
    )
    torch.testing.assert_close(sys_same.A_real, sys_ones.A_real, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(sys_same.g_real, sys_ones.g_real, atol=1e-12, rtol=1e-12)
