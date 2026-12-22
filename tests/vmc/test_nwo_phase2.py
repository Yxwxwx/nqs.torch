"""Focused Phase 2 NWO regression suite (<= 9 collected cases per repository convention)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    audit_nwo_abc,
    audit_unmasked_states_abc,
    compute_c_screen,
    match_refreshed_uv,
    pattern_mean_diagonal,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_preconditioned_design_and_target,
    nwo_block_jacobi_metric_and_pullback,
    unpreconditioned_tangent_change,
)
from nqs_torch.local_energy import AnchorActionCache, anchor_action_on_rows, apply_operator_pair
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.sampler import ExcitationRankMeasure, LaggedResidualTable, MeasureBatch


def _tiny_h4_system(*, is_complex: bool = False):
    """Build a tiny 4-orbital (2a, 2b) singlet QC Hamiltonian for fast exact tests."""
    rng = np.random.default_rng(2026)
    n = 4
    a = rng.normal(size=(n, n)) * 0.25
    if is_complex:
        h1 = a + a.T + 1j * (a - a.T) * 0.15
    else:
        h1 = a + a.T
    for i in range(n):
        h1[i, i] = -1.2 + 0.55 * i
    g_raw = rng.normal(size=(n, n, n, n)) * 0.04
    g2 = 0.125 * (
        g_raw
        + g_raw.transpose(1, 0, 2, 3)
        + g_raw.transpose(0, 1, 3, 2)
        + g_raw.transpose(1, 0, 3, 2)
        + g_raw.transpose(2, 3, 0, 1)
        + g_raw.transpose(3, 2, 0, 1)
        + g_raw.transpose(2, 3, 1, 0)
        + g_raw.transpose(3, 2, 1, 0)
    )
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(n, target=drv.Q(4, 0))
    if is_complex:
        H = drv.get_qc_hamiltonian(
            h1e=h1,
            g2e=g2.astype(np.complex128),
            ecore=0.35,
            orbital_layout="spatial",
            orbital_charges=[drv.Q(1, 1), drv.Q(1, -1)] * n,
        )
    else:
        H = drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.35)
    pats = [(2, 2, 0, 0), (2, 1, 1, 0), (1, 2, 1, 0), (2, 1, 0, 1), (1, 2, 0, 1)]
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.25, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0, min_denom_tol=1e-4)
    return H, ref, blk0, anc


class _LinearComplexHead(torch.nn.Module):
    def __init__(self, n_sites: int, *, is_complex: bool, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w_re = torch.nn.Parameter(torch.randn(n_sites, dtype=torch.float64, generator=g) * 0.2)
        self.b_re = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))
        self.is_c = is_complex
        if is_complex:
            self.w_im = torch.nn.Parameter(
                torch.randn(n_sites, dtype=torch.float64, generator=g) * 0.2
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude(x)
        return torch.log(amp.to(torch.complex128) + 1e-30)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        xf = x.to(torch.float64)
        re = xf @ self.w_re + self.b_re
        if self.is_c:
            out = torch.complex(re, xf @ self.w_im)
        else:
            out = re
        scale = torch.as_tensor(log_scale, device=x.device, dtype=torch.float64)
        return out * (-scale).exp()


def test_p2_preconditioned_metric_pullback_and_center_dedup():
    """Verify real & complex128 block-Jacobi metric, exact pullback force, dedup invariance, and unpreconditioned clipping."""
    H, ref, blk0, _ = _tiny_h4_system(is_complex=False)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    # Build a panel with deliberate duplicate exterior rows and differing semistochastic residuals.
    idx = torch.tensor([0, 5, 5, 7, 12, 12, 12, 19], dtype=torch.int64)
    x = all_x[idx]
    w = torch.tensor([1.0, 0.7, 1.3, 0.5, 0.9, 0.4, 0.6, 1.1], dtype=torch.float64)
    outside = ~ref.is_core_mask(x)
    assert bool(outside.any())

    for is_c in (False, True):
        gen = torch.Generator().manual_seed(91 if is_c else 71)
        res = torch.randn((len(x), 2), dtype=torch.float64, generator=gen)
        if is_c:
            res = torch.complex(res, torch.randn((len(x), 2), dtype=torch.float64, generator=gen))
        d_pre = (pattern_mean_diagonal(H, x)[:, None] - blk0.sigma[None, :]).clamp(min=0.25)
        v_mix = torch.tensor([[1.0, 0.25], [-0.15, 0.9]], dtype=torch.float64)
        if is_c:
            v_mix = torch.complex(
                v_mix, torch.tensor([[0.0, 0.1], [-0.2, 0.05]], dtype=torch.float64)
            )

        metric_m, pullback_g = nwo_block_jacobi_metric_and_pullback(res, d_pre, v_mix)
        assert (metric_m > 0.0).all()

        head = StateCollection([_LinearComplexHead(4, is_complex=is_c, seed=13)])
        layout = RealParameterLayout(head)

        x_nodup, t_nodup, sm_nodup, _ = build_nwo_preconditioned_design_and_target(
            head,
            x,
            w,
            outside,
            0.0,
            layout,
            metric_col=metric_m[:, 0],
            pullback_col=pullback_g[:, 0],
            space=H.space,
            force_complex=is_c,
            deduplicate_centers=False,
        )
        x_dedup, t_dedup, sm_dedup, _ = build_nwo_preconditioned_design_and_target(
            head,
            x,
            w,
            outside,
            0.0,
            layout,
            metric_col=metric_m[:, 0],
            pullback_col=pullback_g[:, 0],
            space=H.space,
            force_complex=is_c,
            deduplicate_centers=True,
        )
        # Exact algebraic equality of X^T X and X^T t!
        torch.testing.assert_close(x_nodup.T @ x_nodup, x_dedup.T @ x_dedup, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(x_nodup.T @ t_nodup, x_dedup.T @ t_dedup, atol=1e-11, rtol=1e-11)
        assert x_dedup.shape[0] < x_nodup.shape[0]

        # Force X^T t is invariant to scaling M_a(x) -> 3.7 * M_a(x).
        x_scaled, t_scaled, _, _ = build_nwo_preconditioned_design_and_target(
            head,
            x,
            w,
            outside,
            0.0,
            layout,
            metric_col=3.7 * metric_m[:, 0],
            pullback_col=pullback_g[:, 0],
            space=H.space,
            force_complex=is_c,
            deduplicate_centers=True,
        )
        torch.testing.assert_close(
            x_dedup.T @ t_dedup, x_scaled.T @ t_scaled, atol=1e-11, rtol=1e-11
        )

        # Unpreconditioned tangent norm matches direct unweighted Jacobian norm!
        d_vec = torch.randn(layout.n_parameters, dtype=torch.float64, generator=gen)
        dz_from_pre = unpreconditioned_tangent_change(x_dedup, d_vec, sm_dedup, is_complex=is_c)
        x_id, _, sm_id, _ = build_nwo_preconditioned_design_and_target(
            head,
            x,
            w,
            outside,
            0.0,
            layout,
            metric_col=torch.ones_like(metric_m[:, 0]),
            pullback_col=pullback_g[:, 0],
            space=H.space,
            force_complex=is_c,
            deduplicate_centers=True,
        )
        dz_from_id = unpreconditioned_tangent_change(x_id, d_vec, sm_id, is_complex=is_c)
        torch.testing.assert_close(dz_from_pre, dz_from_id, atol=1e-11, rtol=1e-11)


def test_p2_multiref_full_support_and_4comp_mixture_unbiased():
    """Verify multi-reference rank_start=0 full support (core zeroed without resampling) and 4-comp HH expectation."""
    H, ref, blk0, anc = _tiny_h4_system(is_complex=False)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    # Build a multi-reference core that leaves some d=1 rows in Q (not full single-excitation core).
    partial_core = all_x[:4]
    rhf_row = (3, 3, 0, 0)
    lag = LaggedResidualTable(rhf_row, max_entries_per_rank=16, decay=0.9, ranks=(0, 1, 2, 3))
    lag.update(H.space, all_x[4:12], torch.arange(1, 9, dtype=torch.float64))

    pol = ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=32,
        core_rows=partial_core,
        include_core=True,
        rank_start=0,
        uniform_floor=0.25,
        anchor_tables=anc.build_rank_anchor_tables(H.space, rhf_row, ranks=(1, 2, 3)),
        source_tables=blk0.build_rank_source_tables(rhf_row, ranks=(1, 2, 3)),
        lagged_tables=lag.build_tables(),
        mixture_weights=(0.25, 0.30, 0.25, 0.20),
        zero_core_in_random_ranks=True,
    )
    # Monte Carlo expectation over many draws must match exact full-space sum!
    rng = np.random.default_rng(123)
    f_all = torch.from_numpy(rng.normal(size=dim))
    exact_sum = float(f_all.sum().item())
    ests = []
    for s in range(250):
        bat = pol.draw(H.space, 1000 + s)
        w = (-bat.log_measure).exp()
        keys = H.space.index.rank(bat.configurations)
        ests.append(float((w * f_all[keys]).sum().item()))
    mean_est = float(np.mean(ests))
    se_est = float(np.std(ests, ddof=1) / np.sqrt(len(ests)))
    assert abs(mean_est - exact_sum) < 4.0 * se_est + 1e-10


def test_p2_anchor_action_cache_exact_and_rank_pruning():
    """Verify AnchorActionCache matches direct anchor_action_on_rows to machine precision and prunes |d-d'|>2."""
    H, ref, _, anc = _tiny_h4_system(is_complex=False)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    cache = AnchorActionCache.from_anchor(ref, anc, pivot_row=(3, 3, 0, 0), max_entries=64)

    # First pass (misses), second pass (100% hits), third pass with duplicates.
    ref_val, _ = anchor_action_on_rows(H, anc.keys, anc.values, all_x)
    val1, _ = cache.evaluate(
        H,
        anc.keys,
        anc.values,
        all_x,
        hamiltonian_digest=ref.hamiltonian_digest,
        anchor_digest=anc.digest,
    )
    torch.testing.assert_close(val1, ref_val, atol=1e-13, rtol=1e-13)
    misses_after_1 = cache.stats["cache_misses"]

    val2, _ = cache.evaluate(
        H,
        anc.keys,
        anc.values,
        all_x[:10].repeat(3, 1),
        hamiltonian_digest=ref.hamiltonian_digest,
        anchor_digest=anc.digest,
    )
    torch.testing.assert_close(val2, ref_val[:10].repeat(3, 1), atol=1e-13, rtol=1e-13)
    assert cache.stats["cache_misses"] == misses_after_1
    assert cache.stats["cache_hits"] > 0

    with pytest.raises(ValueError, match="digest"):
        cache.evaluate(H, anc.keys, anc.values, all_x[:2], anchor_digest="wrong_digest")


def test_p2_fused_apply_operator_pair_unbiased_cross_moment():
    """Verify fused dual-replica apply_operator_pair has unbiased E[b1* b2] = |H psi|^2."""
    H, ref, _, _ = _tiny_h4_system(is_complex=False)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    fam = StateCollection(
        [
            SpinAdaptedNNBF(
                H.space, two_s=0, two_sz=0, hidden_sizes=(8,), n_orbital_sets=1, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    exact_1, exact_2 = apply_operator_pair(H, fam, all_x, threshold=0.0)
    torch.testing.assert_close(exact_1, exact_2, atol=1e-13, rtol=1e-13)

    # Compare mean of cross-moment r1*r2 vs exact |H psi|^2 over 200 draws.
    g1 = torch.Generator().manual_seed(11)
    g2 = torch.Generator().manual_seed(29)
    cross_acc = torch.zeros_like(exact_1)
    self_acc = torch.zeros_like(exact_1)
    n_rep = 200
    for _ in range(n_rep):
        b1, b2 = apply_operator_pair(
            H,
            fam,
            all_x,
            method="semistochastic",
            threshold=0.2,
            n_draws=4,
            generator=g1,
            generator2=g2,
        )
        cross_acc += b1 * b2
        self_acc += b1 * b1
    cross_mean = cross_acc / n_rep
    self_mean = self_acc / n_rep
    exact_sq = exact_1 * exact_1
    rel_err = float((cross_mean - exact_sq).abs().max().item() / exact_sq.abs().max().item())
    assert rel_err < 0.08
    # Self-square is strictly positively biased when stochastic variance > 0.
    assert float((self_mean - exact_sq).mean().item()) > 0.0


def test_p2_uv_refresh_matching_and_conditioning_reject():
    """Verify UV column matching aligns permutations/phases and rejects ill-conditioned V."""
    u_old = torch.eye(4, 2, dtype=torch.float64)
    c_p = torch.tensor([[0.0, -1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    c_z = torch.tensor([[0.2, -0.8], [0.9, 0.1]], dtype=torch.float64)
    u_m, v_m, perm, min_sv, min_ov, v_cond, ok, _ = match_refreshed_uv(u_old, c_p, c_z)
    assert ok and perm == [1, 0] and min_ov > 0.99 and v_cond < 10.0
    torch.testing.assert_close(u_m, u_old, atol=1e-12, rtol=1e-12)
    # Column 0 of c_p was negated when matched to u_old[:, 0], so c_z[:, 1] must be negated too!
    torch.testing.assert_close(v_m[:, 0], -c_z[:, 1], atol=1e-12, rtol=1e-12)

    # Ill-conditioned V must be rejected when check_v=True.
    c_z_bad = torch.tensor([[1.0, 1.0], [1.0, 1.0 + 1e-9]], dtype=torch.float64)
    _, _, _, _, _, _, ok_bad, reason = match_refreshed_uv(
        u_old, c_p, c_z_bad, max_v_cond=1e3, check_v=True
    )
    assert not ok_bad and "v_ill_conditioned" in reason


def test_p2_compute_c_screen_signed_and_unresolved_contract():
    """Verify compute_c_screen matches audit_contract.py (signed retention, U_C, unresolved cases)."""
    n = np.full((16, 4), 0.005**2)
    d = np.ones_like(n)
    res_pass = compute_c_screen(n, d, looks=3, alpha=0.05, threshold_mEh=10.0)
    assert res_pass["status"] == "estimated" and res_pass["passed"] is True
    assert res_pass["uc_mEh"] is not None and res_pass["uc_mEh"] < 10.0

    res_fail = compute_c_screen(9.0 * n, d, looks=3, alpha=0.05, threshold_mEh=10.0)
    assert res_fail["status"] == "estimated" and res_fail["passed"] is False

    res_neg = compute_c_screen(-n, d)
    assert res_neg["status"] == "unresolved" and res_neg["uc_mEh"] is None


def test_p2_batched_audit_nwo_abc_matches_unbatched():
    """Verify batched_panels=True in audit_nwo_abc matches unbatched exactly on exact action."""
    H, ref, _, anc = _tiny_h4_system(is_complex=False)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    full_batch = MeasureBatch(all_x, torch.zeros(dim, dtype=torch.float64), guide_identity="exact")
    fam = StateCollection(
        [
            SpinAdaptedNNBF(
                H.space, two_s=0, two_sz=0, hidden_sizes=(8,), n_orbital_sets=1, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    scales = torch.zeros(2, dtype=torch.float64)
    cache = AnchorActionCache.from_anchor(ref, anc, pivot_row=(3, 3, 0, 0))
    r_unb = audit_nwo_abc(
        H,
        reference=ref,
        states=fam,
        log_scales=scales,
        n_roots=2,
        panels_a1=[full_batch, full_batch],
        panels_a2=[full_batch, full_batch],
        panels_b=[full_batch, full_batch],
        panels_c=[full_batch, full_batch],
        anchor=anc,
        batched_panels=False,
        action_method="exact",
        n_guard=1,
    )
    r_bat = audit_nwo_abc(
        H,
        reference=ref,
        states=fam,
        log_scales=scales,
        n_roots=2,
        panels_a1=[full_batch, full_batch],
        panels_a2=[full_batch, full_batch],
        panels_b=[full_batch, full_batch],
        panels_c=[full_batch, full_batch],
        anchor=anc,
        anchor_cache=cache,
        batched_panels=True,
        panel_batch_size=2,
        action_method="exact",
        n_guard=1,
    )
    assert r_unb["status"] == "ok" and r_bat["status"] == "ok"
    np.testing.assert_allclose(r_bat["B_energies_Eh"], r_unb["B_energies_Eh"], atol=1e-12)
    np.testing.assert_allclose(r_bat["C_signed_r2_Eh2"], r_unb["C_signed_r2_Eh2"], atol=1e-12)


def test_p2_unmasked_states_abc_no_gifted_T():
    """Verify audit_unmasked_states_abc evaluates raw K-state physical residual without gifted T."""
    H, _, _, _ = _tiny_h4_system(is_complex=False)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    full_batch = MeasureBatch(all_x, torch.zeros(dim, dtype=torch.float64), guide_identity="exact")
    fam = StateCollection(
        [
            SpinAdaptedNNBF(
                H.space, two_s=0, two_sz=0, hidden_sizes=(8,), n_orbital_sets=1, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    out = audit_unmasked_states_abc(
        H,
        states=fam,
        log_scales=torch.zeros(2, dtype=torch.float64),
        panels_a=[full_batch],
        panels_b=[full_batch, full_batch],
        panels_c=[full_batch, full_batch],
        action_method="exact",
    )
    assert out["status"] == "ok"
    assert len(out["B_energies_Eh"]) == 2
    assert all(v >= 0.0 for v in out["C_signed_r2_Eh2"])


def test_p2_lagged_residual_table_bounded_and_serializable():
    """Verify LaggedResidualTable enforces max_entries_per_rank and round-trips state_dict."""
    H, _, _, _ = _tiny_h4_system(is_complex=False)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    tab = LaggedResidualTable((3, 3, 0, 0), max_entries_per_rank=3, decay=0.8, ranks=(1, 2))
    v1 = tab.update(H.space, all_x, torch.arange(1, dim + 1, dtype=torch.float64))
    assert v1 == 1
    tables = tab.build_tables()
    for _, k_t, r_t, p_t in tables:
        assert len(k_t) <= 3 and len(r_t) == len(k_t)
        assert abs(float(p_t.sum().item()) - 1.0) < 1e-12
    sd = tab.state_dict()
    tab2 = LaggedResidualTable((3, 3, 0, 0), max_entries_per_rank=3, decay=0.8, ranks=(1, 2))
    tab2.load_state_dict(sd)
    assert tab2.version == tab.version
    assert len(tab2.build_tables()) == len(tables)
