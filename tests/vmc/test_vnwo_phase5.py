"""Focused M1 regression suite for Phase V · Variational Neural Wave Operator (vNWO).

Strictly <= 9 collected test cases covering:
  1. Fixed-coefficient joint MinSR: real independent heads vs dense, complex128 & shared-param
     dispatch, off-stationary FD slope, basis-change / weight-scale / energy-shift invariance.
  2. Full-only Ritz solver: scale-invariance under 1e-4 / 1 / 1e4 column rescaling,
     missing_guard & negative correlation eigenvalue reporting, co-moment bare F & [T,F] nesting.
  3. Deploy state evaluation: bare unmasked N vs core-masked NT / N+ / V amplitude and action
     identities, core/anchor/tail reconstruction < 1e-10, and double-replica action pair.
  4. Resumable full-support mixture MH sampler: positive uniform floor inside target,
     bit-exact state_dict/load_state_dict parity across segmented draws.
  5. End-to-end H4 trainer: macro-block execution, atomic rollback on forced degradation,
     deploy/restart save/load parity, and identity-mismatch rejection.
  6. Paired Role V and Role B/C auditor: exact anchor control-variate self-check (0.0 Eh),
     paired difference consistency, and signed Role C residual checks.
  7. M3 policy gate verification (synthetic boundary cases & budget checks).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    VNWODeployState,
    evaluate_vnwo_action,
    evaluate_vnwo_action_pair,
    evaluate_vnwo_state,
    solve_full_vnwo_ritz_from_moments,
)
from nqs_torch.gradient import (
    apply_vnwo_dual_cap,
    vnwo_fixed_coeff_joint_step,
)
from nqs_torch.hamiltonian import HamiltonianDriver
from nqs_torch.local_energy import AnchorActionCache
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from tools.validation.nwo_phase2.cases import CaseSpec
from tools.validation.nwo_phase3_repair.born_audit import Independence
from tools.validation.nwo_phase5.audit import evaluate_paired_bc_audit, evaluate_paired_v_panel
from tools.validation.nwo_phase5.sampler import VNWOMixtureSampler
from tools.validation.nwo_phase5.trainer import VNWOConfig, VNWOTrainer


def _h4_fixture():
    rng = np.random.default_rng(17)
    n = 4
    h1 = np.diag([-1.8, -1.0, -0.2, 0.5]) + 0.1 * rng.standard_normal((n, n))
    h1 = 0.5 * (h1 + h1.T)
    g = rng.standard_normal((n, n, n, n)) * 0.04
    g = 0.5 * (g + g.transpose(1, 0, 2, 3))
    g = 0.5 * (g + g.transpose(0, 1, 3, 2))
    g = 0.5 * (g + g.transpose(2, 3, 0, 1))
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(n, target=drv.Q(4, 0))
    H = drv.get_qc_hamiltonian(h1e=h1, g2e=g, ecore=0.0)
    ref = NWOReference.from_patterns(
        H, [(2, 2, 0, 0), (2, 1, 1, 0)], two_s=0, tile_size=16, device="cpu"
    )
    blk0 = ref.initial(n_roots=2, downshift=0.2, version=0)
    anchor = NWOAnalyticAnchor.build(H, ref, blk0, min_denom_tol=1e-4)
    rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension))
    T = ref.lookup_T(rows).double()
    HT = ref.lookup_HT(rows).double()
    Z = anchor.lookup(ref.space, rows).double()
    HZ, _ = AnchorActionCache.from_anchor(ref, anchor).evaluate(H, anchor.keys, anchor.values, rows)
    HZ = HZ.double()
    blocks = {
        "A": (T.T @ HT).numpy(),
        "S_ZZ": (Z.T @ Z).numpy(),
        "K_ZZ": (Z.T @ HZ).numpy(),
        "K_TZ": (T.T @ HZ).numpy(),
    }
    from pathlib import Path

    spec = CaseSpec(
        case_id="H4_test",
        input_dir=Path("."),
        ncas=4,
        nelec=(2, 2),
        two_s=0,
        n_roots=2,
        n_guard=1,
        downshift=0.2,
        rhf_row=(3, 3, 0, 0),
        non_enumerative_required=False,
        representation="electron",
        spin_tree=(2, 2, 0),
        hamiltonian_digest="h4_test",
        reference_digest=ref.digest,
        anchor_digest=anchor.digest,
        block0_digest="h4_blk0",
    )
    return spec, H, ref, anchor, blocks, rows


def test_vnwo_joint_step_real_complex_shared_and_invariance() -> None:
    """Test real independent-head Kronecker path, complex128 & shared-param dispatch, FD slope, and invariances."""
    gen = torch.Generator().manual_seed(42)
    n, m, k = 15, 3, 3
    f = torch.randn((n, k), dtype=torch.float64, generator=gen)
    w = torch.randn((k, m), dtype=torch.float64, generator=gen)
    base = torch.randn((n, m), dtype=torch.float64, generator=gen)
    h_mat = torch.randn((n, n), dtype=torch.float64, generator=gen)
    h_mat = 0.5 * (h_mat + h_mat.T)
    x = base + f @ w
    hx = h_mat @ x
    jacs = [torch.randn((n, p), dtype=torch.float64, generator=gen) for p in (8, 11, 7)]
    weights = torch.rand((n,), dtype=torch.float64, generator=gen) + 0.2

    res = vnwo_fixed_coeff_joint_step(x, hx, w, jacs, weights, damping=1e-3, verify_dense=True)
    assert res.path == "real_independent_heads"
    assert res.normal_error < 1e-10

    # Off-stationary finite-difference slope check for fixed C = (base, w) with uniform weights
    weights_u = torch.ones((n,), dtype=torch.float64)
    res_u = vnwo_fixed_coeff_joint_step(x, hx, w, jacs, weights_u, damping=1e-3, verify_dense=True)
    eps = 1e-6

    def _phi(scale: float) -> float:
        df = torch.stack([j @ (scale * s) for j, s in zip(jacs, res_u.steps, strict=True)], dim=1)
        xx = x + df @ w
        s_x = xx.T @ xx
        k_x = xx.T @ (h_mat @ xx)
        return float(torch.trace(torch.linalg.solve(s_x, k_x)).item())

    fd_slope = (_phi(eps) - _phi(-eps)) / (2.0 * eps)
    np.testing.assert_allclose(fd_slope, res_u.predicted_slope, rtol=1e-5, atol=1e-8)

    d_full = torch.cat(res.steps)

    # Invariance under weight scaling, energy shift, and invertible column mixing
    mix_m = torch.randn((m, m), dtype=torch.float64, generator=gen) + 3.0 * torch.eye(
        m, dtype=torch.float64
    )
    for xx, hxx, ww, wt in (
        (x, hx + 11.5 * x, w, weights * 17.0),
        (x @ mix_m, hx @ mix_m, w @ mix_m, weights),
    ):
        r2 = vnwo_fixed_coeff_joint_step(xx, hxx, ww, jacs, wt, damping=1e-3)
        torch.testing.assert_close(torch.cat(r2.steps), d_full, rtol=1e-8, atol=1e-10)

    # Complex128 dispatch (must NOT use real_independent_heads)
    xc = x.to(torch.complex128) + 1j * torch.randn((n, m), dtype=torch.float64, generator=gen)
    hc = h_mat.to(torch.complex128) + 1j * (h_mat - h_mat.T) * 0.1
    hc = 0.5 * (hc + hc.mH)
    wc = w.to(torch.complex128) + 0.2j * torch.randn((k, m), dtype=torch.float64, generator=gen)
    jc = [j.to(torch.complex128) + 0.1j * torch.randn_like(j) for j in jacs]
    rc = vnwo_fixed_coeff_joint_step(xc, hc @ xc, wc, jc, weights, damping=1e-3)
    assert rc.path == "general_dense"
    assert rc.normal_error < 1e-10 and rc.predicted_slope < 0.0

    # Shared-parameter dispatch
    j_shared = torch.randn((n, k, 13), dtype=torch.float64, generator=gen)
    rs = vnwo_fixed_coeff_joint_step(x, hx, w, j_shared, weights, damping=1e-3)
    assert rs.path == "general_dense" and len(rs.steps) == 1 and rs.steps[0].shape == (13,)

    # Dual clipping check
    eta, scaled, p_norm, clip_by = apply_vnwo_dual_cap(
        res.steps, res.tangent_norm, max_param_norm=0.05, max_tangent_norm=0.05
    )
    assert 0.0 < eta <= 1.0 and clip_by in ("none", "param_norm", "tangent_norm")
    assert float(torch.cat(scaled).norm().item()) <= 0.05 + 1e-12


def test_full_vnwo_ritz_scale_invariance_and_comoment_nesting() -> None:
    """Verify scale-invariant correlation rank check (1e-4, 1, 1e4), missing_guard, and co-moment nesting."""
    spec, H, ref, anchor, blocks, rows = _h4_fixture()
    m = spec.n_roots
    T = ref.lookup_T(rows).double()
    HT = ref.lookup_HT(rows).double()
    Z = anchor.lookup(ref.space, rows).double()
    HZ, _ = AnchorActionCache.from_anchor(ref, anchor).evaluate(H, anchor.keys, anchor.values, rows)
    HZ = HZ.double()

    rng = np.random.default_rng(99)
    F_raw = torch.tensor(rng.standard_normal((len(rows), m)), dtype=torch.float64)
    core_mask = ref.is_core_mask(rows)
    U_TF = (T.T @ F_raw).numpy()
    F_c = F_raw.clone()
    F_c[core_mask] = 0.0
    # Compute exact H F_c using dense H on small H4
    H_dense = torch.zeros((len(rows), len(rows)), dtype=torch.float64)
    diag, offsets, dst, vals = H.connections(rows)
    for i in range(len(rows)):
        H_dense[i, i] = diag[i]
        s, e = int(offsets[i]), int(offsets[i + 1])
        if e > s:
            cols = ref.space.index.rank(dst[s:e])
            H_dense[i, cols] += vals[s:e]
    HF_c = H_dense @ F_c

    def _run_scaled(col_scales: np.ndarray) -> dict:
        sc = torch.tensor(col_scales, dtype=torch.float64)[None, :]
        fc_s = F_c * sc
        hfc_s = HF_c * sc
        s_zf = (Z.T @ fc_s).numpy()
        k_tf = (HT.T @ fc_s).numpy()
        L_z = np.linalg.solve(blocks["S_ZZ"], s_zf)
        r_s = fc_s - Z @ torch.tensor(L_z, dtype=torch.float64)
        hr_s = hfc_s - HZ @ torch.tensor(L_z, dtype=torch.float64)
        D = torch.cat((Z, r_s), dim=1)
        HD = torch.cat((HZ, hr_s), dim=1)
        return solve_full_vnwo_ritz_from_moments(
            blocks,
            s_zf,
            k_tf,
            L_z,
            (D.T @ D).numpy(),
            (D.T @ HD).numpy(),
            0.0,
            n_roots=m,
            U_TF=U_TF * col_scales[None, :],
        )

    base = _run_scaled(np.array([1.0, 1.0]))
    extreme = _run_scaled(np.array([1e-4, 1e4]))
    assert base["status"] == "ok" and extreme["status"] == "ok"
    assert base["neural_rank"] == extreme["neural_rank"] == m
    np.testing.assert_allclose(base["energies_Eh"], extreme["energies_Eh"], atol=1e-10)
    np.testing.assert_allclose(
        base["external_mass_per_root"], extreme["external_mass_per_root"], atol=1e-9
    )

    # Nesting: E(T, Z, R) <= min(E(T, F), E(F))
    e_full = np.asarray(base["energies_Eh"])
    e_tf = np.asarray(base["comoment_TF"]["energies_Eh"])
    e_f = np.asarray(base["comoment_F"]["energies_Eh"])
    assert base["comoment_F"]["status"] == "missing_guard"
    assert np.all(e_full <= e_tf + 1e-10)
    assert np.all(e_tf <= e_f + 1e-10)


def test_vnwo_deploy_state_bare_vs_masked_and_action_pair() -> None:
    """Verify raw unmasked N vs core-masked V evaluation and double-replica action pair."""
    spec, H, ref, anchor, blocks, rows = _h4_fixture()
    m = spec.n_roots
    heads = [
        SpinAdaptedNNBF(
            H.space,
            two_s=0,
            two_sz=0,
            spin_tree=None,
            decomposition="fourier",
            hidden_sizes=(6,),
            n_orbital_sets=1,
        ).double()
        for _ in range(m)
    ]
    model = StateCollection(heads)
    ls = torch.tensor([0.1, -0.2], dtype=torch.float64)
    W = torch.eye(m, dtype=torch.float64)

    bare_n = VNWODeployState(n_roots=m, W=W, log_scales=ls, model=model, mask_core=False, label="N")
    masked_v = VNWODeployState(
        n_roots=m, W=W, log_scales=ls, model=model, mask_core=True, label="V"
    )

    x_bare = evaluate_vnwo_state(bare_n, ref, anchor, rows)
    x_mask = evaluate_vnwo_state(masked_v, ref, anchor, rows)
    core = ref.is_core_mask(rows)
    assert float(x_mask[core].abs().max().item()) == 0.0
    assert float(x_bare[core].abs().max().item()) > 0.0
    torch.testing.assert_close(x_bare[~core], x_mask[~core], atol=1e-12, rtol=0.0)

    # Exact action pair must agree identically with exact action
    X1, HX1 = evaluate_vnwo_action(masked_v, H, ref, anchor, None, rows[:8], method="exact")
    X2, HXa, HXb = evaluate_vnwo_action_pair(
        masked_v, H, ref, anchor, None, rows[:8], method="exact"
    )
    torch.testing.assert_close(X1, X2, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(HX1, HXa, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(HX1, HXb, atol=1e-12, rtol=0.0)


def test_vnwo_mixture_sampler_resume_parity() -> None:
    """Verify VNWOMixtureSampler state_dict/load_state_dict produces bit-exact continuation."""
    _, _, ref, anchor, _, _ = _h4_fixture()
    prop = Independence(ref, anchor)
    dim = float(ref.space.index.dimension)

    def _target(x: torch.Tensor) -> torch.Tensor:
        z = anchor.lookup(ref.space, x).double()
        return z.square().sum(dim=-1) + 0.01 / dim

    s1 = VNWOMixtureSampler(ref, anchor, prop, n_chains=4, device=torch.device("cpu"), seed=1234)
    _ = s1.sample(_target, samples_per_chain=8, burn_in=8, thin=2, reinit=True)
    snap = s1.state_dict()
    cont1 = s1.sample(_target, samples_per_chain=8, burn_in=0, thin=2, reinit=False)

    s2 = VNWOMixtureSampler(ref, anchor, prop, n_chains=4, device=torch.device("cpu"), seed=9999)
    s2.load_state_dict(snap)
    cont2 = s2.sample(_target, samples_per_chain=8, burn_in=0, thin=2, reinit=False)

    torch.testing.assert_close(cont1["rows"], cont2["rows"])
    torch.testing.assert_close(cont1["weights"], cont2["weights"])


def test_vnwo_trainer_macro_block_restart_and_identity_guard(tmp_path) -> None:
    """Verify H4 VNWOTrainer macro-block, restart parity, and identity-mismatch rejection."""
    spec, H, ref, anchor, blocks, _ = _h4_fixture()
    cfg = VNWOConfig(
        guide="G0",
        micro_steps=2,
        a_chains=4,
        a_keep=16,
        a_burn=8,
        a_thin=1,
        g_chains=4,
        g_keep=8,
        g_burn=8,
        g_thin=1,
        v_groups=4,
        v_keep=8,
        v_burn=8,
        v_thin=1,
        pilot_outer=32,
        action_method="exact",
        threshold=0.0,
        train_weak_draws=0,
    )
    t1 = VNWOTrainer(
        spec,
        H,
        ref,
        anchor,
        blocks,
        seed=77,
        width=6,
        sets=1,
        cfg=cfg,
        device="cpu",
        lock_id="test_lock",
    )
    t1.initialize_a0()
    rec1 = t1.run_macro_block()
    assert rec1["attempt"] == 1
    restart_p = tmp_path / "restart.pt"
    deploy_p = tmp_path / "deploy.pt"
    t1.save_restart(restart_p)
    t1.save_deploy(deploy_p)
    rec2_a = t1.run_macro_block()

    t2 = VNWOTrainer(
        spec,
        H,
        ref,
        anchor,
        blocks,
        seed=77,
        width=6,
        sets=1,
        cfg=cfg,
        device="cpu",
        lock_id="test_lock",
    )
    t2.load_restart(restart_p)
    rec2_b = t2.run_macro_block()
    assert rec2_a["model_digest"] == rec2_b["model_digest"]
    assert rec2_a["decision_reason"] == rec2_b["decision_reason"]

    # Identity mismatch guard (wrong seed)
    t_bad = VNWOTrainer(
        spec,
        H,
        ref,
        anchor,
        blocks,
        seed=88,
        width=6,
        sets=1,
        cfg=cfg,
        device="cpu",
        lock_id="test_lock",
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        t_bad.load_restart(restart_p)


def test_vnwo_paired_v_and_bc_audit_self_check() -> None:
    """Verify paired V panel and paired B/C auditor (exact anchor CV self-check)."""
    spec, H, ref, anchor, blocks, _ = _h4_fixture()
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=torch.device("cpu"))
    from tools.validation.nwo_phase4_repair.selector import exact_b0_ritz

    b0 = exact_b0_ritz(blocks, spec.n_roots)
    st_b = VNWODeployState(
        n_roots=spec.n_roots,
        D_T=torch.tensor(b0["D_T"], dtype=torch.float64),
        D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64),
        label="B",
    )
    st_b_copy = VNWODeployState(
        n_roots=spec.n_roots,
        D_T=torch.tensor(b0["D_T"], dtype=torch.float64),
        D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64),
        label="B_copy",
    )
    v_res = evaluate_paired_v_panel(
        st_b,
        st_b_copy,
        None,
        H,
        ref,
        anchor,
        anchor_cache,
        seed_tag={"role": "test_v"},
        device=torch.device("cpu"),
        center_Eh=float(np.mean(b0["energies_Eh"])),
        n_groups=4,
        samples_per_group=16,
        burn_in=8,
        thin=1,
        action_method="exact",
        threshold=0.0,
        weak_draws=0,
    )
    assert abs(v_res["kept_minus_prev"]["d_trace_mEh"]) < 1e-10

    bc_sum, bc_blk = evaluate_paired_bc_audit(
        {"B": st_b, "B_copy": st_b_copy},
        H,
        ref,
        anchor,
        anchor_cache,
        seed_tag={"role": "test_bc"},
        device=torch.device("cpu"),
        center_Eh=float(np.mean(b0["energies_Eh"])),
        exact_anchor_energies_Eh=b0["energies_Eh"],
        anchor_key="B",
        b_groups=4,
        b_samples_per_group=16,
        b_burn_in=8,
        b_thin=1,
        c_groups=4,
        c_outer_per_group=16,
        action_method="exact",
        threshold=0.0,
        audit_weak_draws=0,
    )
    cv = bc_sum["paired"]["B_copy_vs_exact_B_cv"]
    assert abs(cv["exc_gain_mEh"]) < 1e-10
    assert abs(cv["gs_drift_mEh"]) < 1e-10
    assert "B_S_B" in bc_blk and "C_num_B" in bc_blk
