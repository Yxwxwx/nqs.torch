"""Focused regression tests for Phase 4 Iterative Neural Wave Operator (iNWO) and NES resume."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nqs_torch.driver import (
    INWOActionConfig,
    INWOCompressionConfig,
    INWOCorrectionConfig,
    INWOSamplingConfig,
    IterativeNeuralWaveOperator,
)
from nqs_torch.estimator import (
    build_secondary_columns,
    compute_cross_replica_residual,
    evaluate_inwo_state,
    fit_frozen_projection,
    fold_first_cycle_coefficients,
    protect_and_orthonormalize,
    solve_exact_external_correction,
    solve_inwo_variational_ritz,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._inwo import (
    inwo_projected_design_and_force,
    merge_duplicate_rows,
    solve_inwo_linear_step,
)
from tests.vmc.test_nwo_phase3 import _tiny_h4_system
from tools.validation.nwo_phase0.common import model_parameter_digest
from tools.validation.nwo_phase2.cases import build_case_spin_heads
from tools.validation.nwo_phase3.nes_runner import Phase3NESRunner


def test_inwo_real_complex_algebra_and_secondary_block() -> None:
    """Verify real FP64 and complex128 iNWO projection, exact correction, Theta, Ritz, and fold."""
    for is_complex in (False, True):
        gen = torch.Generator().manual_seed(404)

        def rand(*shape: int) -> torch.Tensor:
            x = torch.randn(shape, generator=gen, dtype=torch.float64)
            if is_complex:
                x = torch.complex(x, torch.randn(shape, generator=gen, dtype=torch.float64))
            return x

        n, p, m = 48, 11, 3
        H_mat = rand(n, n)
        H_mat = 0.5 * (H_mat + H_mat.mH)
        B0 = rand(n, p)
        HB0 = H_mat @ B0

        b_res = protect_and_orthonormalize(B0, n_protected=0)
        U = b_res.U
        ritz0 = solve_inwo_variational_ritz(B0, HB0, n_roots=m, n_protected=0)
        assert ritz0.status == "ok"
        D_X = ritz0.coefficients
        X = B0 @ D_X
        HX = HB0 @ D_X

        M_diag = 0.2 + torch.rand(n, generator=gen, dtype=torch.float64)
        xi_star = solve_exact_external_correction(U, HX, M_diag)
        assert float((U.mH @ xi_star).norm().item()) < 1e-10
        res_eq = M_diag[:, None] * xi_star + HX
        assert float((res_eq - U @ (U.mH @ res_eq)).norm().item()) < 1e-10

        # Gauge invariance under unitary cluster rotation with shared M_diag.
        q_rot, _ = torch.linalg.qr(rand(m, m))
        xi_rot = solve_exact_external_correction(U, HX @ q_rot, M_diag)
        assert float((xi_rot - xi_star @ q_rot).norm().item()) < 1e-10

        # Raw network G = xi_star + B0 * random -> frozen projection recovers xi_star identically.
        G_raw = xi_star + B0 @ rand(p, m)
        HG_raw = H_mat @ G_raw
        proj = fit_frozen_projection(B0, G_raw)
        Xi = G_raw - B0 @ proj.C_F
        HXi = HG_raw - HB0 @ proj.C_F
        assert float((Xi - xi_star).norm().item()) < 1e-10

        # Secondary block Theta = (P_0 - P_X) H Xi via adjoint matches direct form.
        sec = build_secondary_columns(B0, HB0, X, HX, Xi, HXi=HXi)
        assert sec.adjoint_discrepancy is not None and sec.adjoint_discrepancy < 1e-10

        # Variational Ritz interlacing: E(B0, Xi) <= E(X, Xi, Theta) <= E(X, Xi) <= E(X).
        V_sds = torch.cat((X, Xi, sec.Theta), dim=1)
        HV_sds = torch.cat((HX, HXi, sec.HTheta), dim=1)
        r_sds = solve_inwo_variational_ritz(V_sds, HV_sds, n_roots=m, n_protected=m)
        r_pair = solve_inwo_variational_ritz(
            torch.cat((X, Xi), dim=1), torch.cat((HX, HXi), dim=1), n_roots=m, n_protected=m
        )
        r_full = solve_inwo_variational_ritz(
            torch.cat((B0, Xi), dim=1), torch.cat((HB0, HXi), dim=1), n_roots=m, n_protected=0
        )
        assert r_sds.status == "ok"
        assert bool((r_full.energies <= r_sds.energies + 1e-10).all())
        assert bool((r_sds.energies <= r_pair.energies + 1e-10).all())
        assert bool((r_pair.energies <= ritz0.energies + 1e-10).all())

        # Lossless Cycle-1 algebraic fold: X^+ = B0 D^+ + G W^+ identically!
        D_plus, W_plus = fold_first_cycle_coefficients(
            D_X, proj.C_F, r_sds.coefficients, coeff_B=sec.coeff_B, coeff_X=sec.coeff_X
        )
        X_teacher = V_sds @ r_sds.coefficients
        X_folded = B0 @ D_plus + G_raw @ W_plus
        rel_fold = float(((X_teacher - X_folded).norm() / X_teacher.norm()).item())
        assert rel_fold < 1e-10


def test_inwo_projected_jacobian_nested_force_and_woodbury() -> None:
    """Verify real/complex FD gradient, duplicate merge, nodal row, nested unbiasedness, Woodbury."""

    class _TinyAmpHead(torch.nn.Module):
        def __init__(self, n_sites: int, *, complex_out: bool) -> None:
            super().__init__()
            self.n_states = 1
            self.complex_out = complex_out
            self.w1 = torch.nn.Parameter(torch.randn(n_sites, 6, dtype=torch.float64) * 0.2)
            self.w2 = torch.nn.Parameter(
                torch.randn(6, 2 if complex_out else 1, dtype=torch.float64) * 0.2
            )

        def amplitude(self, x: torch.Tensor, log_scale: torch.Tensor | float = 0.0) -> torch.Tensor:
            h = torch.tanh(x.to(torch.float64) @ self.w1)
            out = h @ self.w2
            scale = torch.exp(-torch.as_tensor(log_scale, dtype=torch.float64, device=x.device))
            if self.complex_out:
                return torch.complex(out[:, 0], out[:, 1]) * scale
            return out[:, 0] * scale

    for is_complex in (False, True):
        torch.manual_seed(17 + int(is_complex))
        n_rows, n_sites, p = 18, 4, 5
        x = torch.randint(0, 4, (n_rows, n_sites), dtype=torch.int64)
        # Ensure unique rows for base test; include a nodal row where x[0] = 0 -> amplitude 0, J != 0.
        x[0] = 0
        outside = torch.ones(n_rows, dtype=torch.bool)
        outside[-2:] = False  # 2 core rows
        w = torch.rand(n_rows, dtype=torch.float64) + 0.2
        M_d = torch.rand(n_rows, dtype=torch.float64) + 0.3
        B = torch.randn(n_rows, p, dtype=torch.float64)
        h_src = torch.randn(n_rows, dtype=torch.float64)
        if is_complex:
            B = torch.complex(B, torch.randn(n_rows, p, dtype=torch.float64))
            h_src = torch.complex(h_src, torch.randn(n_rows, dtype=torch.float64))

        head = _TinyAmpHead(n_sites, complex_out=is_complex)
        layout = RealParameterLayout(head)
        sys = inwo_projected_design_and_force(
            head, x, B, h_src, M_d, w, outside, 0.0, layout, force_complex=is_complex
        )

        # Finite-difference check of -g^T dr == dL/dtheta . dr.
        def _obj(vec: torch.Tensor) -> float:
            with torch.no_grad():
                for p0, v in zip(layout.parameters, layout.unflatten(vec), strict=True):
                    p0.copy_(v)
                f = head.amplitude(x, 0.0).masked_fill(~outside, 0.0)
                if is_complex and not f.is_complex():
                    f = f.to(torch.complex128)
                proj_c = fit_frozen_projection(B, f[:, None], weights=w).C_F[:, 0]
                xi = f - B @ proj_c
                val = (w * (0.5 * M_d * (xi.conj() * xi).real + (xi.conj() * h_src).real)).sum()
                return float(val.item())

        base = layout.pack_parameters().clone()
        dr = torch.randn_like(base)
        eps = 1e-6
        fd = (_obj(base + eps * dr) - _obj(base - eps * dr)) / (2 * eps)
        for p0, v in zip(layout.parameters, layout.unflatten(base), strict=True):
            p0.data.copy_(v)
        assert abs(fd + float((dr @ sys.g_real).item())) < 1e-7

        # Enumerated two-stage conditional unbiasedness: average over single-row picks recovers full g_real.
        probs = torch.rand(n_rows, dtype=torch.float64) + 0.25
        probs = probs / probs.sum()
        avg_g = torch.zeros_like(sys.g_real)
        for idx_row in range(n_rows):
            mult = torch.zeros(n_rows, dtype=torch.float64)
            mult[idx_row] = 1.0 / probs[idx_row]
            sys_i = inwo_projected_design_and_force(
                head,
                x,
                B,
                h_src,
                M_d,
                w,
                outside,
                0.0,
                layout,
                source_multiplier=mult,
                force_complex=is_complex,
            )
            avg_g = avg_g + probs[idx_row] * sys_i.g_real
        assert float((avg_g - sys.g_real).norm().item()) < 1e-11

        # Woodbury arbitrary-RHS vs primal direct solve.
        rhs_arb = torch.randn(layout.n_parameters, dtype=torch.float64)
        ridge = 1e-2
        sol_w = solve_inwo_linear_step(sys.A_real[:7], rhs_arb, ridge=ridge, y_same_panel=None)
        k_pr = sys.A_real[:7].T @ sys.A_real[:7] + ridge * torch.eye(
            layout.n_parameters, dtype=torch.float64
        )
        sol_p = torch.linalg.solve(k_pr, rhs_arb)
        assert float((sol_w.step - sol_p).norm().item() / sol_p.norm().item()) < 1e-9

    # Duplicate-row merging exact equivalence.
    x_dup = torch.tensor([[1, 0], [2, 1], [1, 0], [2, 1], [1, 0]], dtype=torch.int64)
    w_dup = torch.tensor([0.3, 0.4, 0.7, 0.6, 0.5], dtype=torch.float64)
    v_dup = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=torch.float64)
    xu, wu, (vu,) = merge_duplicate_rows(x_dup, w_dup, weighted_values=(v_dup,))
    assert len(xu) == 2
    torch.testing.assert_close(wu, torch.tensor([1.5, 1.0], dtype=torch.float64))
    torch.testing.assert_close(
        vu[:, 0], torch.tensor([(0.3 + 2.1 + 2.5) / 1.5, (0.8 + 2.4) / 1.0], dtype=torch.float64)
    )


def test_inwo_cross_replica_residual_and_signed_u_stat() -> None:
    """Verify two-replica C residual preserves sign (no zero clamping) and is unbiased."""
    gen = torch.Generator().manual_seed(99)
    n_rows, m = 32, 3
    X = torch.randn(n_rows, m, generator=gen, dtype=torch.float64)
    X[0] = 0.0  # nodal row
    E_B = torch.tensor([-2.0, -1.5, -1.2], dtype=torch.float64)
    d_true = torch.randn(n_rows, m, generator=gen, dtype=torch.float64) * 0.05
    d_true[0] = 0.1  # nonzero residual at node
    HX_true = X * E_B[None, :] + d_true
    w = torch.ones(n_rows, dtype=torch.float64)

    # Exact symmetric noise (+/- eps1, +/- eps2) averages to exact ||d_true||^2 / ||X||^2.
    eps1 = torch.randn(n_rows, m, generator=gen, dtype=torch.float64) * 0.2
    eps2 = torch.randn(n_rows, m, generator=gen, dtype=torch.float64) * 0.2
    Xs, Has, Hbs, Ws = [], [], [], []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            Xs.append(X)
            Has.append(HX_true + s1 * eps1)
            Hbs.append(HX_true + s2 * eps2)
            Ws.append(w)
    res = compute_cross_replica_residual(Xs, Has, Hbs, Ws, E_B)
    expected = (d_true.square().sum(dim=0)) / (X.square().sum(dim=0))
    torch.testing.assert_close(res.signed_res2_Eh2, expected, rtol=1e-10, atol=1e-12)

    # Explicitly verify negative cross-term is preserved without clamping to 0.
    neg = compute_cross_replica_residual(
        [X, X],
        [X * E_B[None, :] + eps1, X * E_B[None, :] + eps1],
        [X * E_B[None, :] - eps1, X * E_B[None, :] - eps1],
        [w, w],
        E_B,
    )
    assert bool((neg.signed_res2_Eh2 < 0.0).all())


def test_inwo_driver_cycle1_fold_distill_rollback_and_deploy(tmp_path: Path) -> None:
    """Verify Cycle-1 lossless fold, Cycle-2 distillation, rollback, and deploy/resume checkpoints."""
    H, spec, ref, anchor, *_ = _tiny_h4_system()
    model = build_case_spin_heads(H.space, spec, seed=7, width=8, sets=1)

    driver = IterativeNeuralWaveOperator(
        hamiltonian=H,
        reference=ref,
        anchor=anchor,
        states=model,
        n_roots=spec.n_roots,
        action=INWOActionConfig(method="exact", chunk_size=64),
        sampling=INWOSamplingConfig(mode="exact", allow_exact_enumeration=True, max_exact_dim=1000),
        correction=INWOCorrectionConfig(micro_steps=2, floor_Eh=0.05, ridge_trace_over_params=1e-2),
        compression=INWOCompressionConfig(min_keep=0.5, distill_steps=4, accept_tolerance_mEh=-1e6),
        seed=13,
    )
    driver.initialize(start="anchor")
    assert driver.committed is not None and not driver.committed.has_neural_columns

    # Cycle 1: lossless algebraic fold.
    r1 = driver.run_cycle()
    assert r1.status == "committed" and r1.folded_lossless
    assert r1.fold_rel_error is not None and r1.fold_rel_error < 1e-9
    assert driver.committed.has_neural_columns and driver.commit_version == 1

    # Save deploy-only checkpoint and verify exact standalone amplitude reload.
    deploy_path = tmp_path / "deploy.pt"
    driver.save_checkpoint(deploy_path, deploy_only=True)
    fresh = IterativeNeuralWaveOperator(
        hamiltonian=H,
        reference=ref,
        anchor=anchor,
        states=build_case_spin_heads(H.space, spec, seed=99, width=8, sets=1),
        n_roots=spec.n_roots,
        action=INWOActionConfig(method="exact", chunk_size=64),
        sampling=INWOSamplingConfig(mode="exact", allow_exact_enumeration=True, max_exact_dim=1000),
        seed=13,
    )
    fresh.load_checkpoint(deploy_path)
    all_rows = ref.space.index.unrank(torch.arange(ref.space.index.dimension))
    x_orig = evaluate_inwo_state(driver.committed, ref, anchor, all_rows)
    x_load = evaluate_inwo_state(fresh.committed, ref, anchor, all_rows)
    torch.testing.assert_close(x_orig, x_load, rtol=1e-12, atol=1e-12)

    # Cycle 2: finite-capacity distillation (single deployable group).
    r2 = driver.run_cycle()
    assert r2.status == "committed" and not r2.folded_lossless
    assert driver.commit_version == 2 and driver.committed.cycle == 2

    # Atomic rollback test: set impossible acceptance threshold so cycle 3 rejects cleanly.
    driver.compression_cfg = INWOCompressionConfig(
        min_keep=0.5, distill_steps=2, accept_tolerance_mEh=1e9
    )
    before_amp = evaluate_inwo_state(driver.committed, ref, anchor, all_rows)
    before_ver = driver.commit_version
    before_att = driver.attempt
    r3 = driver.run_cycle()
    assert r3.status == "rejected"
    assert driver.attempt == before_att + 1
    assert driver.commit_version == before_ver
    after_amp = evaluate_inwo_state(driver.committed, ref, anchor, all_rows)
    torch.testing.assert_close(before_amp, after_amp, rtol=0.0, atol=0.0)


def test_inwo_non_enumerative_guard_rejects_large_exact() -> None:
    """Verify exact enumeration guard rejects unapproved or oversized Hilbert spaces."""
    H, spec, ref, anchor, *_ = _tiny_h4_system()
    model = build_case_spin_heads(H.space, spec, seed=7, width=8, sets=1)
    with pytest.raises(ValueError, match="allow_exact_enumeration"):
        IterativeNeuralWaveOperator(
            hamiltonian=H,
            reference=ref,
            anchor=anchor,
            states=model,
            n_roots=spec.n_roots,
            sampling=INWOSamplingConfig(mode="exact", allow_exact_enumeration=False),
        )
    with pytest.raises(MemoryError, match="max_exact_dim"):
        IterativeNeuralWaveOperator(
            hamiltonian=H,
            reference=ref,
            anchor=anchor,
            states=model,
            n_roots=spec.n_roots,
            sampling=INWOSamplingConfig(
                mode="exact", allow_exact_enumeration=True, max_exact_dim=4
            ),
        )


def test_nes_checkpoint_segmented_resume_parity(tmp_path: Path) -> None:
    """Verify Phase3NESRunner exact segmented resume (continuous vs 2+2 and 1+2+1) + legacy dict."""
    H, spec, *_ = _tiny_h4_system()

    for method in ("exact", "semistochastic"):

        def _make() -> Phase3NESRunner:
            return Phase3NESRunner(
                spec,
                H,
                seed=11,
                width=8,
                sets=1,
                n_tuples=8,
                n_chains=4,
                sweep_size=2,
                n_discard=2,
                action_method=method,
                threshold=0.02,
                train_weak_draws=8,
            )

        torch.manual_seed(11)
        cont = _make()
        cont_recs = [cont.step() for _ in range(4)]
        cont_digest = model_parameter_digest(cont.family)
        assert all(r["accepted"] for r in cont_recs)

        # 1 + 2 + 1 segmented resume
        torch.manual_seed(11)
        seg1 = _make()
        r0 = seg1.step()
        p1 = tmp_path / f"nes_{method}_1.pt"
        seg1.save_checkpoint(p1)

        seg2 = _make()
        seg2.load_checkpoint(p1)
        assert seg2.state.sampler_state is not None
        r1 = seg2.step()
        r2 = seg2.step()
        p2 = tmp_path / f"nes_{method}_3.pt"
        seg2.save_checkpoint(p2)

        seg3 = _make()
        seg3.load_checkpoint(p2)
        r3 = seg3.step()

        seg_losses = [r0["loss"], r1["loss"], r2["loss"], r3["loss"]]
        cont_losses = [r["loss"] for r in cont_recs]
        assert seg_losses == cont_losses
        assert model_parameter_digest(seg3.family) == cont_digest

    # Legacy bare-dict sampler_state migration (missing 'kind') + seed mismatch rejection.
    ckpt_path = tmp_path / "nes_exact_1.pt"
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw["sampler_state"].pop("kind", None)
    legacy_path = tmp_path / "nes_legacy.pt"
    torch.save(raw, legacy_path)
    leg = Phase3NESRunner(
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
    leg.load_checkpoint(legacy_path)
    assert leg.state.sampler_state is not None

    wrong_seed = Phase3NESRunner(
        spec,
        H,
        seed=12,
        width=8,
        sets=1,
        n_tuples=8,
        n_chains=4,
        sweep_size=2,
        n_discard=2,
        action_method="exact",
    )
    with pytest.raises(ValueError, match="seed mismatch"):
        wrong_seed.load_checkpoint(ckpt_path)
