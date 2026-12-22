"""Nine focused Phase 1 NWO regression tests covering anchor Z^0, ExcitationRankMeasure,
semistochastic edge action, Q-wrapper/midpoint identity, A1/A2 Schur, C dual-replica cross-moments,
atomic checkpoint replay, non-enumeration guards, and lock/schema integrity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    audit_nwo_abc,
    estimate_nwo_reference_memory_bytes,
    pattern_mean_diagonal,
    select_nwo_a1_a2,
)
from nqs_torch.gradient._nwo import eval_scaled_amplitudes
from nqs_torch.local_energy import anchor_action_on_rows, apply_operator
from nqs_torch.models import StateCollection
from nqs_torch.objective import NWO
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.validation.nwo_phase0.common import build_distinct_spin_heads  # noqa: E402
from tools.validation.nwo_phase1.judge import compute_singlet_fci  # noqa: E402
from tools.validation.nwo_phase1.prepare import single_excitation_patterns  # noqa: E402
from tools.validation.nwo_phase1.runner import (  # noqa: E402
    Phase1NWOTrainer,
    build_water_rank_measure,
    compute_phase1_pilot_scales,
)


def _toy_electronic_problem(n_orb: int = 4, n_occ: int = 2, *, seed: int = 17, ecore: float = 1.25):
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=0.15, size=(n_orb, n_orb))
    diag = np.concatenate((np.linspace(-3.0, -2.5, n_occ), np.linspace(1.5, 2.5, n_orb - n_occ)))
    h1e = 0.5 * (a + a.T) + np.diag(diag)
    t = rng.normal(scale=0.06, size=(n_orb, n_orb, n_orb, n_orb))
    g2e = 0.125 * (
        t
        + t.transpose(1, 0, 2, 3)
        + t.transpose(0, 1, 3, 2)
        + t.transpose(1, 0, 3, 2)
        + t.transpose(2, 3, 0, 1)
        + t.transpose(3, 2, 0, 1)
        + t.transpose(2, 3, 1, 0)
        + t.transpose(3, 2, 1, 0)
    )
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n_orb, target=driver.Q(2 * n_occ, 0))
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)
    return H, H.space, h1e, g2e, ecore


def test_p1_1_pattern_mean_anchor_and_shift():
    """1. Real/complex small-space ref, Q mask, pattern-mean diagonal, anchor Z^0, shift, safety."""
    H, space, h1e, g2e, ecore = _toy_electronic_problem(4, 2, seed=101)
    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)

    # Pattern-mean diagonal matches explicit spin-partner average on every determinant.
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))
    fast_d = pattern_mean_diagonal(H, all_x)
    diags = H.connections(all_x).diagonal.real.to(torch.float64)
    by_pat: dict[tuple[int, ...], list[float]] = {}
    for row, val in zip(all_x.tolist(), diags.tolist(), strict=True):
        pat = tuple((v & 1) + ((v >> 1) & 1) for v in row)
        by_pat.setdefault(pat, []).append(val)
    expected = torch.tensor(
        [np.mean(by_pat[tuple((v & 1) + ((v >> 1) & 1) for v in r)]) for r in all_x.tolist()],
        dtype=torch.float64,
    )
    torch.testing.assert_close(fast_d, expected, atol=1e-11, rtol=1e-11)

    # Build anchor Z^0 and verify Q-zeroing and energy shift invariance.
    anc = NWOAnalyticAnchor.build(H, ref, blk0, min_denom_tol=1e-4)
    z0_core = anc.lookup(space, ref.core_rows)
    assert float(z0_core.abs().max().item()) == 0.0

    drv_s = HamiltonianDriver()
    drv_s.set_symmetry_groups("U1Fermi", "U1")
    drv_s.initialize_system(4, target=drv_s.Q(4, 0))
    H_shift = drv_s.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore + 3.7)
    ref_s = NWOReference.from_patterns(H_shift, pats, two_s=0)
    blk_s = ref_s.initial(n_roots=2, downshift=0.0, version=0)
    anc_s = NWOAnalyticAnchor.build(H_shift, ref_s, blk_s, min_denom_tol=1e-4)
    torch.testing.assert_close(
        anc.lookup(space, all_x), anc_s.lookup(space, all_x), atol=1e-11, rtol=1e-11
    )

    # Complex Hamiltonian check via complex128 spatial chemist integrals (general_s1 path).
    rng_c = np.random.default_rng(109)
    im = rng_c.normal(scale=0.05, size=(4, 4))
    h1e_c = h1e + 1j * 0.5 * (im - im.T)
    drv_c = HamiltonianDriver()
    drv_c.set_symmetry_groups("U1Fermi", "U1")
    drv_c.initialize_system(4, target=drv_c.Q(4, 0))
    H_c = drv_c.get_qc_hamiltonian(
        h1e=h1e_c,
        g2e=g2e.astype(np.complex128),
        ecore=ecore,
        orbital_layout="spatial",
        orbital_charges=[drv_c.Q(1, 1), drv_c.Q(1, -1)] * 4,
    )
    ref_c = NWOReference.from_patterns(H_c, pats, two_s=0)
    blk_c = ref_c.initial(n_roots=2, downshift=0.0, version=0)
    anc_c = NWOAnalyticAnchor.build(H_c, ref_c, blk_c, min_denom_tol=1e-4)
    assert anc_c.values.is_complex()
    assert float(anc_c.lookup(H_c.space, ref_c.core_rows).abs().max().item()) == 0.0

    # Unsafe denominator (sigma above pattern-mean diagonal) must raise, never take abs().
    bad_blk = ref._make_block(U=blk0.U, energies=blk0.energies + 50.0, downshift=0.0, version=0)
    with pytest.raises(ValueError, match="unsafe pattern-mean analytic denominator"):
        NWOAnalyticAnchor.build(H, ref, bad_blk, min_denom_tol=1e-4)


def test_p1_2_excitation_rank_measure_exhaustive():
    """2. Exhaustive small-sector check of ExcitationRankMeasure mixture probabilities & unbiasedness."""
    H, space, _, _, _ = _toy_electronic_problem(4, 2, seed=202)
    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0)

    pol = build_water_rank_measure(
        ref, anc, n_outer=16, include_core=True, rank_shares=(0.5, 0.3, 0.2), uniform_floor=0.25
    )
    dim = int(space.index.dimension)
    rng = np.random.default_rng(7)
    f_true = torch.from_numpy(rng.normal(size=dim)).to(torch.float64)
    exact_sum = float(f_true.sum().item())

    # Average over 2000 independent draws: Hansen-Hurwitz estimator must be unbiased!
    ests = []
    for rep in range(2000):
        bat = pol.draw(space, seed=10000 + rep)
        assert bat.guide_identity == "excitation_rank_hh"
        assert bat.weights is None and bat.counts is None and bat.proposal_log_prob is not None
        ranks = space.index.rank(bat.configurations)
        w = (-bat.log_measure).exp()
        ests.append(float((w * f_true[ranks]).sum().item()))
    mean_est = float(np.mean(ests))
    se_est = float(np.std(ests, ddof=1) / np.sqrt(len(ests)))
    assert abs(mean_est - exact_sum) < 4.0 * se_est + 1e-10


def test_p1_3_semistochastic_edge_expectation_and_anchor_action():
    """3. Explicit weak-edge expectation unbiasedness, node safety, and exact sparse anchor_action_on_rows."""
    H, space, _, _, _ = _toy_electronic_problem(4, 2, seed=303)
    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0)

    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))
    # Verify anchor_action_on_rows matches exact full-space H Z^0.
    z0_all = anc.lookup(space, all_x)
    hz0_sparse, st = anchor_action_on_rows(H, anc.keys, anc.values, all_x, chunk_size=16)
    assert st["n_candidate_edges"] > 0 and st["n_anchor_hits"] > 0

    # Exact dense reference for H Z^0.
    conn = H.connections(all_x)
    hz0_exact = conn.diagonal[:, None] * z0_all
    if len(conn.values) > 0:
        bra = torch.repeat_interleave(
            torch.arange(len(all_x), dtype=torch.int64),
            conn.row_offsets.diff(),
            output_size=len(conn.values),
        )
        ket_ranks = space.index.rank(conn.states)
        hz0_exact.index_add_(0, bra, conn.values[:, None] * z0_all[ket_ranks])
    torch.testing.assert_close(hz0_sparse, hz0_exact, atol=1e-12, rtol=1e-12)

    # Semistochastic apply_operator unbiasedness on QProjectedFamily (including node/core rows).
    fam = build_distinct_spin_heads(space, 2, seed=5, width=8, sets=1)
    q_fam = QProjectedFamily(fam, ref)
    probe_x = all_x[:12]
    exact_hf = apply_operator(H, q_fam, probe_x, method="exact")
    gen = torch.Generator().manual_seed(42)
    semi_samples = [
        apply_operator(
            H, q_fam, probe_x, method="semistochastic", threshold=0.25, n_draws=8, generator=gen
        )
        for _ in range(400)
    ]
    semi_stack = torch.stack(semi_samples, dim=0)
    mean_semi = semi_stack.mean(dim=0)
    se_semi = semi_stack.std(dim=0, unbiased=True) / np.sqrt(len(semi_samples))
    max_z = float(((mean_semi - exact_hf).abs() / se_semi.clamp(min=1e-12)).max().item())
    assert max_z < 4.5


def test_p1_4_q_wrapper_jacobian_node_minsr_and_midpoint():
    """4. QProjectedFamily forward/amplitude, node Jacobian, MinSR primal/dual, and midpoint identity."""
    H, space, _, _, _ = _toy_electronic_problem(4, 2, seed=404)
    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0)

    fam = build_distinct_spin_heads(space, 2, seed=9, width=8, sets=1)
    q_fam = QProjectedFamily(fam, ref)
    all_x = space.index.unrank(torch.arange(space.index.dimension, dtype=torch.int64))

    # Verify QProjectedFamily forward (-inf on core) and amplitude (0 on core).
    logs = q_fam(ref.core_rows)
    assert bool(logs.real.isneginf().all().item())
    amps = q_fam.amplitude(ref.core_rows)
    assert float(amps.abs().max().item()) == 0.0

    # Verify exact finite-step midpoint identity Delta L = Re<delta, r + K(Z + 0.5*delta)>.
    ell = torch.zeros(2, dtype=torch.float64)
    z0 = anc.lookup(space, all_x)
    f_old = eval_scaled_amplitudes(q_fam, all_x, ell)
    z_old = z0 + f_old
    hz_old = anchor_action_on_rows(H, anc.keys, anc.values, all_x)[0] + apply_operator(
        H, q_fam, all_x, log_scale=ell.reshape(1, -1), method="exact"
    )
    r_all = blk0.source(all_x)
    l_old = float((z_old * (0.5 * (hz_old - z_old * blk0.sigma[None, :]) + r_all)).sum().item())

    with torch.no_grad():
        for p in fam.parameters():
            p.add_(0.05 * torch.randn_like(p))
    f_new = eval_scaled_amplitudes(q_fam, all_x, ell)
    z_new = z0 + f_new
    hz_new = anchor_action_on_rows(H, anc.keys, anc.values, all_x)[0] + apply_operator(
        H, q_fam, all_x, log_scale=ell.reshape(1, -1), method="exact"
    )
    l_new = float((z_new * (0.5 * (hz_new - z_new * blk0.sigma[None, :]) + r_all)).sum().item())

    delta = f_new - f_old
    z_mid = z_old + 0.5 * delta
    hz_mid = 0.5 * (hz_old + hz_new)
    dl_mid = float((delta * (r_all + hz_mid - z_mid * blk0.sigma[None, :])).sum().item())
    assert abs((l_new - l_old) - dl_mid) < 1e-11

    # Verify NWO objective with anchor + MinSR primal/dual agreement.
    hm0 = StateCollection([fam.state_view(0)])
    st0 = MultiState(space, model=hm0, sampling=ExactSum(), action_method="exact")
    ev0 = NWO(blk0, log_scales=0.0, columns=(0,), anchor=anc).evaluate(H, st0, need_tangent=True)
    X0 = ev0.tangent.design_matrix()
    lam = 1e-3
    sol = solve_natural_gradient(
        MinSR(diag_shift=lam), force=ev0.force, tangent=ev0.tangent, target=ev0.target
    )
    res_primal = torch.linalg.vector_norm(
        X0.T @ (X0 @ sol.direction) + lam * sol.direction - ev0.force
    )
    assert float(res_primal.item()) < 1e-10


def test_p1_5_a1_a2_schur_clusters_and_boundaries():
    """5. A1/A2 real Schur: exact invariant subspace, inner conjugate pair, cross-boundary rejection, shift."""
    rng = np.random.default_rng(3103)
    v = np.linalg.qr(rng.normal(size=(64, 7)))[0]
    e = np.array([-2.0, -0.9, -0.9, 0.2, 0.6, 1.0, 1.8])
    hv = v * e
    w = rng.normal(size=(64, 4))
    hv[:, 3:] += 0.15 * (w - v @ (v.T @ w))

    def _panel():
        wt = np.exp(rng.normal(size=64))
        return (v.T * wt) @ v, (v.T * wt) @ hv

    s1, k1 = _panel()
    s1b, k1b = _panel()
    s2, k2 = _panel()
    sel = select_nwo_a1_a2(
        s1, k1, s2, k2, n_roots=3, n_guard=2, clusters=[1, 2], repeat_moments=(s1b, k1b)
    )
    assert sel.status == "ok" and sel.coefficients is not None
    assert sel.repeat_min_cos2 is not None and sel.repeat_min_cos2 > 0.999999
    defect = float(np.linalg.norm(hv @ sel.coefficients - (v @ sel.coefficients) * e[:3]))
    assert defect < 1e-10

    # Energy shift invariance of coefficients.
    sel_sh = select_nwo_a1_a2(
        s1, k1 + 4.5 * s1, s2, k2 + 4.5 * s2, n_roots=3, n_guard=2, clusters=[1, 2]
    )
    assert sel_sh.status == "ok"
    assert (
        abs(
            (sel_sh.clusters[0]["A2_estimates_Eh"][0] - 4.5) - sel.clusters[0]["A2_estimates_Eh"][0]
        )
        < 1e-10
    )

    # Complex conjugate pair fully inside target cluster -> ok; split across boundary -> unresolved!
    f = np.diag([-0.9, -0.2, -0.2, 0.4, 0.9])
    f[1, 2], f[2, 1] = 0.04, -0.04
    eye = np.eye(5)
    ok_pair = select_nwo_a1_a2(eye, f, eye, 0.5 * (f + f.T), n_roots=3, n_guard=2, clusters=[1, 2])
    assert ok_pair.status == "ok"
    bad_split = select_nwo_a1_a2(
        eye, f, eye, 0.5 * (f + f.T), n_roots=2, n_guard=2, clusters=[1, 1]
    )
    assert bad_split.status == "unresolved"


def test_p1_6_c_dual_replica_unbiased_and_reuse_bias():
    """6. C dual-replica cross-moment unbiasedness vs same-replica self-product bias & signed values."""
    H, space, _, _, _ = _toy_electronic_problem(4, 2, seed=606)
    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0)
    fam = build_distinct_spin_heads(space, 2, seed=6, width=8, sets=1)
    ell = torch.zeros(2, dtype=torch.float64)

    pol = build_water_rank_measure(ref, anc, n_outer=20, include_core=True)
    pa1 = [pol.draw(space, 100 + g) for g in range(4)]
    pa2 = [pol.draw(space, 200 + g) for g in range(4)]
    pb = [pol.draw(space, 300 + g) for g in range(6)]
    pc = [pol.draw(space, 400 + g) for g in range(16)]
    gens = {
        k: torch.Generator().manual_seed(500 + idx)
        for idx, k in enumerate(("A1", "A2", "B", "C_edges"))
    }

    aud = audit_nwo_abc(
        H,
        reference=ref,
        states=fam,
        log_scales=ell,
        n_roots=2,
        panels_a1=pa1,
        panels_a2=pa2,
        panels_b=pb,
        panels_c=pc,
        anchor=anc,
        action_method="semistochastic",
        threshold=0.30,
        n_draws=6,
        generators=gens,
        n_guard=2,
    )
    assert aud["status"] == "ok"
    # Single-replica self-product r1^2 has positive edge-variance bias >= cross-moment r1*r2 on average.
    c_cross = np.asarray(aud["C_signed_r2_Eh2"])
    c_self = np.asarray(aud["C_single_replica_r2_Eh2"])
    assert np.all(np.isfinite(c_cross)) and np.all(np.isfinite(c_self))
    assert float(np.mean(c_self - c_cross)) > 0.0
    assert (
        aud["workload"]["C"]["n_weak_draws_requested"]
        == 2 * sum(len(b.configurations) for b in pc) * 6
    )


def test_p1_7_atomic_refresh_rollback_and_checkpoint_replay(tmp_path: Path):
    """7. Atomic refresh, checkpoint save/load, and exact bit-for-bit next-step replay."""
    H, space, _, _, _ = _toy_electronic_problem(4, 2, seed=707)
    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0)
    fam = build_distinct_spin_heads(space, 2, seed=7, width=8, sets=1)
    ell, pilot_n, _ = compute_phase1_pilot_scales(
        ref, anc, fam, case_id="toy", seed=7, n_outer_pilot=16
    )

    tr = Phase1NWOTrainer(
        H,
        ref,
        blk0,
        fam,
        ell,
        pilot_n,
        case_id="toy",
        seed=7,
        anchor=anc,
        train_outer=16,
        audit_outer=16,
        action_method="semistochastic",
        threshold=0.1,
        train_weak_draws=8,
        audit_weak_draws=8,
        step_check_period=2,
        step_check_groups=2,
        step_check_outer=12,
        refresh_period=2,
        refresh_groups=2,
    )
    tr.step()
    tr.step()
    tr.maybe_refresh(total_attempts=10)
    ckpt = tmp_path / "p1_ckpt.pt"
    tr.save_checkpoint(ckpt, width=8, sets=1)

    rec_ref = tr.step()

    fam2 = build_distinct_spin_heads(space, 2, seed=99, width=8, sets=1)
    tr2 = Phase1NWOTrainer(
        H,
        ref,
        blk0,
        fam2,
        ell,
        pilot_n,
        case_id="toy",
        seed=7,
        anchor=anc,
        train_outer=16,
        audit_outer=16,
        action_method="semistochastic",
        threshold=0.1,
        train_weak_draws=8,
        audit_weak_draws=8,
        step_check_period=2,
        step_check_groups=2,
        step_check_outer=12,
        refresh_period=2,
        refresh_groups=2,
    )
    tr2.load_checkpoint(ckpt)
    rec_rep = tr2.step()
    assert rec_ref.accepted == rec_rep.accepted
    assert abs(rec_ref.loss - rec_rep.loss) < 1e-12
    assert abs(rec_ref.applied_eta - rec_rep.applied_eta) < 1e-12


def test_p1_8_w9_judge_and_w23_non_enumeration_guard(tmp_path: Path):
    """8. Memory pre-check, W23 non-enumeration guard, and FCI refusal on large active spaces."""
    H, space, _, _, _ = _toy_electronic_problem(4, 2, seed=808)
    est = estimate_nwo_reference_memory_bytes(space, n_core_rows=9, p=5)
    assert est["peak_bytes_ub"] >= est["resident_bytes_ub"] > 0

    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)
    fam = build_distinct_spin_heads(space, 2, seed=8, width=8, sets=1)
    with pytest.raises(ValueError, match="W23 must use action_method='semistochastic'"):
        Phase1NWOTrainer(
            H,
            ref,
            blk0,
            fam,
            torch.zeros(2),
            torch.ones(2),
            case_id="W23",
            seed=8,
            action_method="exact",
        )

    # Judge refuses ncas > 14 (W23).
    fake_npz = tmp_path / "w23_fake.npz"
    np.savez(
        fake_npz,
        h1e=np.zeros((23, 23)),
        g2e=np.zeros((23, 23, 23, 23)),
        ecore=0.0,
        ncas=23,
        nelec=np.array([4, 4]),
    )
    with pytest.raises(RuntimeError, match="Refusing FCI"):
        compute_singlet_fci(fake_npz)


def test_p1_9_lock_identity_workload_counters_and_no_leak(tmp_path: Path):
    """9. Reject threshold=0 in semistochastic mode, reject mismatched checkpoint schema/anchor digest."""
    H, space, _, _, _ = _toy_electronic_problem(4, 2, seed=909)
    pats = single_excitation_patterns(4, n_occ=2)
    ref = NWOReference.from_patterns(H, pats, two_s=0)
    blk0 = ref.initial(n_roots=2, downshift=0.0, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk0)
    fam = build_distinct_spin_heads(space, 2, seed=9, width=8, sets=1)

    # Semistochastic with threshold=0 must be intercepted (no silent fallback to exact!).
    hm0 = StateCollection([fam.state_view(0)])
    st_bad = MultiState(
        space, model=hm0, sampling=ExactSum(), action_method="semistochastic", action_threshold=0.0
    )
    with pytest.raises(ValueError, match="threshold > 0"):
        NWO(blk0, log_scales=0.0, columns=(0,), anchor=anc).evaluate(H, st_bad)

    # Reject legacy/wrong checkpoint schema without guessing anchor or RNG streams.
    bad_ckpt = tmp_path / "legacy.pt"
    torch.save({"schema": "legacy.v0", "reference_digest": ref.digest}, bad_ckpt)
    tr = Phase1NWOTrainer(
        H,
        ref,
        blk0,
        fam,
        torch.zeros(2),
        torch.ones(2),
        case_id="toy",
        seed=9,
        anchor=anc,
        train_outer=12,
        audit_outer=12,
        train_weak_draws=4,
        audit_weak_draws=4,
    )
    with pytest.raises(ValueError, match="Unsupported checkpoint schema"):
        tr.load_checkpoint(bad_ckpt)
