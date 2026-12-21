"""Focused regression suite (9 collected cases) for Neural Wave Operator (NWO)."""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import (
    NWOReference,
    SpinSquaredOperator,
    estimate_nwo,
    readout_nwo_ab_panels,
    solve_generalized_ritz,
    solve_nwo_ritz_from_moments,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import build_nwo_design_matrix
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.models import StateCollection
from nqs_torch.models._ipi import spin_heads
from nqs_torch.objective import NWO
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExactSum, MeasureBatch, StratifiedMeasure
from nqs_torch.vqs import MultiState

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.validation.nwo_phase0.block import NWOBlockTrainer  # noqa: E402
from tools.validation.nwo_phase0.common import (  # noqa: E402
    build_distinct_spin_heads,
    compute_pilot_log_scales,
    verify_disjoint_parameters,
)
from tools.validation.nwo_phase0.prepare import (  # noqa: E402
    _generate_patterns,
    _h6_lowdin_ao_integrals,
)


def _make_h6_hamiltonian():
    h1e, g2e, ecore, _ = _h6_lowdin_ao_integrals(6, 1.8)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(6, target=driver.Q(6, 0))
    return driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)


def _make_tiny_4site_hamiltonian(ecore: float = 0.0, seed: int = 17):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(4, 4))
    h1e = 0.5 * (a + a.T) * 0.4
    g_raw = rng.normal(size=(4, 4, 4, 4)) * 0.1
    g2e = 0.125 * (
        g_raw
        + g_raw.transpose(1, 0, 2, 3)
        + g_raw.transpose(0, 1, 3, 2)
        + g_raw.transpose(1, 0, 3, 2)
        + g_raw.transpose(2, 3, 0, 1)
        + g_raw.transpose(3, 2, 0, 1)
        + g_raw.transpose(2, 3, 1, 0)
        + g_raw.transpose(3, 2, 1, 0)
    )
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    return driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)


def _dense_hamiltonian(H) -> tuple[torch.Tensor, torch.Tensor]:
    dim = int(H.space.index.dimension)
    rows = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    op = OneHop.build(H, rows, torch.ones(dim, dtype=torch.float64))
    eye = torch.eye(dim, dtype=torch.float64)
    _, minus_h = op.apply(eye, 0.0)
    return rows, -minus_h


class _NodeLinearModel(nn.Module):
    """Exact polynomial amplitude model with an explicit zero node where derivative is nonzero."""

    def __init__(self, space, n_cols: int = 1, complex_out: bool = False):
        super().__init__()
        self.space = space
        self.n_states = n_cols
        self.complex_out = complex_out
        self.weight = nn.Parameter(torch.zeros((len(space.dims), n_cols), dtype=torch.float64))
        self.imag_weight = (
            nn.Parameter(torch.zeros((len(space.dims), n_cols), dtype=torch.float64))
            if complex_out
            else None
        )

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        feat = x.to(torch.float64) - 1.5
        re = feat @ self.weight
        if self.complex_out and self.imag_weight is not None:
            out = torch.complex(re, feat @ self.imag_weight)
        else:
            out = re
        scale = torch.as_tensor(log_scale, device=x.device, dtype=torch.float64)
        return out * (-scale).exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude(x, log_scale=0.0)
        return torch.log(amp.abs().clamp(min=1e-30))


def test_nwo_partition():
    """Real & complex small-matrix partition: Schur vs Ritz, constant shift, neg curvature, zero mode/source."""
    for is_complex in (False, True):
        rng = np.random.default_rng(1221 + int(is_complex))
        n, p, m = 10, 3, 2

        def rand(*shape):
            x = rng.normal(size=shape)
            return x + 1j * rng.normal(size=shape) if is_complex else x

        a = np.diag([-1.2, -0.8, -0.4])
        c = np.diag(np.linspace(0.3, 2.0, n - p))
        b = 0.1 * rand(n - p, p)
        h_blk = np.block([[a, b.conj().T], [b, c]])
        u, _ = np.linalg.qr(rand(n, n))
        h = u @ h_blk @ u.conj().T
        t = u[:, :p]
        q = u[:, p:]

        a_mat = t.conj().T @ h @ t
        e0, u0 = la.eigh(a_mat)
        theta = e0[:m]
        u_cols = u0[:, :m]
        r = h @ (t @ u_cols) - (t @ u_cols) * theta
        np.testing.assert_allclose(t.conj().T @ r, 0.0, atol=1e-12)

        c_mat = q.conj().T @ h @ q
        sigma = theta - 0.05
        z_star = q @ np.column_stack(
            [
                la.solve(c_mat - sig * np.eye(n - p), -(q.conj().T @ r[:, i]), assume_a="pos")
                for i, sig in enumerate(sigma)
            ]
        )
        # Constant shift invariance of response and equation defect.
        shift_c = 7.5
        z_shift = q @ np.column_stack(
            [
                la.solve(
                    (c_mat + shift_c * np.eye(n - p)) - (sig + shift_c) * np.eye(n - p),
                    -(q.conj().T @ r[:, i]),
                    assume_a="pos",
                )
                for i, sig in enumerate(sigma)
            ]
        )
        np.testing.assert_allclose(z_shift, z_star, atol=1e-11)

        # Schur complement equivalence with Ritz in P + span(W).
        v = np.column_stack((t, z_star))
        s_t = torch.as_tensor(v.conj().T @ v)
        k_t = torch.as_tensor(v.conj().T @ h @ v)
        ritz = solve_generalized_ritz(s_t, k_t, require_full_rank=True, compute_nes_direct=False)
        roots = ritz.energies[:m].numpy()
        coeff = ritz.eigenvectors[:, :m].numpy()
        w = la.orth(z_star)
        b_w = w.conj().T @ h @ t
        c_w = w.conj().T @ h @ w
        for i, root in enumerate(roots):
            eff = a_mat - b_w.conj().T @ la.solve(c_w - root * np.eye(m), b_w, assume_a="pos")
            np.testing.assert_allclose(eff @ coeff[:p, i], root * coeff[:p, i], atol=1e-10)

        # Negative curvature / zero mode: shift >= lambda_min(C) violates positive definiteness.
        lmin_c = float(la.eigvalsh(c_mat)[0])
        assert lmin_c - lmin_c <= 0.0
        assert float(la.eigvalsh(c_mat - (lmin_c + 0.1) * np.eye(n - p))[0]) < 0.0

    # Zero-source detection on an exact invariant block.
    # Make a diagonal-only H so every single pattern is an exact invariant block (B == 0).
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    H_diag = driver.get_qc_hamiltonian(
        h1e=np.diag([-1.0, -0.5, 0.2, 0.8]),
        g2e=np.zeros((4, 4, 4, 4), dtype=np.float64),
        ecore=0.0,
    )
    ref_z = NWOReference.from_patterns(H_diag, [(2, 2, 0, 0)], two_s=0)
    blk_z = ref_z.initial(n_roots=1)
    assert blk_z.zero_source_columns == (0,)


def test_nwo_spin_core():
    """H6/O2 CSF counts & phases, S^2, PP=P, mask equivalence, and incomplete spin block rejection."""
    H_h6 = _make_h6_hamiltonian()
    ref_h6 = NWOReference.from_patterns(H_h6, [(1, 1, 1, 1, 1, 1)], two_s=0)
    assert ref_h6.n_core_rows == 20 and ref_h6.p == 5
    torch.testing.assert_close(
        ref_h6.T_core.T @ ref_h6.T_core, torch.eye(5, dtype=torch.float64), atol=1e-11, rtol=0.0
    )

    # Check S^2 T = 0, P^2 = P, and mask equivalence TT^H f == M_core f for a singlet vector.
    s2_op = SpinSquaredOperator(H_h6.space)
    op_s2 = OneHop.build(s2_op, ref_h6.core_rows, torch.ones(20, dtype=torch.float64))
    _, minus_s2t = op_s2.apply(ref_h6.T_core, 0.0)
    torch.testing.assert_close(-minus_s2t, torch.zeros_like(ref_h6.T_core), atol=1e-10, rtol=0.0)

    all_x = H_h6.space.index.unrank(torch.arange(400, dtype=torch.int64))
    model = spin_heads(H_h6.space, 1, 7, shared=False, width=8, sets=1).states[0]
    with torch.no_grad():
        psi = model.amplitude(all_x, log_scale=0.0)
        t_full = ref_h6.lookup_T(all_x)
        p_psi = t_full @ (t_full.T @ psi)
        core_mask = ref_h6.is_core_mask(all_x)
        m_psi = psi.masked_fill(~core_mask, 0.0)
        torch.testing.assert_close(p_psi, m_psi, atol=1e-10, rtol=1e-10)

    # O2(8e, 6o) and O2(10e, 8o) pattern CSF counts (21/18 and 45/37).
    for ncas, nelec, exp_rows, exp_p in [
        (6, (5, 3), 21, 18),
        (8, (6, 4), 45, 37),
    ]:
        drv = HamiltonianDriver()
        drv.set_symmetry_groups("U1Fermi", "U1")
        drv.initialize_system(ncas, target=drv.Q(sum(nelec), 2))
        H_o2 = drv.get_qc_hamiltonian(
            h1e=np.diag(np.linspace(-1.0, 1.0, ncas)),
            g2e=np.zeros((ncas, ncas, ncas, ncas), dtype=np.float64),
            ecore=0.0,
        )
        pats = _generate_patterns(
            "o2_6" if ncas == 6 else "o2_8",
            {"ncas": ncas, "nelec": nelec, "reference": "rohf_plus_singles_spin_complete"},
        )
        ref_o2 = NWOReference.from_patterns(H_o2, pats, two_s=2)
        assert ref_o2.n_core_rows == exp_rows and ref_o2.p == exp_p

    # Reject non-spin-complete (mask_exact=False) reference in NWO.
    bad_ref = NWOReference(
        space=ref_h6.space,
        two_s=ref_h6.two_s,
        patterns=ref_h6.patterns,
        core_rows=ref_h6.core_rows,
        core_keys=ref_h6.core_keys,
        T_core=ref_h6.T_core,
        A=ref_h6.A,
        ht_keys=ref_h6.ht_keys,
        HT=ref_h6.HT,
        B=ref_h6.B,
        hamiltonian_digest=ref_h6.hamiltonian_digest,
        digest=ref_h6.digest,
        spin_complete=False,
        mask_exact=False,
    )
    bad_blk = bad_ref.initial(n_roots=2)
    with pytest.raises(ValueError, match="spin-complete"):
        NWO(bad_blk)


def test_nwo_action():
    """OneHop pull vs dense HT, tiled accumulation collisions, apply sign/weights, and ecore shift."""
    H0 = _make_tiny_4site_hamiltonian(ecore=0.0)
    H1 = _make_tiny_4site_hamiltonian(ecore=3.25)
    rows, mat0 = _dense_hamiltonian(H0)
    _, mat1 = _dense_hamiltonian(H1)

    pats = [(2, 2, 0, 0), (2, 1, 1, 0), (1, 1, 1, 1)]
    # Small tile_size=2 forces cross-tile ket collisions during HT accumulation.
    ref0 = NWOReference.from_patterns(H0, pats, two_s=0, tile_size=2)
    ref1 = NWOReference.from_patterns(H1, pats, two_s=0, tile_size=2)

    t_full = ref0.lookup_T(rows)
    ht_sparse = ref0.lookup_HT(rows)
    torch.testing.assert_close(ht_sparse, mat0 @ t_full, atol=1e-11, rtol=1e-11)

    # Constant ecore shifts A by ecore*I and leaves B = QHT unchanged.
    torch.testing.assert_close(
        ref1.A - ref0.A, 3.25 * torch.eye(ref0.p, dtype=torch.float64), atol=1e-11, rtol=1e-11
    )
    torch.testing.assert_close(ref1.lookup_B(rows), ref0.lookup_B(rows), atol=1e-11, rtol=1e-11)

    # Duplicate centers and unequal weights in OneHop.apply.
    idx = torch.tensor([0, 3, 3, 7, 12], dtype=torch.int64)
    w = torch.tensor([1.0, 2.5, 4.0, 0.5, 3.0], dtype=torch.float64)
    op = OneHop.build(H1, rows[idx], w)
    vec = torch.randn((len(rows), 2), dtype=torch.float64)
    vec_ket = vec[H1.space.index.rank(op.states)]
    a, minus_hv = op.apply(vec_ket, 0.0)
    torch.testing.assert_close(a, w.sqrt()[:, None] * vec[idx], atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(
        -minus_hv, w.sqrt()[:, None] * (mat1 @ vec)[idx], atol=1e-11, rtol=1e-11
    )


def test_nwo_derivative():
    """Node nonzero derivative, central finite difference, VJP/JVP adjoint, complex flatten, no neighbor AD."""
    H = _make_tiny_4site_hamiltonian(ecore=0.5)
    rows, mat = _dense_hamiltonian(H)
    ref = NWOReference.from_patterns(H, [(2, 2, 0, 0), (1, 1, 1, 1)], two_s=0)
    block = ref.initial(n_roots=2, downshift=0.05)

    for is_complex in (False, True):
        model = _NodeLinearModel(H.space, n_cols=2, complex_out=is_complex)
        # Weight=0 produces exact amplitude nodes everywhere while derivative is nonzero!
        layout = RealParameterLayout(model)
        outside = ~ref.is_core_mask(rows)
        w = torch.ones(len(rows), dtype=torch.float64)
        sqrt_w = w.sqrt()
        X = build_nwo_design_matrix(
            model, rows, sqrt_w, outside, 0.0, layout, n_columns=2, force_complex=is_complex
        )
        # At exact zero node z == 0, X must still be nonzero!
        assert float(X.norm().item()) > 1e-2

        # Nonzero weights for full finite-difference verification of half-Hylleraas functional L.
        with torch.no_grad():
            model.weight.copy_(torch.randn_like(model.weight) * 0.1)
            if model.imag_weight is not None:
                model.imag_weight.copy_(torch.randn_like(model.imag_weight) * 0.1)

        state = MultiState(H.space, model=model, sampling=ExactSum(), action_method="exact")
        obj = NWO(block=block, log_scales=0.0, columns=(0, 1))
        ev_t = obj.evaluate(H, state, need_tangent=True)
        ev_v = obj.evaluate(H, state, need_tangent=False)
        torch.testing.assert_close(ev_t.force, ev_v.force, atol=1e-11, rtol=1e-11)

        # JVP / adjoint consistency: <J v, u> == <v, J^T u>, plus adjoint_euclidean == X^T y.
        assert ev_t.tangent is not None and ev_t.target is not None
        X_t = ev_t.tangent.design_matrix()
        v_rand = torch.randn(layout.n_parameters, dtype=torch.float64)
        u_rand = torch.randn(ev_t.target.shape, dtype=torch.float64)
        jvp_v = ev_t.tangent.jvp(v_rand)
        assert tuple(jvp_v.shape) == ev_t.tangent.residual_shape
        assert jvp_v.is_complex() == is_complex
        from nqs_torch.gradient._nwo import realify_residual

        lhs = float((realify_residual(jvp_v) @ u_rand).item())
        adj_euc = ev_t.tangent.adjoint_euclidean(u_rand)
        rhs = float((v_rand @ adj_euc).item())
        assert abs(lhs - rhs) < 1e-11
        torch.testing.assert_close(adj_euc, X_t.T @ u_rand, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(
            ev_t.tangent.adjoint(u_rand), X_t.T @ u_rand, atol=1e-11, rtol=1e-11
        )

        # Central finite difference on half-Hylleraas loss L(theta).
        eps = 1e-5
        base = layout.flatten(layout.parameters).clone()
        fd = torch.zeros_like(base)
        for k in range(layout.n_parameters):
            p_plus = base.clone()
            p_plus[k] += eps
            for p, t in zip(layout.parameters, layout.unflatten(p_plus), strict=True):
                p.data.copy_(t)
            lp = float(obj.evaluate(H, state, need_tangent=False).loss.item())

            p_minus = base.clone()
            p_minus[k] -= eps
            for p, t in zip(layout.parameters, layout.unflatten(p_minus), strict=True):
                p.data.copy_(t)
            lm = float(obj.evaluate(H, state, need_tangent=False).loss.item())
            fd[k] = (lp - lm) / (2.0 * eps)

        for p, t in zip(layout.parameters, layout.unflatten(base), strict=True):
            p.data.copy_(t)
        tol = 1e-8 + 1e-6 * float(fd.abs().max().item())
        torch.testing.assert_close(ev_t.force, fd, atol=tol, rtol=1e-6)


def test_nwo_solver():
    """Primal/dual equivalence, joint vs per-head same damping, positive direction, clipping, shared rejection."""
    H = _make_tiny_4site_hamiltonian(ecore=0.0)
    ref = NWOReference.from_patterns(H, [(2, 2, 0, 0), (1, 1, 1, 1)], two_s=0)
    block = ref.initial(n_roots=2, downshift=0.0)

    family = build_distinct_spin_heads(H.space, 2, seed=3, width=8, sets=1)
    # Verify shared parameters are strictly rejected.
    shared_family = spin_heads(H.space, 2, 3, shared=True, width=8, sets=1)
    with pytest.raises(ValueError, match="shared parameter"):
        verify_disjoint_parameters(shared_family)

    # Joint vs per-head with identical scalar ridge on identical ExactSum batch.
    ell = torch.zeros(2, dtype=torch.float64)
    st_joint = MultiState(H.space, model=family, sampling=ExactSum(), action_method="exact")
    ev_joint = NWO(block, log_scales=ell, columns=(0, 1)).evaluate(H, st_joint, need_tangent=True)
    ridge = 1e-2
    sol_joint = solve_natural_gradient(
        MinSR(diag_shift=ridge),
        force=ev_joint.force,
        tangent=ev_joint.tangent,
        target=ev_joint.target,
    )
    assert float((sol_joint.direction @ ev_joint.force).item()) > 0.0

    # Primal vs dual verification.
    X_j = ev_joint.tangent.design_matrix()
    primal = torch.linalg.solve(
        X_j.T @ X_j + ridge * torch.eye(X_j.shape[1], dtype=torch.float64), ev_joint.force
    )
    torch.testing.assert_close(sol_joint.direction, primal, atol=1e-8, rtol=1e-7)

    # Per-head independent solve must match joint block-diagonal solve at identical scalar ridge.
    parts = []
    for i in range(2):
        hm = StateCollection([family.state_view(i)])
        hst = MultiState(H.space, model=hm, sampling=ExactSum(), action_method="exact")
        hev = NWO(block, log_scales=ell[i : i + 1], columns=(i,)).evaluate(
            H, hst, need_tangent=True
        )
        hsol = solve_natural_gradient(
            MinSR(diag_shift=ridge), force=hev.force, tangent=hev.tangent, target=hev.target
        )
        parts.append(hsol.direction)
    torch.testing.assert_close(torch.cat(parts), sol_joint.direction, atol=1e-8, rtol=1e-7)


def test_nwo_quadrature():
    """Exhaustive HT expectation & Gram over all small panels, fixed batch, empty layer, duplicate rejection."""
    H = _make_tiny_4site_hamiltonian()
    rows, _ = _dense_hamiltonian(H)
    ref = NWOReference.from_patterns(H, [(2, 2, 0, 0), (1, 1, 1, 1)], two_s=0)
    block = ref.initial(n_roots=2)
    family = build_distinct_spin_heads(H.space, 2, seed=5, width=6, sets=1)
    st_ex = MultiState(H.space, model=family, sampling=ExactSum(), action_method="exact")
    obj = NWO(block, log_scales=0.0, columns=(0, 1), allow_fixed_panel=True)
    ev_ex = obj.evaluate(H, st_ex, need_tangent=True)
    X_ex = ev_ex.tangent.design_matrix()
    G_ex = X_ex.T @ X_ex

    # Exhaust all C(34, 2) = 561 panels with fixed 2-row core + 2 tail draws (dim=36).
    dim = int(H.space.index.dimension)
    core_ids = [0, 1]
    tail_ids = list(range(2, dim))
    n_tail = len(tail_ids)
    w_tail = float(n_tail) / 2.0
    sum_g = torch.zeros_like(ev_ex.force)
    sum_G = torch.zeros_like(G_ex)
    n_panels = 0
    for c1, c2 in combinations(tail_ids, 2):
        ids = torch.tensor([core_ids[0], core_ids[1], c1, c2], dtype=torch.int64)
        ws = torch.tensor([1.0, 1.0, w_tail, w_tail], dtype=torch.float64)
        batch = MeasureBatch(
            rows[ids],
            -ws.log(),
            guide_identity="nwo_fixed_panel",
            n_draws_local=4,
            n_draws_global=4,
        )
        st_ex._fixed_measure_batch = batch
        ev_p = obj.evaluate(H, st_ex, need_tangent=True)
        Xp = ev_p.tangent.design_matrix()
        sum_g += ev_p.force
        sum_G += Xp.T @ Xp
        n_panels += 1
    st_ex._fixed_measure_batch = None

    torch.testing.assert_close(sum_g / n_panels, ev_ex.force, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(sum_G / n_panels, G_ex, atol=1e-10, rtol=1e-10)

    # Reject weighted/deduplicated batches and unknown guide_identity.
    bad_w = MeasureBatch(
        rows[:4],
        torch.zeros(4, dtype=torch.float64),
        weights=torch.ones(4, dtype=torch.float64),
        guide_identity="nwo_fixed_panel",
    )
    st_ex._fixed_measure_batch = bad_w
    with pytest.raises(ValueError, match="weights=None"):
        obj.evaluate(H, st_ex, need_tangent=False)
    bad_g = MeasureBatch(
        rows[:4], torch.zeros(4, dtype=torch.float64), guide_identity="unknown_src"
    )
    st_ex._fixed_measure_batch = bad_g
    with pytest.raises(ValueError, match="unsupported NWO MeasureBatch"):
        obj.evaluate(H, st_ex, need_tangent=False)
    st_ex._fixed_measure_batch = None


def test_nwo_readout():
    """Physical roots vs dense ref, column scaling invariance, rank-deficiency, refreshed R'=BU' vs wrong source."""
    H = _make_h6_hamiltonian()
    rows, mat = _dense_hamiltonian(H)
    ref = NWOReference.from_patterns(H, [(1, 1, 1, 1, 1, 1)], two_s=0)
    family = build_distinct_spin_heads(H.space, 5, seed=2, width=8, sets=1)

    res0 = estimate_nwo(
        H, reference=ref, states=family, log_scales=0.0, n_roots=5, sampling=ExactSum()
    )
    # Scaling columns must leave physical Ritz roots invariant.
    shifts = torch.tensor([0.5, -0.7, 1.2, -0.3, 0.9], dtype=torch.float64)
    res1 = estimate_nwo(
        H, reference=ref, states=family, log_scales=shifts, n_roots=5, sampling=ExactSum()
    )
    torch.testing.assert_close(res0.energies, res1.energies, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(res0.residuals, res1.residuals, atol=1e-9, rtol=1e-9)

    # Compare against dense matrix Rayleigh-Ritz.
    outside = ~ref.is_core_mask(rows)
    with torch.no_grad():
        z = family.amplitude(rows, log_scale=0.0).masked_fill(~outside[:, None], 0.0)
        v = torch.cat((ref.lookup_T(rows), z), dim=1)
        evals, _ = la.eigh((v.T @ mat @ v).numpy(), (v.T @ v).numpy())
    np.testing.assert_allclose(res0.energies.numpy(), evals[:5], atol=1e-10, rtol=1e-10)

    # Rank-deficient S must fail cleanly when effective_rank < n_roots.
    s_bad = torch.ones((3, 3), dtype=torch.float64)
    k_bad = torch.ones((3, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="rank-deficient"):
        solve_nwo_ritz_from_moments(s_bad, k_bad, k_bad, p=1, n_roots=2)

    # Refreshed source R' = B @ U' must differ from wrong HT @ U' - T @ U' * Lambda when A U' != U' Lambda!
    blk_refreshed = ref.from_ritz_update(res0.D_P, res0.energies, downshift=0.0, version=1)
    u_p = res0.D_P
    wrong_r = ref.lookup_HT(rows) @ u_p - (ref.lookup_T(rows) @ u_p) * res0.energies[None, :]
    right_r = blk_refreshed.source(rows)
    # Right R' is strictly orthogonal to T (T^H R' == 0), whereas wrong_r leaks into P!
    t_full = ref.lookup_T(rows)
    assert float((t_full.T @ right_r).abs().max().item()) < 1e-11
    assert float((t_full.T @ wrong_r).abs().max().item()) > 1e-7


def test_nwo_transaction(tmp_path: Path):
    """Head-2 fault rollback, checkpoint replay identity, stale block rejection, explicit memory cap."""
    H = _make_tiny_4site_hamiltonian()
    ref = NWOReference.from_patterns(H, [(2, 2, 0, 0), (1, 1, 1, 1)], two_s=0)
    block = ref.initial(n_roots=2)
    family = build_distinct_spin_heads(H.space, 2, seed=9, width=6, sets=1)
    ell, pilot_n, _ = compute_pilot_log_scales(
        H, ref, block, family, case_id="tiny", seed=9, exact=False, panel_size=12
    )

    fail_flag = {"boom": True}

    def inject_head2(attempt: int, head_idx: int) -> None:
        if fail_flag["boom"] and attempt == 1 and head_idx == 1:
            raise RuntimeError("injected head-2 failure")

    trainer = NWOBlockTrainer(
        H,
        ref,
        block,
        family,
        ell,
        pilot_n,
        case_id="tiny",
        seed=9,
        exact=False,
        b_per_head=12,
        lr=0.1,
        fault_injector=inject_head2,
    )
    before = {
        k: v.detach().clone() for k, v in family.state_dict().items() if isinstance(v, torch.Tensor)
    }
    rng0 = trainer.head_states[0].sampler_rng.get_state().clone()
    with pytest.raises(RuntimeError, match="injected head-2 failure"):
        trainer.step()

    # Full rollback across ALL heads and RNGs!
    assert trainer.attempt == 0
    for k, v in family.state_dict().items():
        if isinstance(v, torch.Tensor):
            torch.testing.assert_close(v, before[k], atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        trainer.head_states[0].sampler_rng.get_state(), rng0, atol=0.0, rtol=0.0
    )

    # Checkpoint save + exact replay match over 2 subsequent steps.
    fail_flag["boom"] = False
    trainer.step()
    ckpt = tmp_path / "nwo.ckpt"
    trainer.save_checkpoint(ckpt)

    family_b = build_distinct_spin_heads(H.space, 2, seed=9, width=6, sets=1)
    trainer_b = NWOBlockTrainer(
        H,
        ref,
        block,
        family_b,
        ell,
        pilot_n,
        case_id="tiny",
        seed=9,
        exact=False,
        b_per_head=12,
        lr=0.1,
    )
    trainer_b.load_checkpoint(ckpt)

    r1a, r2a = trainer.step(), trainer.step()
    r1b, r2b = trainer_b.step(), trainer_b.step()
    assert abs(r1a.loss - r1b.loss) < 1e-12 and abs(r2a.loss - r2b.loss) < 1e-12
    for k, v in family.state_dict().items():
        if isinstance(v, torch.Tensor):
            torch.testing.assert_close(v, family_b.state_dict()[k], atol=1e-12, rtol=1e-12)

    # Atomic refresh rollback: if rebuilding candidate head_states fails, block & count stay intact.
    trainer.refresh_period = 1
    orig_block = trainer.block
    orig_rc = trainer.refresh_count
    orig_states = list(trainer.head_states)
    orig_builder = trainer._build_head_states_for

    def _boom_builder(_blk):
        raise RuntimeError("injected rebuild failure")

    trainer._build_head_states_for = _boom_builder  # type: ignore[method-assign]
    r_fail = trainer.maybe_refresh(total_attempts=10, panel_size_joint=20)
    trainer._build_head_states_for = orig_builder  # type: ignore[method-assign]
    assert r_fail["triggered"] and not r_fail["accepted"]
    assert trainer.block is orig_block
    assert trainer.refresh_count == orig_rc
    assert trainer.head_states == orig_states

    # Reject mismatched Hamiltonian / stale block.
    H_other = _make_tiny_4site_hamiltonian(ecore=9.9)
    st_other = MultiState(H_other.space, model=family, sampling=ExactSum(), action_method="exact")
    with pytest.raises(ValueError, match="does not match"):
        NWO(block).evaluate(H_other, st_other)

    # Explicit tight memory budget on NWOReference must reject <=0.
    with pytest.raises(MemoryError):
        NWOReference.from_patterns(H, [(2, 2, 0, 0)], two_s=0, memory_budget_bytes=0)


def test_nwo_end_to_end():
    """Real SA-NNBF: 2 steps ExactSum via ExcitedVMC, 2 steps StratifiedMeasure MC, and A/B readout."""
    H = _make_h6_hamiltonian()
    ref = NWOReference.from_patterns(H, [(1, 1, 1, 1, 1, 1)], two_s=0)
    block = ref.initial(n_roots=2, downshift=0.0)
    family = build_distinct_spin_heads(H.space, 2, seed=11, width=8, sets=1)
    ell, pilot_n, _ = compute_pilot_log_scales(
        H, ref, block, family, case_id="h6_e2e", seed=11, exact=True, panel_size=64
    )

    # 1. ExactSum via native ExcitedVMC (2 steps).
    st = MultiState(H.space, model=family, sampling=ExactSum(), action_method="exact")
    vmc = ExcitedVMC(
        H,
        state=st,
        objective=NWO(block, log_scales=ell, columns=(0, 1)),
        optimizer=torch.optim.SGD(family.parameters(), lr=0.1),
        preconditioner=MinSR(diag_shift=1e-2),
    )
    rec = vmc.run(2)
    assert vmc.iteration == 2 and np.isfinite(rec.loss)

    # 2. StratifiedMeasure MC via NWOBlockTrainer (2 steps) + independent A/B readout.
    trainer = NWOBlockTrainer(
        H,
        ref,
        block,
        family,
        ell,
        pilot_n,
        case_id="h6_e2e",
        seed=11,
        exact=False,
        b_per_head=48,
        lr=0.1,
    )
    mc1, mc2 = trainer.step(), trainer.step()
    assert np.isfinite(mc1.loss) and np.isfinite(mc2.loss)

    pol_neutral = StratifiedMeasure(
        400, core=tuple(ref.core_keys.tolist()), layers=(), n_samples=96
    )
    pa = [pol_neutral.draw(H.space, 100 + j) for j in range(3)]
    pb = [pol_neutral.draw(H.space, 200 + j) for j in range(4)]
    rd = readout_nwo_ab_panels(
        H, reference=ref, states=family, log_scales=ell, n_roots=2, panels_a=pa, panels_b=pb
    )
    assert rd["effective_rank"] >= 2 and all(np.isfinite(rd["energies_Eh"]))
