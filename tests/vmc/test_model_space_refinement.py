"""Focused regression suite for ModelSpaceRefinement (MSR) on main."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.estimator import (
    LocalEnergyEstimator,
    ModelSpaceRefinement,
    SparseBasis,
)
from nqs_torch.models import (
    RefinedWavefunction,
    SharedBackboneStates,
    SpinAdaptedNNBF,
    StateCollection,
    Transformer,
)
from nqs_torch.models.spin import Couple, Spin
from nqs_torch.sampler import ExactSum, MetropolisFermionHop
from nqs_torch.vqs import FullSumState, MCState, MultiState


def _build_h4_hamiltonian(seed: int = 19):
    rng = np.random.default_rng(seed)
    n = 4
    h1 = rng.normal(scale=0.35, size=(n, n))
    h1 = 0.5 * (h1 + h1.T) - np.diag([1.4, 1.1, 0.3, 0.1])
    raw = rng.normal(scale=0.12, size=(n, n, n, n))
    g2 = (
        raw
        + raw.transpose(1, 0, 2, 3)
        + raw.transpose(0, 1, 3, 2)
        + raw.transpose(1, 0, 3, 2)
        + raw.transpose(2, 3, 0, 1)
        + raw.transpose(3, 2, 0, 1)
        + raw.transpose(2, 3, 1, 0)
        + raw.transpose(3, 2, 1, 0)
    ) / 8.0
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(n, target=drv.Q(4, 0))
    return drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.75)


def _dense_h(H) -> np.ndarray:
    dim = int(H.space.index.dimension)
    rows = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    mat = torch.zeros((dim, dim), dtype=torch.float64)
    conn = H.connections(rows)
    mat.diagonal().copy_(conn.diagonal.to(torch.float64))
    if len(conn.values) > 0:
        bra = torch.arange(dim, dtype=torch.int64).repeat_interleave(conn.row_offsets.diff())
        ket = H.space.index.rank(conn.states)
        mat.index_put_((bra, ket), conn.values.to(torch.float64), accumulate=True)
    return (0.5 * (mat + mat.T)).numpy()


class _TableState(torch.nn.Module):
    def __init__(self, space, vec: torch.Tensor) -> None:
        super().__init__()
        self.space = space
        self._is_cplx = vec.is_complex()
        if self._is_cplx:
            self.re = torch.nn.Parameter(vec.real.to(torch.float64).clone())
            self.im = torch.nn.Parameter(vec.imag.to(torch.float64).clone())
        else:
            self.re = torch.nn.Parameter(vec.to(torch.float64).clone())
            self.im = None

    @property
    def real_amplitudes(self) -> bool:
        return not self._is_cplx

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        keys = self.space.index.rank(x)
        sc = torch.exp(-torch.as_tensor(log_scale, dtype=torch.float64, device=x.device))
        if self._is_cplx:
            assert self.im is not None
            return torch.complex(self.re[keys], self.im[keys]) * sc
        return self.re[keys] * sc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude(x)
        mag = amp.abs()
        la = torch.where(mag > 0, mag.log(), torch.full_like(mag, -torch.inf))
        if amp.is_complex():
            return torch.complex(la, torch.where(mag > 0, amp.angle(), torch.zeros_like(mag)))
        ph = torch.where(
            (mag > 0) & (amp < 0), torch.full_like(mag, math.pi), torch.zeros_like(mag)
        )
        return torch.complex(la, ph)


def test_msr_1_exact_real_single_and_complex_multi():
    """Exact real single-root & complex multi-root solve, extreme scales, duplicates, nodes, reconstruction."""
    H = _build_h4_hamiltonian(19)
    H_np = _dense_h(H)
    dim = H_np.shape[0]
    all_rows = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0], [2, 1, 1, 0]], two_s=0)

    # 1. Real single-state with exact node & extreme scale 1e-5
    rng = np.random.default_rng(101)
    f_np = rng.normal(size=dim) * 1e-5
    f_np[0] = 0.0  # exact node
    f_mod = _TableState(H.space, torch.tensor(f_np, dtype=torch.float64))
    refiner = ModelSpaceRefinement(H, reference=T)

    class WrappedFullSum(FullSumState):
        pass

    res = refiner.solve(WrappedFullSum(H.space, f_mod), seed=7)
    assert res.status == "accepted" and res.selected == "reference"

    # Independent NumPy generalized Ritz check
    B_np = np.zeros((dim, T.n_cols + 1), dtype=np.float64)
    B_np[T.keys.numpy(), : T.n_cols] = T.values.numpy()
    B_np[:, -1] = f_np
    Q_np, _ = np.linalg.qr(B_np)
    e_ref = float(np.linalg.eigvalsh(Q_np.T @ H_np @ Q_np)[0])
    e_got = float(res.a_fits["subspaces"]["reference"]["energies_Eh"][0])
    assert abs(e_got - e_ref) < 1e-10
    assert res.a_fits["subspaces"]["reference"]["bare_recon_err"] < 1e-10

    # Verify deployed RefinedWavefunction matches exact Rayleigh quotient < 1e-10
    x_amp = res.state.amplitude(all_rows).numpy()
    e_dep = float((x_amp @ (H_np @ x_amp)) / (x_amp @ x_amp))
    assert abs(e_dep - e_ref) < 1e-10

    # 2. Complex multi-state (3 roots) with non-orthogonal duplicate anchor column & extreme scales
    c_cols = (rng.normal(size=(dim, 3)) + 1j * rng.normal(size=(dim, 3))) * np.array(
        [1e-4, 1.0, 1e4]
    )
    heads = StateCollection(
        [_TableState(H.space, torch.tensor(c_cols[:, i], dtype=torch.complex128)) for i in range(3)]
    )
    # Anchor contains 1 duplicate of T[:, 0] + 1 genuinely new sparse column
    anc_rows = all_rows[:12]
    anc_vals = np.zeros((12, 2), dtype=np.complex128)
    anc_vals[:, 0] = 0.0
    anc_vals[0, 0] = 1.0  # overlaps with T
    anc_vals[:, 1] = rng.normal(size=12) + 1j * rng.normal(size=12)
    Z0 = SparseBasis.from_arrays(H.space, anc_rows, anc_vals, orthonormalize=False)

    res_m = refiner.solve(heads, anchors=Z0, n_roots=3, seed=11, exact=True)
    assert res_m.status == "accepted"
    assert res_m.selected in ("reference", "reference_anchor")
    assert res_m.a_fits["subspaces"]["reference_anchor"]["bare_recon_err"] < 1e-10

    # Independent NumPy check for [T, Z0, F]
    B_all = np.zeros((dim, T.n_cols + 2 + 3), dtype=np.complex128)
    B_all[T.keys.numpy(), : T.n_cols] = T.values.numpy()
    B_all[Z0.keys.numpy(), T.n_cols : T.n_cols + 2] = Z0.values.numpy()
    B_all[:, T.n_cols + 2 :] = c_cols
    u_s, s_s, _ = np.linalg.svd(B_all, full_matrices=False)
    Q_all = u_s[:, s_s > 1e-11 * s_s[0]]
    e_all_ref = np.linalg.eigvalsh(Q_all.conj().T @ H_np @ Q_all)[:3]
    e_all_got = np.asarray(res_m.a_fits["subspaces"]["reference_anchor"]["energies_Eh"])
    assert np.max(np.abs(e_all_got - e_all_ref)) < 1e-10


def test_msr_2_mc_calibration_and_fallback():
    """Small-space MC calibration vs exact, nested fallback when no gain, and complex AR Transformer."""
    H = _build_h4_hamiltonian(29)
    H_np = _dense_h(H)
    evals_fci, evecs_fci = np.linalg.eigh(H_np)
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0], [2, 1, 1, 0]], two_s=0)

    # 1. Exact FCI ground state already optimal -> MSR MUST reject/no_gain and fall back to bare!
    fci_mod = _TableState(H.space, torch.tensor(evecs_fci[:, 0], dtype=torch.float64))
    refiner = ModelSpaceRefinement(
        H,
        reference=T,
        method="semistochastic",
        threshold=0.05,
        n_draws=64,
        n_centers_a=128,
        n_centers_v=128,
        n_centers_b=128,
        v_groups=4,
        b_groups=4,
        n_chains=16,
        n_discard=32,
        thin=2,
        compute_residual=True,
        compute_spin=True,
    )
    res_fci = refiner.solve(fci_mod, seed=21, exact=False)
    assert res_fci.selected == "bare"
    assert res_fci.status in ("no_gain", "unresolved")
    e_b = res_fci.b_audit["candidates"]["bare"]["energies_Eh"][0]
    assert abs(e_b - float(evals_fci[0])) < 0.05

    # 2. Complex AR Transformer direct mixture sampling (rho_hat == 1.0)
    torch.manual_seed(22)
    ar_net = Transformer(
        H.space, d_model=8, n_heads=2, n_layers=1, complex_phase=True, dtype=torch.float64
    )
    res_ar = refiner.solve(ar_net, seed=23, exact=False)
    assert res_ar.a_fits["diagnostics"]["normalized_ar"] is True
    assert res_ar.a_fits["diagnostics"]["rho_hat"] == 1.0
    assert not hasattr(res_ar.state, "conditional_log_probs")


def test_msr_3_caller_isolation_and_next_step_parity():
    """Zero mutation of caller state/optimizer/chains/RNG and bit-identical next VMC step."""
    H = _build_h4_hamiltonian(37)
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0]], two_s=0)

    def _make_vmc():
        torch.manual_seed(38)
        net = SpinAdaptedNNBF(
            H.space,
            two_s=0,
            two_sz=0,
            hidden_sizes=(12,),
            n_orbital_sets=1,
            spin_tree=Couple(Spin(2), Spin(2), 0),
            decomposition="fourier",
            representation="hole",
            dtype=torch.float64,
        )
        sampler = MetropolisFermionHop(H.space, n_chains=8, sweep_size=2, n_discard=16)
        st = MCState(net, sampler, n_samples=32, seed=39)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        est = LocalEnergyEstimator(method="exact")
        vmc = VMC(H, state=st, optimizer=opt, estimator=est)
        vmc.step(diagnostics=False)
        return vmc

    vmc_ctrl = _make_vmc()
    vmc_test = _make_vmc()

    rng_before = torch.get_rng_state().clone()
    refiner = ModelSpaceRefinement(
        H,
        reference=T,
        method="exact",
        n_centers_a=64,
        n_centers_v=64,
        n_centers_b=64,
        v_groups=4,
        b_groups=4,
        n_chains=8,
        n_discard=16,
    )
    res = refiner.solve(vmc_test.state, seed=40, exact=False)
    assert torch.equal(rng_before, torch.get_rng_state())

    # Next VMC step must be bit-identical to untouched control
    s_ctrl = vmc_ctrl.step(diagnostics=False)
    s_test = vmc_test.step(diagnostics=False)
    assert s_ctrl.energy == s_test.energy
    for p1, p2 in zip(
        vmc_ctrl.state.model.parameters(), vmc_test.state.model.parameters(), strict=True
    ):
        torch.testing.assert_close(p1, p2, atol=0.0, rtol=0.0)

    # Subsequent mutation of live model must NOT affect deployed res.state
    all_rows = H.space.index.unrank(torch.arange(int(H.space.index.dimension), dtype=torch.int64))
    amp_before = res.state.amplitude(all_rows).clone()
    with torch.no_grad():
        for p in vmc_test.state.model.parameters():
            p.add_(5.0)
    amp_after = res.state.amplitude(all_rows)
    torch.testing.assert_close(amp_before, amp_after, atol=0.0, rtol=0.0)


def test_msr_4_save_load_and_shared_backbone(tmp_path):
    """Save/reload with SHA-256 tamper detection + SharedBackboneStates trunk preservation."""
    H = _build_h4_hamiltonian(47)
    all_rows = H.space.index.unrank(torch.arange(int(H.space.index.dimension), dtype=torch.int64))
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0]], two_s=0)

    class _MultiHeadNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = torch.nn.Linear(4, 8, dtype=torch.float64)
            self.heads = torch.nn.Linear(8, 2, dtype=torch.float64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.heads(torch.tanh(self.trunk(x.to(torch.float64))))

    torch.manual_seed(48)
    shared = SharedBackboneStates(_MultiHeadNet(), n_states=2, space=H.space)
    ms_state = MultiState(H.space, model=shared, sampling=ExactSum())
    res = ModelSpaceRefinement(H, reference=T).solve(ms_state, n_roots=2, seed=49, exact=True)

    # Verify shared backbone was preserved as a single trunk (not duplicated per head)
    assert isinstance(res.state.network, SharedBackboneStates)
    assert res.state.n_states == 2
    assert res.state.state_view(0).amplitude(all_rows).shape == (len(all_rows),)

    # Save & reload parity
    ckpt = tmp_path / "refined_shared.pt"
    res.save(ckpt)
    reloaded = RefinedWavefunction.load(
        ckpt,
        H.space,
        network=lambda: SharedBackboneStates(_MultiHeadNet(), n_states=2, space=H.space),
        verify=True,
    )
    torch.testing.assert_close(
        res.state.amplitude(all_rows), reloaded.amplitude(all_rows), atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(res.state(all_rows), reloaded(all_rows), atol=1e-13, rtol=1e-13)

    # Tampered payload must be rejected
    payload = torch.load(ckpt, weights_only=False)
    payload["buffers"]["coef_network"] = payload["buffers"]["coef_network"] + 1e-4
    with pytest.raises(ValueError, match="digest mismatch"):
        RefinedWavefunction.from_state_dict_payload(
            payload,
            H.space,
            network=lambda: SharedBackboneStates(_MultiHeadNet(), n_states=2, space=H.space),
            verify=True,
        )


def test_msr_5_non_enumeration_sentinel_and_space_guard():
    """Forbids full-sector unrank in MC mode and rejects mismatched Hilbert Spaces."""
    H = _build_h4_hamiltonian(59)
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0]], two_s=0)
    torch.manual_seed(60)
    net = SpinAdaptedNNBF(
        H.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )

    # Non-enumeration sentinel
    orig_unrank = H.space.index.unrank

    def _forbid(*args, **kwargs):
        raise RuntimeError("FORBIDDEN: full-sector unrank called in MC mode")

    H.space.index.unrank = _forbid
    try:
        refiner = ModelSpaceRefinement(
            H,
            reference=T,
            method="semistochastic",
            threshold=0.05,
            n_draws=16,
            n_centers_a=32,
            n_centers_v=32,
            n_centers_b=32,
            v_groups=4,
            b_groups=4,
            n_chains=8,
            n_discard=16,
        )
        res = refiner.solve(net, seed=61, exact=False)
        assert res.state.n_roots == 1
    finally:
        H.space.index.unrank = orig_unrank

    # Mismatched Hilbert sector must be rejected cleanly
    drv2 = HamiltonianDriver()
    drv2.set_symmetry_groups("U1Fermi", "U1")
    drv2.initialize_system(4, target=drv2.Q(2, 0))
    h2 = drv2.get_qc_hamiltonian(h1e=np.eye(4), g2e=np.zeros((4, 4, 4, 4)), ecore=0.0)
    T_wrong = SparseBasis.from_patterns(h2.space, [[2, 0, 0, 0]], two_s=0)
    with pytest.raises(ValueError, match="Space"):
        ModelSpaceRefinement(H, reference=T_wrong).solve(net, exact=True)


def test_msr_6_anchor_cross_block_complex_and_module_separation():
    """Verifies Bug A (anchor DO cross-block, real & complex) and Bug B (extra_modules pair & split)."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from nqs_torch.estimator import _refinement_moments as msr

    class _Table(torch.nn.Module):
        values: torch.Tensor

        def __init__(self, vals):
            super().__init__()
            self.register_buffer("values", torch.as_tensor(vals))

        def amplitude(self, x, *, log_scale=0.0):
            ls = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
            return self.values[x[:, 0]] * torch.exp(-ls)

    class _SmallH:
        def __init__(self, h):
            self.h = h
            self.space = SimpleNamespace(
                dims=(3,),
                index=SimpleNamespace(
                    dimension=3,
                    rank=lambda x: x[:, 0],
                    unrank=lambda i: i[:, None],
                ),
            )

        def connections(self, rows):
            ids = rows[:, 0]
            h = self.h[ids]
            mask = (h != 0) & (ids[:, None] != torch.arange(3))
            i, j = mask.nonzero(as_tuple=True)
            return SimpleNamespace(
                diagonal=self.h.diagonal()[ids],
                values=h[i, j],
                states=j[:, None],
                row_offsets=torch.cat((torch.zeros(1, dtype=torch.long), mask.sum(1).cumsum(0))),
            )

    def _dense_act(H, model, x, **kwargs):
        return (
            H.h.to(torch.promote_types(H.h.dtype, model.values.dtype))
            @ model.values.to(torch.promote_types(H.h.dtype, model.values.dtype))
        )[x[:, 0]]

    def _quad(*args, **kwargs):
        s = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
        return torch.arange(3)[:, None], torch.ones(3, dtype=torch.long), s, s, 1.0

    # 1. Real 3-state exact anchor cross-block (T=e1, Z=e2, f=(1,1,0.1))
    h_real = torch.tensor([[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 2.0]], dtype=torch.float64)
    H_r = _SmallH(h_real)
    t_r = SparseBasis.from_arrays(H_r.space, [[0]], torch.ones(1, 1, dtype=torch.float64))
    z_r = SparseBasis.from_arrays(H_r.space, [[1]], torch.ones(1, 1, dtype=torch.float64))
    f_r = _Table(torch.tensor([1.0, 1.0, 0.1], dtype=torch.float64))
    prior_r = msr._DefensiveFermionPrior(
        H_r.space, core_rows=t_r.rows, core_keys=t_r.keys, ref_row=None, device=torch.device("cpu")
    )
    ref_r = ModelSpaceRefinement(H_r, reference=t_r, method="exact")
    with (
        patch.object(msr, "apply_operator", _dense_act),
        patch.object(msr, "_sample_defensive_mh", _quad),
    ):
        s_mc, k_mc, slices, _ = msr._assemble_mc_moments_a(
            ref_r,
            ref_sparse=t_r,
            anc_sparse=z_r,
            frozen_net=f_r,
            net_log_scales=torch.zeros(1, dtype=torch.float64),
            extra_mods=[],
            extra_log_scales=None,
            prior=prior_r,
            c_shift=1.0,
            seed=19,
            device=torch.device("cpu"),
        )
        s_ex, k_ex, _ = msr._assemble_exact_moments(
            ref_r,
            ref_sparse=t_r,
            anc_sparse=z_r,
            frozen_net=f_r,
            net_log_scales=torch.zeros(1, dtype=torch.float64),
            extra_mods=[],
            extra_log_scales=None,
            c_shift=1.0,
            device=torch.device("cpu"),
        )
    np.testing.assert_allclose(s_mc, s_ex, atol=1e-12)
    np.testing.assert_allclose(k_mc, k_ex, atol=1e-12)
    assert abs(k_mc[0, 1] - 0.2) < 1e-12

    # 2. Complex Hermitian H with nonzero core+outer anchor Z and non-trivial phases
    h_c = torch.tensor(
        [[1.0, 0.2 - 0.15j, 0.05j], [0.2 + 0.15j, 1.5, 0.1], [-0.05j, 0.1, 2.0]],
        dtype=torch.complex128,
    )
    H_c = _SmallH(h_c)
    t_c = SparseBasis.from_arrays(
        H_c.space, [[0]], torch.tensor([[1.0 + 0.0j]], dtype=torch.complex128)
    )
    z_c = SparseBasis.from_arrays(
        H_c.space, [[0], [1]], torch.tensor([[0.3 + 0.4j], [0.8 - 0.2j]], dtype=torch.complex128)
    )
    f_c = _Table(torch.tensor([0.5 - 0.1j, 0.7 + 0.3j, 0.2j], dtype=torch.complex128))
    prior_c = msr._DefensiveFermionPrior(
        H_c.space, core_rows=t_c.rows, core_keys=t_c.keys, ref_row=None, device=torch.device("cpu")
    )
    ref_c = ModelSpaceRefinement(H_c, reference=t_c, method="exact")
    with (
        patch.object(msr, "apply_operator", _dense_act),
        patch.object(msr, "_sample_defensive_mh", _quad),
    ):
        sc_mc, kc_mc, _, _ = msr._assemble_mc_moments_a(
            ref_c,
            ref_sparse=t_c,
            anc_sparse=z_c,
            frozen_net=f_c,
            net_log_scales=torch.zeros(1, dtype=torch.float64),
            extra_mods=[],
            extra_log_scales=None,
            prior=prior_c,
            c_shift=1.0,
            seed=23,
            device=torch.device("cpu"),
        )
        sc_ex, kc_ex, _ = msr._assemble_exact_moments(
            ref_c,
            ref_sparse=t_c,
            anc_sparse=z_c,
            frozen_net=f_c,
            net_log_scales=torch.zeros(1, dtype=torch.float64),
            extra_mods=[],
            extra_log_scales=None,
            c_shift=1.0,
            device=torch.device("cpu"),
        )
    np.testing.assert_allclose(sc_mc, sc_ex, atol=1e-12)
    np.testing.assert_allclose(kc_mc, kc_ex, atol=1e-12)
    np.testing.assert_allclose(kc_mc, kc_mc.conj().T, atol=1e-12)

    # 3. Bug B: _evaluate_refined_action_pair includes extra_modules & solve separates module ref vs anchors
    H_id = _SmallH(torch.eye(3, dtype=torch.float64))
    x3 = torch.arange(3)[:, None]
    wf_ext = RefinedWavefunction(
        H_id.space,
        n_roots=1,
        extra_modules=[_Table(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))],
        coef_extra=torch.ones(1, 1, dtype=torch.float64),
        already_frozen=True,
    )
    with patch.object(msr, "apply_operator", _dense_act):
        y, hy = msr._evaluate_refined_action(
            wf_ext, H_id, x3, method="exact", threshold=0.0, n_draws=0
        )
        yp, ha, hb = msr._evaluate_refined_action_pair(
            wf_ext, H_id, x3, method="exact", threshold=0.0, n_draws=0, gen_a=None, gen_b=None
        )
    torch.testing.assert_close(y, yp)
    torch.testing.assert_close(ha, y)
    torch.testing.assert_close(hb, y)

    # A real reference need not have a real action under a Hermitian H.
    sparse = RefinedWavefunction(
        H_c.space,
        n_roots=1,
        ref_rows=t_r.rows,
        ref_keys=t_r.keys,
        ref_values=t_r.values,
        coef_ref=torch.ones(1, 1, dtype=torch.float64),
    )
    _, first, second = msr._evaluate_refined_action_pair(
        sparse, H_c, x3, method="exact", threshold=0.0, n_draws=0, gen_a=None, gen_b=None
    )
    for estimate in (first, second):
        torch.testing.assert_close(estimate, h_c[:, :1])

    # Replay each weak estimator separately, including its final RNG position.
    H4 = _build_h4_hamiltonian()
    rows = H4.space.index.unrank(torch.arange(12))
    table = _TableState(H4.space, torch.linspace(0.1, 1, H4.space.index.dimension))
    wf = RefinedWavefunction(
        H4.space, n_roots=1, network=table, coef_network=torch.ones(1, 1, dtype=torch.float64)
    )
    gens = [torch.Generator().manual_seed(i) for i in (18, 35)]
    _, a, b = msr._evaluate_refined_action_pair(
        wf,
        H4,
        rows,
        method="semistochastic",
        threshold=2.0,
        n_draws=3,
        gen_a=gens[0],
        gen_b=gens[1],
    )
    assert not torch.equal(a, b)
    for gen, result in zip(gens, (a, b), strict=True):
        replay = torch.Generator().manual_seed(gen.initial_seed())
        _, expected = msr._evaluate_refined_action(
            wf, H4, rows, method="semistochastic", threshold=2.0, n_draws=3, generator=replay
        )
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        assert torch.equal(gen.get_state(), replay.get_state())

    # Module reference vs module anchor must stay separated in NT vs N+
    ref_mod = _Table(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    anc_mod = _Table(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64))
    with patch.object(msr, "apply_operator", _dense_act):
        res_mod = ModelSpaceRefinement(H_r, reference=ref_mod, method="exact").solve(
            f_r, anchors=anc_mod, seed=29, exact=True
        )
    assert (
        "reference" in res_mod.candidate_states and "reference_anchor" in res_mod.candidate_states
    )
    assert len(res_mod.candidate_states["reference"].extra_modules or ()) == 1
    assert len(res_mod.candidate_states["reference_anchor"].extra_modules or ()) == 2
    assert abs(res_mod.a_fits["subspaces"]["reference"]["energies_Eh"][0] - 0.805881492) < 1e-6
    assert abs(res_mod.a_fits["subspaces"]["reference_anchor"]["energies_Eh"][0] - 0.8) < 1e-10


def test_msr_7_mh_hastings_nonuniform_and_non_eigenstate_mc():
    """Verifies Bug C (non-fermion MH Hastings ratio) and non-eigenstate MC diagnostics."""
    from types import SimpleNamespace

    from nqs_torch.estimator import _refinement_moments as msr

    # 1. Non-fermion 3-state non-uniform prior 1-step stationarity
    space3 = SimpleNamespace(
        dims=(3,),
        index=SimpleNamespace(dimension=3, rank=lambda x: x[:, 0], unrank=lambda i: i[:, None]),
    )
    prior3 = msr._DefensiveFermionPrior(
        space3,
        core_rows=torch.tensor([[0]]),
        core_keys=torch.tensor([0]),
        ref_row=None,
        device=torch.device("cpu"),
    )
    n = 60_000
    x, counts, _, _, _ = msr._sample_defensive_mh(
        prior3,
        lambda xq: prior3.prob(xq),
        n_samples=n,
        n_chains=n,
        n_discard=0,
        thin=1,
        alpha=0.8,
        gen=torch.Generator().manual_seed(904),
    )
    expected = float(prior3.prob(torch.tensor([[0]]))[0])
    actual = float(counts[x[:, 0] == 0].sum()) / n
    assert abs(actual - expected) < 0.01

    # 2. Non-eigenstate H4 MC audit: real chain Rhat/ESS, cross-fitted R^2 + SE, non-negative S^2 upper
    H = _build_h4_hamiltonian(71)
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0]], two_s=0)
    torch.manual_seed(72)
    net = SpinAdaptedNNBF(
        H.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    refiner = ModelSpaceRefinement(
        H,
        reference=T,
        method="exact",
        threshold=0.0,
        n_draws=0,
        n_centers_a=128,
        n_centers_v=256,
        n_centers_b=256,
        v_groups=8,
        b_groups=8,
        n_chains=8,
        n_discard=64,
        thin=2,
        compute_residual=True,
        compute_spin=True,
    )
    res = refiner.solve(net, seed=73, exact=False)
    b_bare = res.b_audit["candidates"]["bare"]
    assert b_bare["rhat"] is not None and b_bare["ess"] is not None
    assert b_bare["chain_diag_status"] == "ok"
    assert b_bare["r2_definition"] == "cross_fitted_variance_cross_replica"
    assert len(b_bare["r2_se_Eh2"]) == 1 and np.isfinite(b_bare["r2_se_Eh2"][0])
    assert b_bare["s2_upper"][0] >= 0.0


def test_msr_8_quality_gates_fault_injection_and_outer_empty():
    """Fault injection proving V/B quality gates change selection and outer-empty returns unresolved."""
    from unittest.mock import patch

    from nqs_torch.estimator import _refinement_moments as msr

    H = _build_h4_hamiltonian(81)
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0]], two_s=0)
    torch.manual_seed(82)
    net = SpinAdaptedNNBF(
        H.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    # 1. Impossible max_group_mass=0.01 must gate V/B and force unresolved fallback to bare
    ref_strict = ModelSpaceRefinement(
        H,
        reference=T,
        method="exact",
        threshold=0.0,
        n_draws=0,
        n_centers_a=64,
        n_centers_v=128,
        n_centers_b=128,
        v_groups=4,
        b_groups=4,
        n_chains=4,
        n_discard=32,
        thin=1,
        max_group_mass=0.01,
    )
    res_gated = ref_strict.solve(net, seed=83, exact=False)
    assert res_gated.selected == "bare"
    assert res_gated.status == "unresolved"

    # 2. Outer-empty on A (only core rows sampled) must return explicit unresolved
    def _core_only(*args, **kwargs):
        cnt = torch.ones(len(T.rows), dtype=torch.long)
        s = torch.full((len(T.rows),), 1.0 / len(T.rows), dtype=torch.float64)
        if kwargs.get("return_trace"):
            tr = {
                "inv": torch.arange(len(T.rows), dtype=torch.long),
                "n_chains": 1,
                "n_waves": len(T.rows),
                "accept_rate": 1.0,
            }
            return T.rows, cnt, s, s, 1.0, tr
        return T.rows, cnt, s, s, 1.0

    ref_norm = ModelSpaceRefinement(
        H,
        reference=T,
        method="exact",
        threshold=0.0,
        n_draws=0,
        n_centers_a=64,
        n_centers_v=128,
        n_centers_b=128,
        v_groups=4,
        b_groups=4,
        n_chains=4,
        n_discard=32,
        thin=1,
    )
    with patch.object(msr, "_sample_defensive_mh", _core_only):
        res_empty = ref_norm.solve(net, seed=84, exact=False)
    assert res_empty.a_fits["diagnostics"]["outer_unestimated"] is True
    assert res_empty.selected == "bare"
    assert res_empty.status == "unresolved"


def test_msr_9_interface_edge_cases_qr_complex_and_scales():
    """Verifies rank-deficient SparseBasis SVD, complex H with real basis, and single/multi operator contracts."""
    from nqs_torch.local_energy import apply_operator

    H = _build_h4_hamiltonian(91)
    all_rows = H.space.index.unrank(torch.arange(H.space.index.dimension, dtype=torch.int64))

    # 1. Rank-deficient SparseBasis orthonormalization must NOT invent spurious columns
    dup_vals = torch.tensor(
        [[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 0.0]], dtype=torch.float64
    )
    sb = SparseBasis.from_arrays(H.space, all_rows[:3], dup_vals, orthonormalize=True)
    assert sb.n_cols == 1
    assert abs(float((sb.values[:, 0] ** 2).sum()) - 1.0) < 1e-12

    # 2. Single-root RefinedWavefunction has NO n_states attribute and works with public apply_operator
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0]], two_s=0)
    torch.manual_seed(92)
    net = SpinAdaptedNNBF(
        H.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    res1 = ModelSpaceRefinement(H, reference=T).solve(net, seed=93, exact=True)
    assert not hasattr(res1.state, "n_states")
    h_psi = apply_operator(H, res1.state, all_rows[:5], method="exact")
    assert h_psi.shape == (5,)

    # 3. Multi-root with B == n_roots rejects ambiguous 1D log_scale, accepts explicit [1, M] and [B, 1]
    heads = StateCollection(
        [
            SpinAdaptedNNBF(
                H.space,
                two_s=0,
                two_sz=0,
                hidden_sizes=(8,),
                n_orbital_sets=1,
                spin_tree=Couple(Spin(2), Spin(2), 0),
                decomposition="fourier",
                representation="hole",
                dtype=torch.float64,
            )
            for _ in range(2)
        ]
    )
    res2 = ModelSpaceRefinement(H, reference=T).solve(heads, n_roots=2, seed=94, exact=True)
    assert res2.state.n_states == 2
    x2 = all_rows[:2]
    with pytest.raises(ValueError, match="ambiguous 1D log_scale"):
        res2.state.amplitude(x2, log_scale=torch.tensor([0.1, 0.2]))
    a_col = res2.state.amplitude(x2, log_scale=torch.tensor([[0.1, 0.2]]))
    a_row = res2.state.amplitude(x2, log_scale=torch.tensor([[0.1], [0.2]]))
    a_raw = res2.state.amplitude(x2)
    torch.testing.assert_close(a_col, a_raw * torch.exp(-torch.tensor([[0.1, 0.2]])))
    torch.testing.assert_close(a_row, a_raw * torch.exp(-torch.tensor([[0.1], [0.2]])))
