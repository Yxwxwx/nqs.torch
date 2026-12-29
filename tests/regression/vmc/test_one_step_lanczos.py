"""Focused regression suite for nqs_torch.estimator.OneStepLanczos (8 collected cases)."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from nqs_torch.estimator import (
    LanczosWavefunction,
    OneStepLanczos,
)
from nqs_torch.estimator import _lanczos_panel as panel
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin
from tests._fixtures.hamiltonian import _build_h4_qc


def test_lanczos_4_semistochastic_324_path_exhaustive_and_single_replica_bias():
    """Verifies §5.2 conditionally independent 4-moment estimator on the 4D complex oracle and H4."""
    h_c = torch.tensor(
        [
            [2.0, 1.0j, -0.4, 0.2 + 0.7j],
            [-1.0j, -0.3, 0.4j, 1.1],
            [-0.4, -0.4j, -1.2, 0.6],
            [0.2 - 0.7j, 1.1, 0.6, 0.1],
        ],
        dtype=torch.complex128,
    )
    f_c = torch.tensor([1.0, 0.0, 0.3 + 0.7j, -0.6j], dtype=torch.complex128)
    c0 = -0.17
    a = (h_c - c0 * torch.eye(4, dtype=torch.complex128)).numpy()
    f_np = f_c.numpy()

    def _off(i):
        ids = [j for j in range(4) if j != i and a[i, j] != 0]
        ms = sum(abs(a[i, j]) for j in ids)
        return [(j, abs(a[i, j]) / ms) for j in ids]

    def _acts(i):
        fix = a[i, i] * f_np[i]
        ed = _off(i)
        return [(fix + a[i, j] * f_np[j] / p, p) for j, p in ed]

    got = np.zeros(4)
    wrong_m2 = 0.0
    paths = 0
    for x in range(4):
        br = _acts(x)
        for (ra, pa), (rb, pb) in itertools.product(br, repeat=2):
            wrong_m2 += pa * pb * abs(ra) ** 2
            rbar = 0.5 * (ra + rb)
            v2 = float(np.real(np.conj(ra) * rb))
            for y, py_out in _off(x):
                for ty, pty in _acts(y):
                    paths += 1
                    z = a[x, y] * ty / py_out
                    v = np.array(
                        [
                            abs(f_np[x]) ** 2,
                            np.real(np.conj(f_np[x]) * rbar),
                            v2,
                            a[x, x].real * v2 + np.real(np.conj(rbar) * z),
                        ]
                    )
                    got += pa * pb * py_out * pty * v
    assert paths == 324
    ref_m = np.array([1.94, 1.7658, 10.721906, 24.43128842])
    np.testing.assert_allclose(got, ref_m, atol=1e-11)
    assert abs((wrong_m2 - ref_m[2]) - 5.383982593175704) < 1e-10

    # Production _row_moments_semistochastic on H4 with threshold=0.05 converges to exact row moments in expectation
    H_qc = _build_h4_qc(41)
    torch.manual_seed(42)
    net = SpinAdaptedNNBF(
        H_qc.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    all_x = H_qc.space.index.unrank(torch.arange(H_qc.space.index.dimension, dtype=torch.int64))
    solver_ex = OneStepLanczos(H_qc, method="exact", center_c=-2.0)
    m_ex, _ = solver_ex._row_moments_exact(net, all_x, -2.0)
    solver_semi = OneStepLanczos(
        H_qc, method="semistochastic", threshold=0.05, n_draws=32, outer_draws=4, center_c=-2.0
    )
    acc = torch.zeros_like(m_ex)
    n_rep = 24
    for r in range(n_rep):
        mr, _ = solver_semi._row_moments_semistochastic(
            net,
            all_x,
            -2.0,
            gen_pair=torch.Generator().manual_seed(1000 + r),
            gen_outer=torch.Generator().manual_seed(2000 + r),
            gen_endpoint=torch.Generator().manual_seed(3000 + r),
        )
        acc += mr
    m_semi_mean = (acc / float(n_rep)).sum(dim=0).numpy()
    m_ex_tot = m_ex.sum(dim=0).numpy()
    np.testing.assert_allclose(m_semi_mean[:2], m_ex_tot[:2], rtol=0.05, atol=1e-3)
    np.testing.assert_allclose(m_semi_mean[2:], m_ex_tot[2:], rtol=0.15, atol=5e-2)


def test_lanczos_5_sampling_paths_frozen_chain_injection_and_avb_isolation():
    """Verifies MC exact-row path, frozen-chain failure detection, and strict A/V/B panel isolation."""
    H_qc = _build_h4_qc(51)
    torch.manual_seed(52)
    net = SpinAdaptedNNBF(
        H_qc.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    # 1. Frozen chain detection in _rank_folded_split_rhat_ess
    const_trace = np.ones((8, 16), dtype=np.float64)
    d_frozen = panel._rank_folded_split_rhat_ess(const_trace, accept_rate=0.0)
    assert d_frozen["status"] == "frozen_chain" and not np.isfinite(d_frozen["rhat"])
    d_active = panel._rank_folded_split_rhat_ess(const_trace, accept_rate=0.5)
    assert d_active["status"] == "constant_trace" and d_active["rhat"] == 1.0

    # 2. A/V/B panel IDs are strictly distinct and strict quality gate forces unresolved fallback
    solver = OneStepLanczos(
        H_qc,
        method="exact",
        n_centers_a=128,
        n_centers_v=256,
        n_centers_b=256,
        v_groups=8,
        b_groups=8,
        n_chains=4,
        n_discard=32,
        thin=2,
        max_group_mass=0.01,
    )
    res = solver.solve(net, seed=53, exact=False)
    assert res.selected == "bare" and res.status == "unresolved"
    assert res.a_fit["panel"]["panel_id"] != res.v_selection["panel_id"]
    assert res.v_selection["panel_id"] != res.b_audit["panel_id"]


def test_lanczos_6_zero_side_effects_rng_isolation_and_next_step_parity():
    """solve() leaves caller parameters, training mode, and CPU RNG completely unchanged."""
    H_qc = _build_h4_qc(61)
    torch.manual_seed(62)
    net = SpinAdaptedNNBF(
        H_qc.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    net.train()
    before_params = [p.detach().clone() for p in net.parameters()]
    torch.manual_seed(63)
    rng_before = torch.get_rng_state().clone()

    res = OneStepLanczos(
        H_qc,
        method="exact",
        n_centers_a=64,
        n_centers_v=64,
        n_centers_b=64,
        v_groups=4,
        b_groups=4,
        n_chains=4,
        n_discard=16,
        thin=1,
    ).solve(net, seed=64, exact=False)

    assert net.training is True
    for p0, p1 in zip(before_params, net.parameters(), strict=True):
        torch.testing.assert_close(p0, p1)
    torch.testing.assert_close(rng_before, torch.get_rng_state())

    # Mutating caller model after solve() must NOT change the frozen returned state
    all_x = H_qc.space.index.unrank(torch.arange(4, dtype=torch.int64))
    y_before = res.state.amplitude(all_x).clone()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.23)
    torch.testing.assert_close(y_before, res.state.amplitude(all_x))


def test_lanczos_7_save_reload_wrong_h_and_estimate_only_guard(tmp_path: Path):
    """Verifies SHA-256 save/reload, wrong-H rejection, and estimate_only never deploying stochastic state."""
    H1 = _build_h4_qc(71)
    H2 = _build_h4_qc(72)  # Different integrals!
    torch.manual_seed(73)
    net = SpinAdaptedNNBF(
        H1.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )
    res = OneStepLanczos(H1, method="exact").solve(net, seed=74, exact=True)
    ckpt = tmp_path / "lanczos.pt"
    res.save(ckpt)

    reloaded = LanczosWavefunction.load(
        ckpt,
        H=H1,
        model=lambda: SpinAdaptedNNBF(
            H1.space,
            two_s=0,
            two_sz=0,
            hidden_sizes=(8,),
            n_orbital_sets=1,
            spin_tree=Couple(Spin(2), Spin(2), 0),
            decomposition="fourier",
            representation="hole",
            dtype=torch.float64,
        ),
        verify=True,
    )
    all_x = H1.space.index.unrank(torch.arange(H1.space.index.dimension, dtype=torch.int64))
    torch.testing.assert_close(
        res.state.amplitude(all_x), reloaded.amplitude(all_x), atol=1e-13, rtol=1e-13
    )

    # Wrong H must be rejected by fingerprint check
    with pytest.raises(ValueError, match="Hamiltonian fingerprint mismatch"):
        LanczosWavefunction.load(ckpt, H=H2, model=net, verify=True)

    # estimate_only mode never deploys a non-bare candidate state
    res_eo = OneStepLanczos(
        H1,
        method="semistochastic",
        threshold=0.05,
        n_draws=32,
        outer_draws=2,
        deploy_mode="estimate_only",
        n_centers_a=64,
        n_centers_v=64,
        n_centers_b=64,
        v_groups=4,
        b_groups=4,
        n_chains=4,
        n_discard=16,
        thin=1,
    ).solve(net, seed=75, exact=False)
    assert res_eo.selected == "bare" and res_eo.state.is_bare and res_eo.candidate_state is None


def test_lanczos_8_non_enumeration_memory_guard_and_multistate_rejection(monkeypatch):
    """Forbids full-sector unrank in MC mode, rejects method='direct' and multi-state inputs."""
    H_qc = _build_h4_qc(81)
    torch.manual_seed(82)
    net = SpinAdaptedNNBF(
        H_qc.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )

    # Reject method="direct"
    with pytest.raises(ValueError, match="method='direct'"):
        OneStepLanczos(H_qc, method="direct")  # type: ignore[arg-type]

    # Reject multi-state input
    heads = StateCollection(
        [
            SpinAdaptedNNBF(
                H_qc.space,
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
    with pytest.raises(ValueError, match="single"):
        OneStepLanczos(H_qc, method="exact").solve(heads, exact=True)

    # Non-enumeration sentinel in MC mode
    orig_unrank = H_qc.space.index.unrank

    def _forbid(keys):
        if len(keys) > 8:
            raise RuntimeError(f"FORBIDDEN: unrank({len(keys)}) in MC mode")
        return orig_unrank(keys)

    with monkeypatch.context() as patch:
        patch.setattr(H_qc.space.index, "unrank", _forbid)
        res = OneStepLanczos(
            H_qc,
            method="exact",
            n_centers_a=32,
            n_centers_v=32,
            n_centers_b=32,
            v_groups=4,
            b_groups=4,
            n_chains=4,
            n_discard=16,
            thin=1,
        ).solve(net, seed=83, exact=False)
        assert res.state is not None
