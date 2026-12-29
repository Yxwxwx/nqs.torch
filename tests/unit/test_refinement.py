"""Frozen subspace ownership and two-dimensional Ritz estimates at nodes and rank loss."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch.estimator import ModelSpaceRefinement, OneStepLanczos, SparseBasis
from nqs_torch.estimator import _lanczos as lz
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import apply_operator
from nqs_torch.models import FrozenState, SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin
from tests._fixtures.dense import _DenseOp, _TableState, single_site
from tests._fixtures.hamiltonian import _build_h4_qc


def test_freeze_copies_scalar_buffers_and_guards_nested_modules():
    raw = torch.nn.BatchNorm1d(2, dtype=torch.float64)
    first = FrozenState(raw)
    second = FrozenState(first)
    assert isinstance(second.model, FrozenState)
    second.model.verify_immutable()
    assert not second.shares_storage_with(first)
    assert raw.num_batches_tracked is not None
    raw.num_batches_tracked.add_(1)
    first.verify_immutable()
    next(first.buffers()).add_(1)
    with pytest.raises(RuntimeError, match="mutated"):
        FrozenState(first)


def test_empty_columns_and_mismatched_auxiliary_spaces():
    h = single_site(torch.eye(2, dtype=torch.float64))
    state = _TableState.from_vector(h.space, torch.ones(2))
    for orthonormalize in (True, False):
        zero = SparseBasis.from_arrays(
            h.space, [[0]], torch.zeros(1), orthonormalize=orthonormalize
        )
        result = ModelSpaceRefinement(h, reference=zero).solve(state, exact=True)
        assert result.status == "no_gain" and result.selected == "bare"
    invalid = ModelSpaceRefinement(h, reference=state).solve(
        _TableState.from_vector(h.space, torch.zeros(2)), exact=True
    )
    assert invalid.status == "invalid" and invalid.selected == "bare"
    assert invalid.original_state.label == "bare_identity"
    assert invalid.original_state.amplitude(torch.arange(2)[:, None]).count_nonzero() == 0
    wrong = _TableState.from_vector(Space([(Q(), Q(), Q())]), torch.ones(3))
    with pytest.raises(ValueError, match="Space"):
        ModelSpaceRefinement(h, reference=[wrong]).solve(state, exact=True)
    with pytest.raises(ValueError, match="Space"):
        ModelSpaceRefinement(h).solve(state, anchors=wrong, exact=True)


class _TableMod(nn.Module):
    def __init__(self, space, values: torch.Tensor) -> None:
        super().__init__()
        self.space = space
        self.values = nn.Parameter(values.clone())

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        ls = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return self.values[x[:, 0]] * torch.exp(-ls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude(x)
        mag = amp.abs()
        nz = mag > 0
        la = torch.where(
            nz, torch.where(nz, mag, torch.ones_like(mag)).log(), torch.full_like(mag, -torch.inf)
        )
        ph = torch.where(
            nz,
            amp.angle() if amp.is_complex() else torch.where(amp < 0, torch.pi, 0.0),
            torch.zeros_like(mag),
        )
        return torch.complex(la, ph)


def test_lanczos_1_real_complex_2d_ritz_qr_and_shift_scale_invariance():
    """Real & complex 4D matrices match independent QR, analytic gain, and shift/scale invariance."""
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

    # Complex case
    Hc = _DenseOp.one_site(h_c)
    module = _TableMod(Hc.space, f_c)
    module.register_buffer("states", torch.arange(len(f_c)))
    res_c = OneStepLanczos(Hc, method="exact", center_c=c0).solve(module, exact=True)
    assert res_c.status == "accepted" and res_c.selected == "lanczos"
    assert abs(res_c.bare_energy_Eh - 0.7402061855670102) < 1e-10
    assert abs(res_c.candidate_energy_Eh - (-1.5352452059890525)) < 1e-10

    # Real case
    Hr = _DenseOp.one_site(h_c.real.clone())
    res_r = OneStepLanczos(Hr, method="exact", center_c=c0).solve(
        _TableMod(Hr.space, f_c.real.clone()), exact=True
    )
    assert abs(res_r.bare_energy_Eh - 1.515596330275229) < 1e-10
    assert abs(res_r.candidate_energy_Eh - (-1.4711777959286383)) < 1e-10

    # Shift H and c by -116, scale f by (1.2 - 0.4j), and change center_c to 1.7 -> identical gain!
    Hsh = _DenseOp.one_site(h_c - 116.0 * torch.eye(4, dtype=torch.complex128))
    res_sh = OneStepLanczos(Hsh, method="exact", center_c=c0 - 116.0).solve(
        _TableMod(Hsh.space, (1.2 - 0.4j) * f_c), exact=True
    )
    res_c2 = OneStepLanczos(Hc, method="exact", center_c=1.7).solve(
        _TableMod(Hc.space, f_c), exact=True
    )
    g_base = res_c.bare_energy_Eh - res_c.candidate_energy_Eh
    assert abs((res_sh.bare_energy_Eh - res_sh.candidate_energy_Eh) - g_base) < 1e-10
    assert abs((res_c2.bare_energy_Eh - res_c2.candidate_energy_Eh) - g_base) < 1e-10

    # Deployed LanczosWavefunction amplitude matches exact Rayleigh quotient
    all_x = torch.arange(4)[:, None]
    g_vec = res_c.state.amplitude(all_x)
    e_phys = (torch.vdot(g_vec, h_c @ g_vec) / torch.vdot(g_vec, g_vec)).real.item()
    assert abs(e_phys - res_c.candidate_energy_Eh) < 1e-11


def test_lanczos_2_rank_one_near_rank_deficient_and_indefinite_gram():
    """Exact eigenstate returns rank_one/no_gain (no ridge), negative Gram returns unresolved."""
    H_diag = _DenseOp.one_site(torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64)))
    f_eig = torch.tensor([1.0, 0.0], dtype=torch.float64)
    res = OneStepLanczos(H_diag, method="exact", center_c=1.0).solve(
        _TableMod(H_diag.space, f_eig), exact=True
    )
    assert res.selected == "bare" and res.status == "no_gain"
    assert res.a_fit["fit"]["status"] == "rank_one"
    assert abs(res.bare_energy_Eh - 1.0) < 1e-12

    # Indefinite Gram (m2 < m1^2 / m0) must be rejected as unresolved (never clamped!)
    bad_fit = lz._solve_lanczos_2x2(np.array([1.0, 2.0, 3.0, 4.0]), c_shift=0.0)
    assert bad_fit["status"] == "unresolved" and "indefinite_gram" in bad_fit["reason"]

    # Negative m2 rejected
    neg_fit = lz._solve_lanczos_2x2(np.array([1.0, 0.0, -0.5, 0.0]), c_shift=0.0)
    assert neg_fit["status"] == "unresolved" and neg_fit["reason"] == "negative_m2"


def test_lanczos_3_node_counterexample_extreme_log_and_single_state_contract():
    """2D exact node counterexample gives 1-sqrt(2), extreme logs stay finite, single-state contract holds."""
    h0 = torch.tensor([[0.0, 1.0j], [-1.0j, 2.0]], dtype=torch.complex128)
    f0 = torch.tensor([1.0, 0.0], dtype=torch.complex128)
    H0 = _DenseOp.one_site(h0)
    res = OneStepLanczos(H0, method="exact", center_c=0.0).solve(
        _TableMod(H0.space, f0), exact=True
    )
    assert res.status == "accepted"
    np.testing.assert_allclose(res.a_fit["moments"], [1.0, 0.0, 1.0, 2.0], atol=1e-12)
    assert abs(res.candidate_energy_Eh - (1.0 - math.sqrt(2.0))) < 1e-12
    assert not hasattr(res.state, "n_states")
    assert not hasattr(res.state, "conditional_log_probs")

    # Deployed state on real QC Hamiltonian works with public apply_operator and handles nodes without NaN
    H_qc = _build_h4_qc(31)
    torch.manual_seed(32)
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
    res_qc = OneStepLanczos(H_qc, method="exact").solve(net, seed=33, exact=True)
    all_x = H_qc.space.index.unrank(torch.arange(H_qc.space.index.dimension, dtype=torch.int64))
    logs = res_qc.state(all_x)
    assert logs.shape == (len(all_x),) and not bool(torch.isnan(logs.real).any())
    h_psi = apply_operator(H_qc, res_qc.state, all_x[:4], method="exact")
    assert h_psi.shape == (4,)
