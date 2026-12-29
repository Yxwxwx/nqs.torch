"""Check proposal support and frozen post-processing without a reference space."""

import pytest
import torch

from nqs_torch.estimator import ModelSpaceRefinement, SparseBasis
from nqs_torch.estimator._defensive import _DefensiveFermionPrior
from nqs_torch.hilbert import Q, Space

from ._dense import _TableState, single_site

devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])


@devices
def test_anchors_alone_can_lower_the_exact_energy(device):
    h = single_site(torch.tensor([[0.0, -1.0], [-1.0, 0.0]], dtype=torch.float64))
    rows = torch.arange(2, device=device)[:, None]
    excited = _TableState.from_vector(h.space, torch.tensor([1.0, -1.0], device=device))
    ground = torch.ones(2, device=device, dtype=torch.float64)
    refiner = ModelSpaceRefinement(h)
    for anchor in (
        SparseBasis.from_arrays(h.space, rows, ground[:, None], device=device),
        _TableState.from_vector(h.space, ground),
    ):
        result = refiner.solve(excited, anchors=anchor, exact=True)
        assert result.status == "accepted" and result.selected == "reference_anchor"
        psi = result.state.amplitude(rows)
        energy = -torch.vdot(psi, psi.flip(0)) / torch.vdot(psi, psi)
        assert energy.item() == pytest.approx(-1, abs=1e-13)


@devices
def test_defensive_proposals_obey_every_charge(device):
    sites = [(Q(), Q(1, 1, i % 2), Q(1, -1, i % 2), Q(2, 0, 0)) for i in range(4)]
    for space in (Space(sites, {0: 4, 1: 0, 2: 1}), Space([(Q(), Q())] * 3)):
        prior = _DefensiveFermionPrior(
            space, core_rows=None, core_keys=None, ref_row=None, device=torch.device(device)
        )
        states = space.index.unrank(torch.arange(space.index.dimension, device=device))
        prob = prior.prob(states)
        assert prob.sum().item() == pytest.approx(1, abs=1e-14)
        draws = prior.sample(8192, torch.Generator(device=device).manual_seed(786))
        assert space.contains(draws).all()
        freq = space.index.rank(draws).bincount(minlength=len(states)) / len(draws)
        torch.testing.assert_close(freq.double(), prob, atol=0.014, rtol=0)


def test_anchor_only_mc_uses_one_paired_comparison():
    h = single_site(torch.tensor([[0.0, -1.0], [-1.0, 0.0]], dtype=torch.float64))
    initial = _TableState.from_vector(h.space, torch.tensor([1.0, -1.0]))
    for invalid, message in (
        (ModelSpaceRefinement(h, alpha=1), "alpha"),
        (ModelSpaceRefinement(h, family_alpha=0), "family_alpha"),
        (ModelSpaceRefinement(h, v_groups=1), "jackknife"),
        (ModelSpaceRefinement(h, thin=0), "thinning"),
    ):
        with pytest.raises(ValueError, match=message):
            invalid.solve(initial, exact=False)
    refiner = ModelSpaceRefinement(
        h,
        method="exact",
        n_centers_a=512,
        n_centers_v=512,
        n_centers_b=512,
        v_groups=4,
        b_groups=4,
        n_chains=8,
        n_discard=8,
    )
    result = refiner.solve(
        initial,
        anchors=_TableState.from_vector(h.space, torch.ones(2)),
        exact=False,
        seed=460,
    )
    assert result.v_selection["bonferroni_tests"] == 1
    assert result.selected == "reference_anchor"
    assert result.v_selection["panel_id"] != result.b_audit["panel_id"]
    assert result.b_audit["paired"]["bare_minus_reference_anchor"]["gain_mEh"] > 1500


@devices
def test_sparse_core_is_local_to_each_solve(device):
    h = single_site(torch.diag(torch.tensor([-2.0, 1.0], dtype=torch.float64)))
    state = _TableState.from_vector(h.space, torch.tensor([0.0, 1.0], device=device))
    ref = SparseBasis.from_arrays(h.space, [[0]], torch.ones(1))
    refiner = ModelSpaceRefinement(h, reference=ref)
    first = refiner.solve(state, exact=True)
    assert first.metadata["c_shift_Eh"] == pytest.approx(-2)
    refiner.H = single_site(torch.diag(torch.tensor([-4.0, 1.0], dtype=torch.float64)))
    next_fit = refiner.solve(state, exact=True)
    assert next_fit.metadata["c_shift_Eh"] == pytest.approx(-4)
    assert next_fit.a_fits["subspaces"]["reference"]["energies_Eh"] == pytest.approx([-4])
    assert first.metadata["c_shift_Eh"] == pytest.approx(-2)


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
