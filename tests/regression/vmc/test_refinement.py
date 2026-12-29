"""Frozen snapshots, support selection and tail sampling in subspace refinement."""

import math

import pytest
import torch

from nqs_torch.estimator import LanczosWavefunction, ModelSpaceRefinement, SparseBasis
from nqs_torch.estimator._defensive import _DefensiveFermionPrior
from nqs_torch.estimator._refinement_moments import _assemble_mc_moments_a
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import (
    FrozenState,
    RefinedWavefunction,
    SpinAdaptedTransformer,
    SymmetryProjected,
)
from tests._fixtures.dense import _TableState, single_site
from tests._fixtures.excited import ar_system


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("kind", ["refined", "lanczos", "projected"])
def test_deployed_frozen_inputs_keep_their_own_scale_and_storage(kind, device, tmp_path):
    h = single_site(torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64)))
    raw = _TableState.from_vector(h.space, torch.tensor([2.0, 4.0]))
    template = _TableState.from_vector(h.space, torch.tensor([5.0, -3.0]))
    for model in (raw, template):
        model.register_buffer("counter", torch.tensor(1))
    frozen = FrozenState(raw, log_scale_offset=math.log(2))
    spec = FrozenState(template, log_scale_offset=-1.0)
    rows = h.space.index.unrank(torch.arange(2, device=device))
    path = tmp_path / "frozen.pt"
    if kind == "refined":
        wf = RefinedWavefunction(
            h.space,
            n_roots=1,
            network=frozen,
            coef_network=torch.ones(1, 1),
            extra_modules=[FrozenState(raw, log_scale_offset=math.log(4))],
            coef_extra=torch.full((1, 1), 2.0),
        )
        wf.save(path)
        refined = RefinedWavefunction.load(
            path,
            h.space,
            network=spec,
            extra_modules=[lambda: FrozenState(raw)],
            device=device,
        )
        loaded = refined.network
        values = refined.amplitude(rows)
        expected = [2.0, 4.0]
    elif kind == "projected":
        SymmetryProjected(frozen, permutations=[[0]], characters=[1.0]).save(path)
        projected = SymmetryProjected.load(path, model=spec, device=device)
        loaded = projected.model
        values = projected.amplitude(rows)
        expected = [1.0, 2.0]
    else:
        LanczosWavefunction(h, frozen, coeffs=[1.0, 0.25], center_c=0.0).save(path)
        lanczos = LanczosWavefunction.load(path, H=h, model=spec, device=device)
        loaded = lanczos.base_model
        values = lanczos.amplitude(rows)
        expected = [1.25, 1.5]
    spec.verify_immutable()
    assert isinstance(loaded, FrozenState)
    assert not loaded.shares_storage_with(spec)
    assert next(loaded.buffers()).device == rows.device
    assert loaded.space is h.space and loaded.log_scale_offset == math.log(2)
    assert spec.log_scale_offset == -1.0
    torch.testing.assert_close(values, values.new_tensor(expected), atol=1e-13, rtol=1e-13)
    next(loaded.parameters()).zero_()
    with pytest.raises(RuntimeError, match="mutated"):
        loaded.verify_immutable()


def test_scale_digest_and_template_fallback_for_legacy_payloads():
    h = single_site(torch.eye(2))
    raw = _TableState.from_vector(h.space, torch.tensor([1.0, 3.0]))
    model = FrozenState(raw, log_scale_offset=0.75)
    wf = RefinedWavefunction(h.space, n_roots=1, network=model, coef_network=torch.ones(1, 1))
    payload = wf.state_dict_payload()
    payload["frozen_offsets"]["network"] += 0.5
    with pytest.raises(ValueError, match="digest mismatch"):
        RefinedWavefunction.from_state_dict_payload(payload, h.space, network=model)
    model.verify_immutable()
    assert model.log_scale_offset == 0.75
    del payload["frozen_offsets"]
    payload["deploy_digest"] = wf._weights_digest()
    restored = RefinedWavefunction.from_state_dict_payload(payload, h.space, network=model)
    assert restored.deploy_digest() == wf.deploy_digest()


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


class _ScaledAR(_TableState):
    def conditional_log_probs(self, prefix, *, site):
        return self.re.square().log().log_softmax(0).expand(len(prefix), -1)

    def log_born_normalizer(self, *, space, device):
        return self.re.square().sum().log()


def _moments(h, net, n):
    device = next(net.parameters()).device
    prior = _DefensiveFermionPrior(
        h.space, core_rows=None, core_keys=None, ref_row=None, device=device
    )
    return _assemble_mc_moments_a(
        ModelSpaceRefinement(h, n_centers_a=n, n_chains=8, n_discard=2, method="exact"),
        ref_sparse=None,
        anc_sparse=None,
        frozen_net=net,
        net_log_scales=torch.zeros(1, device=device),
        prior=prior,
        c_shift=0.0,
        seed=44,
        device=device,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_scaled_ar_moments_and_frozen_gauge(device):
    h = single_site(torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64)))
    raw = _ScaledAR(h.space, torch.tensor([2.0, 4.0], device=device))
    for state, factor in ((raw, 1.0), (FrozenState(raw, log_scale_offset=0.5), math.exp(-1))):
        overlap, energy, _, diag = _moments(h, state, 16384)
        assert diag["normalized_ar"] and diag["rho_hat"] == 1
        assert overlap.item() == pytest.approx(20 * factor, abs=0.18)
        assert energy.item() == pytest.approx(-12 * factor, abs=0.5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_physical_tail_ar_uses_direct_defensive_mixture(device):
    h, family, x = ar_system(device)
    net = family.state_view(0)
    assert isinstance(net, SpinAdaptedTransformer)
    assert not hasattr(net, "conditional_log_probs")
    overlap, _, _, diag = _moments(h, net, 2048)
    assert diag["normalized_ar"] and diag["rho_hat"] == 1
    expected = net.amplitude(x).abs().square().sum().item()
    assert expected == pytest.approx(1.0, abs=1e-12)
    assert overlap.item() == pytest.approx(expected, abs=0.05)
