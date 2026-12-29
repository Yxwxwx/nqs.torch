"""Check physical-row proposals and the raw wavefunction norm in the fit moments."""

import math

import pytest
import torch

from nqs_torch.estimator import ModelSpaceRefinement
from nqs_torch.estimator._defensive import _DefensiveFermionPrior
from nqs_torch.estimator._refinement_moments import _assemble_mc_moments_a
from nqs_torch.models import FrozenState, SpinAdaptedTransformer

from .test_ar_born import system
from .test_core import single_site
from .test_model_space_refinement import _TableState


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
    h, family, x = system(device)
    net = family.state_view(0)
    assert isinstance(net, SpinAdaptedTransformer)
    assert not hasattr(net, "conditional_log_probs")
    overlap, _, _, diag = _moments(h, net, 2048)
    assert diag["normalized_ar"] and diag["rho_hat"] == 1
    expected = net.amplitude(x).abs().square().sum().item()
    assert expected == pytest.approx(1.0, abs=1e-12)
    assert overlap.item() == pytest.approx(expected, abs=0.05)
