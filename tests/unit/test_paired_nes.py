"""Paired volume integration on a nontrivial one-electron eigenspace."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch.models import KramersAdaptedNNBF, KramersPairedStates
from nqs_torch.objective import NES
from nqs_torch.sampler import NESMetropolis, QuaternionicMetropolis, TupleBatch
from nqs_torch.vqs import MultiState

from .test_kramers import _qc


class _Probe(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.u = nn.Parameter(torch.tensor(value, dtype=torch.float64))

    def forward(self, x):
        return x[:, 0] + self.u * x[:, 2]


def _problem(value):
    h = np.kron([[0.0, 0.25], [0.25, 1.0]], np.eye(2)).astype(complex)
    H = _qc(h, np.zeros((4,) * 4, complex), 1)
    model = KramersPairedStates(H.space, _Probe(value), forward_returns="amplitude")
    sampler = QuaternionicMetropolis(beta=0.85, n_chains=4, n_discard=2)
    state = MultiState(H.space, model=model, sampling=sampler, n_samples=12)
    return H, model, sampler, state


def _objective(**opts):
    return NES(energy_reduction="mean", born_estimator="marginal", **opts)


def test_analytic_one_pair_and_the_missing_node_force():
    x = torch.eye(4, dtype=torch.int64)
    for value in (0.0, 0.2):
        H, model, sampler, state = _problem(value)
        if not value:
            with pytest.raises(ValueError, match="absent pair support"):
                sampler.check_support(model, x)
        else:
            sampler.check_support(model, x)
        n = 1 if not value else 2
        r = torch.tensor([1.0, value**2], dtype=torch.float64)[:n]
        lm = r.log() - 0.85 * (r + 1e-8).log()
        state.set_fixed_batch(
            TupleBatch(
                x[: 2 * n].view(n, 2, 4),
                lm,
                weights=lm.softmax(0),
                guide_identity=sampler.measure.identity,
                quaternionic=sampler.measure,
                model_revision=state.model.version_signature(),
            )
        )
        v = _objective().evaluate(H, state, need_tangent=True)
        assert v.diagnostics["marginal_iterations"] == 0
        assert v.loss.item() == pytest.approx((value**2 + 0.5 * value) / (1 + value**2))
        derivative = (2 * value + 0.5 - 0.5 * value**2) / (1 + value**2) ** 2
        if value:
            assert v.force.item() == pytest.approx(derivative, abs=1e-11)
            assert v.tangent is not None and v.target is not None
            a = v.tangent.design_matrix()
            assert (a.T @ v.target).item() == pytest.approx(derivative, abs=1e-11)
            assert (a.T @ a).item() == pytest.approx(1 / (1 + value**2) ** 2, abs=1e-11)
        else:
            assert derivative == 0.5 and v.force.item() == 0.0


def test_mismatched_law_revision_and_tyler_saturation():
    H, model, sampler, state = _problem(0.2)
    b = state.draw_tuple_batch()
    for obj in (
        NES(),
        _objective(adaptive_draws=True),
        _objective(root_weights=(2.0, 1.0)),
        _objective(coalesce_tuples=True),
    ):
        with pytest.raises(ValueError, match="quaternionic"):
            obj.evaluate(H, state)
    obj = _objective()
    for invalid in (
        replace(b, quaternionic=None),
        replace(b, log_measure=b.log_measure + 1),
        replace(b, configurations=b.configurations[:, [0, 0]]),
    ):
        state.set_fixed_batch(invalid)
        with pytest.raises(ValueError):
            obj.evaluate(H, state)
    state.set_fixed_batch(b)
    with torch.no_grad():
        next(model.parameters()).add_(0.1)
    with pytest.raises(ValueError, match="stale"):
        obj.evaluate(H, state)
    state.sampling = NESMetropolis(mode="born")
    with pytest.raises(ValueError, match="quaternionic"):
        obj.evaluate(H, state)
    state = MultiState(
        H.space, model=KramersAdaptedNNBF(H.space, n_pairs=2), sampling=sampler, n_samples=6
    )
    with pytest.raises(ValueError, match="saturated"):
        obj.evaluate(H, state)
    dup = KramersPairedStates(H.space, [_Probe(0.3), _Probe(0.3)], forward_returns="amplitude")
    with pytest.raises(ValueError, match="rank"):
        MultiState(H.space, model=dup, sampling=sampler, n_samples=6).draw_tuple_batch()
