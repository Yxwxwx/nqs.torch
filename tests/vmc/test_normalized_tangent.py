"""Independent normalized one-column directions at a moving amplitude node."""

import math

import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.models import FrozenState, StateCollection
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.sampler import ExactSum, MeasureBatch, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState

from ._dense import _TableState
from .test_core import single_site


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_normalized_scalar_tangent_matches_dense_projection(device):
    _check_projection(device, SampleParallel())


@pytest.mark.distributed
def test_normalized_scalar_tangent_across_ranks(distributed_device):
    _check_projection(distributed_device, SampleParallel(torch.distributed.group.WORLD))


def _check_projection(device, parallel):
    start, count = parallel.partition(3)
    part = slice(start, start + count)
    h = torch.tensor([[1, -0.5j, 0], [0.5j, 2, 1], [0, 1, 3]], dtype=torch.complex128)
    op = single_site(h)
    psi = torch.tensor([1, 0, 2j], dtype=h.dtype, device=device)
    ref = torch.tensor([1j, 1, 0], dtype=h.dtype, device=device)
    model = StateCollection([_TableState(op.space, psi.real, psi.imag)])
    frozen = FrozenState(_TableState(op.space, ref.real, ref.imag))
    rows = torch.arange(3)[part, None]
    weights = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64)[part]
    basis = torch.eye(3, dtype=h.dtype, device=device)
    unit = psi / psi.norm()
    jac = (basis - unit[:, None] * unit.conj()) @ torch.cat((basis, 1j * basis), 1) / psi.norm()
    design = torch.cat((jac[part].real, jac[part].imag))
    direction = torch.arange(1, 7, device=device, dtype=torch.float64)
    for guided in (True, False):
        sampling = NESMetropolis(mode="guided") if guided else ExactSum()
        state = MultiState(
            op.space, model=model, sampling=sampling, chunk_size=2, parallel=parallel
        )
        if guided:
            objective = NES()
            effective = h.to(device)
        else:
            objective = OverlapPenalty(references=[frozen], beta=1.5)
            effective = h.to(device) + 1.5 * torch.outer(ref, ref.conj()) / ref.abs().square().sum()
        rhs = 2 * (effective @ unit - unit * torch.vdot(unit, effective @ unit))
        force = (jac.mH @ rhs).real
        for offset in (0.0, -2000.0, 2000.0):
            log_u = weights.log() + offset
            batch = (
                TupleBatch(rows[:, None], log_u, weights=weights)
                if guided
                else MeasureBatch(rows, log_u, weights=weights)
            )
            state.set_fixed_batch(batch)
            ev = objective.evaluate(op, state, need_tangent=True)
            assert ev.tangent is not None and ev.target is not None
            assert math.isfinite(float(ev.loss))
            torch.testing.assert_close(ev.force, force, atol=2e-12, rtol=2e-12)
            torch.testing.assert_close(ev.tangent.design_matrix(), design, atol=2e-12, rtol=2e-12)
            torch.testing.assert_close(
                ev.tangent.jvp(direction), jac[part] @ direction.to(h.dtype), atol=2e-12, rtol=2e-12
            )
            torch.testing.assert_close(
                ev.tangent.adjoint_euclidean(ev.target), force, atol=2e-12, rtol=2e-12
            )

    model.requires_grad_(False)
    frozen_ev = objective.evaluate(op, state, need_tangent=True)
    assert frozen_ev.tangent is not None
    assert frozen_ev.tangent.design_matrix().shape == (2 * count, 0)
