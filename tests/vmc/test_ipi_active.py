"""Check the bounded response model against the original independent coordinate oracle."""

import numpy as np
import pytest
import torch

from nqs_torch.estimator._product_forms import row_action
from nqs_torch.models.vibronic import Identity, ProductVibronicNQS
from tools.validation.ipi_phase4.common import reference
from tools.validation.ipi_phase6.active_basis import Core
from tools.validation.ipi_phase6.active_path import Bank, Panels
from tools.validation.ipi_phase6.systems import pyrazine


@torch.no_grad()
def test_selected_response_keeps_exterior_action_and_occupation_keys():
    op = pyrazine(4, 17, shifted=True)
    core = Core(op, 9, 512)
    panels = Panels(core, 512, 67)
    x, h, v = reference("pyra4").operators(16)
    frame = core.frame(core.e0, order=3)
    rank = frame.shape[1]
    bank = Bank(core, frame, torch.ones((512, rank - 1), dtype=torch.float64))
    model = ProductVibronicNQS(Identity(rank - 1), bank, 0, rank, anchor_tangent=True)
    model.theta.copy_(torch.linspace(-0.3, 0.2, rank - 1, dtype=torch.float64))
    rows = torch.from_numpy(x).long()
    q = model.amplitude(rows)
    assert torch.count_nonzero(q) <= len(core.states)
    action = (h + 0.41 * v) @ q.numpy()
    assert np.linalg.norm(action[q.numpy() == 0]) > 1.0e-5
    pos = {tuple(z): i for i, z in enumerate(x)}
    test = torch.cat((core.x[:23], panels.edges[:28], core.x[:4]))
    indices = [pos[tuple(z)] for z in test.tolist()]
    value, actual = row_action(op, test, lambda z: model.amplitude(z)[:, None], 0.41)
    torch.testing.assert_close(value[:, 0], q[indices])
    np.testing.assert_allclose(actual[:, 0], action[indices], atol=1.0e-12)
    assert model.amplitude(test[:0]).numel() == 0
    invalid = core.x.clone()
    invalid[1] = invalid[0]
    with pytest.raises(ValueError, match="selected"):
        Core(op, 9, 512, selected=invalid)
