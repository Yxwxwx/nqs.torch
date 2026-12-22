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


@torch.no_grad()
def test_separable_lift_matches_rotated_dense_hamiltonian():
    from nqs_torch.hamiltonian.vibronic import TwoSurface
    from tools.validation.ipi_phase6.response_probe import ResponseBank
    from tools.validation.ipi_phase6.surface_response import SurfaceResponse

    op = TwoSurface(
        [0.084, 0.102, 0.065],
        [[0.051, 0.0, -0.037], [-0.102, 0.0, 0.089]],
        [0.0, -0.151, 0.0],
        [-0.43, 0.36],
        levels=4,
    )
    response = SurfaceResponse(op, (1, 1, 0))
    x = torch.cartesian_prod(*(torch.arange(op.levels) for _ in range(op.modes)))
    b, h0, v = response.columns(x)
    rotation = torch.ones((1, 1), dtype=torch.float64)
    for local in response.rotation:
        rotation = torch.kron(rotation, local.contiguous())
    original = rotation @ b
    rows = {tuple(z): i for i, z in enumerate(x.tolist())}

    def values(y):
        return original[[rows[tuple(z)] for z in y.tolist()]]

    for t in (0.0, 0.613, 1.0):
        _, hq = row_action(op, x, values, t)
        torch.testing.assert_close(rotation.T @ hq, h0 + t * v, rtol=2e-12, atol=2e-14)
    rhs = v[:, 0]
    torch.testing.assert_close(h0[:, 1] - response.energy * b[:, 1], rhs, atol=2e-8, rtol=1e-7)
    rhs = v[:, 1] - b[:, 0] * (b[:, 0] @ v[:, 1])
    torch.testing.assert_close(h0[:, 2] - response.energy * b[:, 2], rhs, atol=2e-14, rtol=1e-12)
    # An occupation-dependent readout changes across a hopping edge. Its
    # amplitude and each tangent have to be multiplied on the ket side.
    frame2 = SurfaceResponse(op, (0, 1, 0), center=response.energy)
    bank = ResponseBank([response, frame2], 350071)
    bank.scale[1:] *= 1.3
    bank.anchor = torch.tensor([1.0, 0.1, 0.03, -0.1, 0.08, 0.05], dtype=torch.float64)
    model = ProductVibronicNQS(Identity(5), bank, 0, 6, anchor_tangent=True)
    model.theta.copy_(torch.linspace(-0.4, 0.3, 5, dtype=torch.float64))
    panel, free, mixed = bank.action(x, model.theta, False)
    torch.testing.assert_close(panel, model.chart()(x), rtol=1e-12, atol=1e-14)
    d = torch.tensor([0.2, -0.35, 0.8, -1.0, 0.9], dtype=torch.float64)
    torch.testing.assert_close(panel[:, 1:] @ d, model.jvp(x, d), rtol=1e-12, atol=1e-14)
    original = rotation @ panel
    _, hq = row_action(op, x, values, 0.613)
    torch.testing.assert_close(rotation.T @ hq, free + 0.613 * mixed, rtol=2e-12, atol=2e-14)
    for z in response.columns(x[:0]):
        assert z.shape == (0, 3)
    with pytest.raises(ValueError, match="strictly above"):
        SurfaceResponse(TwoSurface([0.1], [[0], [0]], [0.2], [0.1, 0], levels=4), (1,))
