"""Check frozen joint IPI corrections against a full local-coordinate action."""

import pytest
import torch

from nqs_torch.estimator._product_forms import row_action
from nqs_torch.models.vibronic import Features
from tools.validation.ipi_phase6.bath_joint import JointBath
from tools.validation.ipi_phase6.bath_residual import FrozenBath
from tools.validation.ipi_phase6.bath_response import BathResponse
from tools.validation.ipi_phase6.systems import pyrazine


@torch.no_grad()
def test_shared_readout_at_shifted_kets_and_exterior_rows():
    op = pyrazine(4, 4)
    cfg = dict(free_index=0, seed=303, poles=3, relaxed=False, enriched=False)

    b = BathResponse(op, 0, poles=3)
    rng = torch.Generator().manual_seed(990)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.double) * 0.3

    k, n = len(b.indices), len(b.protected)
    item = dict(frame=draw(b.width, 3), theta=draw(2), center=b.energy - 0.01, tau=0.75)
    plain = FrozenBath(op, cfg, item)
    torch.testing.assert_close(JointBath(op, cfg, item).readouts[0], plain.readouts[0])
    strings = torch.tensor([[0, 0, 1, 0], [0, 1, 0, 0]])
    a = draw(b.width)
    a[0] = 0
    frame = torch.zeros(n + k, 1 + k, dtype=torch.double)
    frame[n:, 1:] = torch.eye(k)
    theta = draw(k + 1)
    joint = dict(
        global_column=a, coeff=frame, profiles=draw(2, k), strings=strings, seed=125, theta=theta
    )
    f = JointBath(op, cfg, dict(item, joint=joint))
    hidden = Features(1, k + 1, torch.Generator().manual_seed(125))(
        torch.arange(b.levels, dtype=torch.double)[:, None]
    )
    c = theta * (1 + 0.1 * torch.tanh(theta * hidden))
    torch.testing.assert_close(f.readouts[0], plain.readouts[0] + c[:, :1] * a)
    torch.testing.assert_close(f.readouts[1][:, n:], c[:, 1:])
    x = torch.cartesian_prod(*(torch.arange(op.levels) for _ in range(op.modes)))
    q, h = f.ladder(x, *f.state, 0.91)
    idx = (torch.arange(len(x)), x[:, b.site])
    u = torch.ones(1, 1, dtype=torch.double)
    for local in b.frame.rotation:
        u = torch.kron(u, local.contiguous())
    psi = (u @ q[idx]).reshape((op.levels,) * op.modes)
    _, image = row_action(op, x, lambda y: psi[tuple(y.T)][:, None], 0.91)
    torch.testing.assert_close(h[idx], u.T @ image[:, 0], rtol=1e-11, atol=3e-13)
    for bad in (
        dict(global_column=a + 1),
        dict(theta=theta[:-1]),
        dict(coeff=frame + 1),
        dict(profiles=joint["profiles"] * torch.nan),
    ):
        with pytest.raises(ValueError, match="invalid joint"):
            JointBath(op, cfg, dict(item, joint=joint | bad))
