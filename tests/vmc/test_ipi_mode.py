"""Condition the weak solve without changing the physical approval stream."""

from types import SimpleNamespace

import pytest
import torch

from nqs_torch.driver import ProductPolicy, VibronicPath
from nqs_torch.driver._product_transport import _solve
from nqs_torch.estimator._product_forms import joint_forms
from nqs_torch.hamiltonian.vibronic import PeierlsChain, TwoSurface
from nqs_torch.models.vibronic import orbital_frame
from nqs_torch.sampler.vibronic import DeterminantGuide, PilotMixture, ProductGuide, ProductPanels
from tools.validation.ipi_phase6.step import make


def test_joint_conditioning_uses_full_pilot_marginal_after_electronic_sites():
    op = PeierlsChain(2, nmax=2)
    seed = 78415
    law = ProductGuide(
        torch.ones(2),
        torch.rand((2, 2, 3), generator=torch.Generator().manual_seed(seed), dtype=torch.double),
    )
    law = PilotMixture(
        law,
        torch.tensor([[0, 0], [0, 1], [2, 1]]),
        torch.tensor([2.0, 4.0, 1.0], dtype=torch.double),
    )
    e = DeterminantGuide(orbital_frame(2), optical=True)
    panels = ProductPanels(e, law, 256, seed)

    def chart(x):
        return torch.stack((x[:, 0], x[:, 5], x[:, 2] * x[:, 4]), 1).double()

    actual = _solve(op, chart, panels, 0.4, "joint", 1)
    assert panels.cursor == 2 and panels.vibration is law
    panels.cursor = 0
    (d, logd), (y, _) = panels.pools()
    x = torch.cat((d, y), 1).repeat_interleave(3, 0)
    x[:, -1] = torch.arange(3).repeat(len(y))
    marginal = law.log_prob(x[:, 4:]).reshape(-1, 3).logsumexp(1)
    density = (
        logd + marginal - torch.log(torch.tensor(3.0, dtype=torch.double))
    ).repeat_interleave(3)
    expected = joint_forms(op, chart, x, density, 0.4)
    torch.testing.assert_close(actual, expected, atol=1.0e-10, rtol=1.0e-12)


def test_one_site_sum_eliminates_randomness_and_preserves_restarts(tmp_path):
    op = TwoSurface([0.1], [[0.0], [0.0]], [0.2], [-0.5, 0.5], levels=4)
    guide = ProductGuide(torch.ones(1), torch.ones((1, 1, 4), dtype=torch.double))
    panels = ProductPanels(None, guide, 8, 75)

    def chart(x):
        return torch.eye(4, dtype=torch.double)[x[:, 0]]

    d = torch.arange(4, dtype=torch.double)
    x = torch.diag((d[1:] / 2).sqrt(), 1)
    expected = torch.diag((d + 0.5) * 0.1 + 0.5 * (-1.0) ** d) + 0.2 * (x + x.T)
    for _ in range(2):
        s, k = _solve(op, chart, panels, 1.0, "joint", 0)
        torch.testing.assert_close(s, torch.eye(4, dtype=torch.double))
        torch.testing.assert_close(k, expected)

    args = SimpleNamespace(device="cpu", m=12, seed=104109, count=256)

    def attempt(limit, mode, resume=False):
        vmc = make(("bedt", 2, 24, "16"), args)
        trace = []
        initial = vmc.state.sampling.vibration
        policy = ProductPolicy(1.0e-14, corrections=1, sum_mode=mode)
        result = vmc.transport(
            path=VibronicPath(vmc.H),
            target=(16,),
            policy=policy,
            checkpoint=tmp_path / "c.pt",
            resume=resume,
            max_attempts=limit,
            callback=trace.append,
        )
        assert initial is vmc.state.sampling.vibration
        assert result.accepted == 0
        return trace[-1]["events"]

    with pytest.raises(ValueError, match="joint"):
        ProductPolicy(0.004, backend="pools", sum_mode=0)
    with pytest.raises(ValueError, match="layout"):
        attempt(1, 2)
    last = attempt(2, 0)
    attempt(1, 0)
    for mode in (None, 1):
        with pytest.raises(ValueError, match="checkpoint mismatch"):
            attempt(1, mode, True)
    assert last == attempt(1, 0, True)
