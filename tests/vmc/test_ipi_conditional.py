"""Dense independent oracles for one-site conditional quadrature."""

import pytest
import torch

from nqs_torch.estimator._conditional import conditional_forms
from nqs_torch.sampler._marginal import spectator_guide
from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide


def test_nested_marginal_preserves_joint_pilot_mass():
    g = torch.Generator().manual_seed(6439)
    x = torch.cartesian_prod(*[torch.arange(4)] * 3)
    base = ProductGuide(
        torch.tensor([1, 4]), torch.rand((2, 3, 4), generator=g, dtype=torch.float64)
    )
    law = base
    ids = [0, 4, 8, 12, 37, 38, 63]
    for mass in [0.3, 0.7]:
        law = PilotMixture(law, x[ids], torch.arange(1.0, 8.0, dtype=torch.double), mass=mass)
    joint = law.log_prob(x).exp().reshape(4, 4, 4)
    for site in range(3):
        marginal = spectator_guide(law, site)
        p = marginal.log_prob(x).exp().reshape(4, 4, 4)
        torch.testing.assert_close(p.select(site, 0), joint.sum(site))
        assert torch.count_nonzero(p) == 16
        assert not marginal.draw(200, g)[:, site].any()
    torch.testing.assert_close(law.log_prob(x).exp(), joint.flatten())
    with pytest.raises(ValueError, match="cutoff"):
        spectator_guide(ProductGuide(base.weights, base.tables, total=2), 1)


def test_conditional_forms_preserve_core_hits_nodes_and_chunk_cap():
    g = torch.Generator().manual_seed(88)
    rows = torch.cartesian_prod(*[torch.arange(4)] * 3)
    f = torch.randn((64, 5), generator=g, dtype=torch.complex128)
    f[::6] = 0
    h = torch.randn((64, 64), generator=g, dtype=torch.complex128)
    h = h + h.mH + 5 * torch.eye(64)
    hf = h @ f
    expected = f.mH @ f, f.mH @ hf
    chosen = rows[rows[:, 1] == 0]
    hits = 1 + torch.arange(len(chosen)) % 3
    x = chosen.repeat_interleave(hits, dim=0)
    logp = (hits.double() / len(x)).log().repeat_interleave(hits)
    # A complete fiber, a partial fiber and a duplicate core entry.
    core = rows[[0, 4, 8, 12, 0, 6, 17, 32, 48]]
    visited = []

    def action(block):
        idx = (block * torch.tensor([16, 4, 1])).sum(1)
        visited.append(idx)
        return f[idx], hf[idx]

    for limit in [3, 13, 1024]:
        visited.clear()
        actual = conditional_forms(action, x, logp, 1, 4, core=core, chunk=limit)
        torch.testing.assert_close(actual, expected)
        assert max(map(len, visited)) <= limit
        torch.testing.assert_close(torch.cat(visited).sort().values, torch.arange(64))
    with pytest.raises(ValueError):
        conditional_forms(action, x + 1, logp, 1, 4)
