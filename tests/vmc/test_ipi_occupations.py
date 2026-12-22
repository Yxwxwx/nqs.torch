"""Laboratory oscillator numbers in displaced bases, checked by dense summation."""

import numpy as np
import torch

from tools.validation.ipi_phase6.bath_occupations import (
    contributions,
    number_matrices,
    sparse_reference,
)


def test_occupation_edges_against_dense_original_frame():
    gen = torch.Generator().manual_seed(774)
    for dtype in (torch.float64, torch.complex128):

        def rand(*shape):
            return torch.randn(*shape, dtype=dtype, generator=gen)

        u = torch.linalg.qr(rand(3, 3, 3)).Q
        u[0] = torch.eye(3)
        dense = torch.kron(torch.kron(u[0].contiguous(), u[1].contiguous()), u[2].contiguous())
        rows = torch.cartesian_prod(*[torch.arange(3)] * 3)
        v, q = rand(2, len(rows))
        v[1::3] = 0
        q[::4] = 0
        v = v / v.norm()
        mask = v != 0
        ci = sparse_reference(rows[mask].numpy(), v[mask].numpy(), u.numpy())
        expected = (dense @ v).abs().square() @ rows.double()
        np.testing.assert_allclose(ci, expected.numpy(), atol=1e-13)
        op, law = number_matrices(u)
        p = torch.arange(1, len(rows) + 1, dtype=torch.float64)
        p = p / p.sum()
        a, j, k = torch.where(law[torch.arange(3), rows] > 0)
        x = rows[a]
        y = x.scatter(1, j[:, None], k[:, None])
        b = y @ torch.tensor([9, 3, 1])
        weight = p[a] * law[j, x[torch.arange(len(x)), j], k] / 3
        diff, values = contributions(x, j, k, p[a], p[b], q[a], q[b], v[a], v[b], op, law)
        norm = 1 + weight @ diff
        torch.testing.assert_close(norm, q.abs().square().sum())
        torch.testing.assert_close(
            (expected + weight @ values) / norm, (dense @ q).abs().square() @ rows.double() / norm
        )


def test_joint_guide_marginal_and_ladder_node():
    from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide
    from tools.validation.ipi_phase6.bath_marginal import collapse_site, fields

    gen = torch.Generator().manual_seed(188)
    x = torch.cartesian_prod(*[torch.arange(3)] * 3)
    weights = torch.tensor([0.3, 0.7], dtype=torch.float64)
    base = ProductGuide(weights, torch.rand(2, 3, 3, generator=gen, dtype=torch.float64))
    first = PilotMixture(base, x[[0, 3]], weights)
    guide = PilotMixture(first, x[[2, 5]], weights)
    marginal = collapse_site(guide, 1)
    z = x[x[:, 1] == 0]
    original = guide.log_prob(x).exp().reshape(3, 3, 3).sum(1)
    torch.testing.assert_close(marginal.log_prob(z).exp(), original.flatten())

    class Probe:
        site = 1

        def ladder(self, s, slope):
            q = (s[:, 0:1] - torch.arange(3)).double()
            return q, slope * (q + 1)

    def estimate(law, y, integrate):
        q, h = fields(Probe(), (), law, y, integrate=integrate)
        return law.log_prob(y).exp() @ (h - 0.37 * q).square().sum(1)

    torch.testing.assert_close(estimate(guide, x, False), estimate(marginal, z, True))
