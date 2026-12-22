"""Verify a shared neural readout against the physical sparse operator."""

import itertools

import torch

from nqs_torch.estimator._product_forms import row_action
from nqs_torch.hamiltonian.vibronic import PeierlsChain
from tools.validation.ipi_phase6 import compact_charge, orbital_mixed
from tools.validation.ipi_phase6.banks import prepare
from tools.validation.ipi_phase6.cloud import CloudState
from tools.validation.ipi_phase6.coulomb import with_coulomb


def test_shared_cloud_projection_and_tangent():
    n = 6
    op = PeierlsChain(n)
    gen = torch.Generator().manual_seed(4511)
    y = torch.tensor([p for p in itertools.product(range(op.levels), repeat=n) if sum(p) in (3, 4)])
    for name in ("gs", "opt0"):
        base, guide, _ = prepare(op, name, 48, 73, response=True, conditioned=True)
        assert guide is not None
        with_coulomb(base, op)
        compact_charge.attach(base, op, torch.zeros(2 * n + 5, dtype=torch.double))
        orbital_mixed.attach(base, op)
        model = CloudState(base, guide, 512, 754, op)
        x = torch.cat((guide.draw(len(y), gen), y), 1)

        def terms(rows):
            d = rows[:, : 2 * n]
            b = rows[:, 2 * n :]
            left = model.emission(d, True)
            right = model.emission(b, False)
            q = left[:, 0]
            u = left[:, 1:] + q[:, None] * model.displacement
            single = (u * b).sum(1) * (b.sum(1) == 1)
            pair = (b[:, :-1] * b[:, 1:]).double() @ model.pairs
            first = single + q * pair * (b.sum(1) == 2)
            return torch.stack((first, (left * right).sum(1)), 1)

        values, free = row_action(op, x, terms, 0.0)
        _, coupled = row_action(op, x, terms, 1.0)
        j = torch.arange(1, n // 2 + 1, dtype=torch.double)
        eps = -2 * op.t * (torch.pi * j / (n + 1)).cos()
        e = 2 * (eps.sum() - (eps[-1] if name == "opt0" else 0.0)) + op.omega.sum() / 2
        defect = free[:, 1] - e * values[:, 1] + coupled[:, 0] - free[:, 0]
        assert values[:, 1].norm() > 1e-5
        torch.testing.assert_close(defect, torch.zeros_like(defect), atol=1e-12, rtol=0.0)
        with torch.no_grad():
            model.theta.normal_(std=0.02, generator=gen)
        x[::2, 2 * n :] = 0
        for selected in ([0, model.slot, 3], [2, 3, 4]):
            ids = torch.tensor(selected)
            phi = model.chart(ids)(x)
            delta = torch.zeros_like(model.theta)
            delta[ids] = torch.randn(len(ids), dtype=torch.double, generator=gen)
            value, tangent = model.amplitude(x), model.jvp(x, delta)
            torch.testing.assert_close(phi[:, 0], value, atol=1e-14, rtol=1e-11)
            torch.testing.assert_close(phi[:, 1:] @ delta[ids], tangent, atol=1e-14, rtol=1e-11)
            torch.testing.assert_close(model.amplitude(x, log_scale=1.0), value / torch.e)
        a, b, *_ = model.factor_values(x[:, : 2 * n], x[:, 2 * n :])
        torch.testing.assert_close((a * b).sum(1), model.amplitude(x))


def test_bond_guide_accounts_for_saturation_and_hidden_paths():
    from nqs_torch.sampler.vibronic import ProductGuide
    from tools.validation.ipi_phase6.bond_guide import BondGuide

    for n, levels in [(2, 2), (4, 3), (4, 6)]:
        base = ProductGuide(torch.ones(1), torch.ones((1, n, levels), dtype=torch.double))
        law = BondGuide(base)
        basis = torch.tensor(list(itertools.product(range(levels), repeat=n)))
        weights = torch.tensor([levels**i for i in reversed(range(n))])
        p = law.log_prob(basis).exp()
        assert p.min() > 0
        assert law.log_prob(basis[:0]).shape == (0,)
        powers = torch.arange(levels, dtype=torch.double)
        single = law.ratio**powers
        single[:-1] *= 1 - law.ratio
        raw = single[basis].prod(1)
        ref = torch.zeros_like(p)
        for edges in itertools.product((0, 1), repeat=n - 1):
            k = sum(edges)
            shifted = basis.clone()
            shifted[:, :-1] += torch.tensor(edges)
            shifted[:, 1:] += torch.tensor(edges)
            rows = shifted.clamp_max_(levels - 1) @ weights
            ref.scatter_add_(0, rows, law.bond**k * (1 - law.bond) ** (n - 1 - k) * raw)
        torch.testing.assert_close(p, 0.5 * (ref + 1 / len(p)), atol=1e-14, rtol=1e-12)
        draws = law.draw(65536, torch.Generator().manual_seed(462))
        mass = torch.bincount(draws @ weights, minlength=len(p)) / len(draws)
        assert (mass - p).abs().max() < 0.01
