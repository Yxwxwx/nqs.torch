"""Checks of sampled electron-phonon and vacuum charge responses."""

import itertools

import torch

from nqs_torch.hamiltonian.vibronic import PeierlsChain
from tools.validation.ipi_phase6.banks import prepare
from tools.validation.ipi_phase6.coulomb import add_charge_products, with_coulomb
from tools.validation.ipi_phase6.dressed import add_dressing
from tools.validation.ipi_phase6.linked import add_linked
from tools.validation.ipi_phase6.mixed_response import attach, fit, mixed_actions


def _rows(n):
    occ = torch.tensor([s for s in itertools.product((0, 1), repeat=n) if sum(s) == n // 2])
    return torch.cat((occ.repeat_interleave(len(occ), 0), occ.repeat(len(occ), 1)), 1)


def test_coulomb_products_keep_nodes_and_first_order_responses():
    n = 6
    op = PeierlsChain(n)
    d = _rows(n)
    z = (d[:, :n] + d[:, n:] - 1).double()
    lags = torch.stack([(z[:, : n - k] * z[:, k:]).sum(1) / (n - k) ** 0.5 for k in range(n)], 1)
    for target, sign in (("gs", 1), ("opt0", -1)):
        m, _, _ = prepare(op, target, 64, 77, response=True, conditioned=True)
        with_coulomb(m, op)
        base = m.electronic
        orig = base(d)[0]
        a = orig[:, :1]
        c = orig[:, base.slot + 1, None]
        v = op.electronic_diagonal(d)[:, None]
        dv = v - (a.square() * v).sum()
        add_charge_products(m, op)
        slots = m.electronic.slots
        got = m.electronic(d)[0]
        assert torch.equal(got[:, : 1 + 7 * n // 2], orig[:, : 1 + 7 * n // 2])
        torch.testing.assert_close(
            got[:, slots], torch.cat([c * lags, dv * c, dv * a, dv.square() * a], 1)
        )
        for partner in (1 - d, d.flip(1)):
            torch.testing.assert_close(m.electronic(partner)[0][:, slots], sign * got[:, slots])
        assert torch.equal(
            m.vibration.products[slots], m.vibration.products[0].expand(len(slots), -1, -1)
        )


def test_sampled_mixed_electronic_equation_and_parities():
    n = 4
    op = PeierlsChain(n)
    d = _rows(n)
    same = d[:, None, :] == d[None, :, :]
    # Construct each spin-summed nearest-neighbor hop independently.
    bonds = []
    for i in range(n - 1):
        b = torch.zeros((len(d), len(d)), dtype=torch.double)
        for j in (i, i + n):
            b += ((~same).sum(2) == 2) & (~same[:, :, j]) & (~same[:, :, j + 1])
        bonds.append(b)
    kinetic = -op.t * torch.stack(bonds).sum(0)
    zero = torch.zeros_like(bonds[0])
    force = torch.stack([*bonds, zero]) - torch.stack([zero, *bonds])
    force *= 0.5 * op.t * op.g
    for target, sign in (("gs", 1), ("opt0", -1)):
        m, guide, _ = prepare(op, target, 48, 17, response=True, conditioned=True)
        add_linked(m, op)
        add_dressing(m, op)
        data, image, rhs = mixed_actions(op, m.electronic, d)
        q = data[:, 0]
        free = kinetic - torch.eye(len(q), dtype=q.dtype) * (q @ kinetic @ q)
        torch.testing.assert_close(image, free @ data)
        diag = op.electronic_diagonal(d)
        dv = diag - q.square() @ diag
        g = force - (q @ force @ q)[:, None, None] * torch.eye(len(q), dtype=q.dtype)
        charge = -torch.linalg.pinv(free, rtol=1e-10) @ (dv * q)
        shifted = free + op.omega[:, None, None] * torch.eye(len(q), dtype=q.dtype)
        first = -torch.linalg.solve(shifted, (g @ q).unsqueeze(2)).squeeze(2).T
        torch.testing.assert_close(
            rhs, -dv[:, None] * first - (g @ charge).T, atol=1e-11, rtol=1e-9
        )
        frozen, metrics = fit(op, m, guide, 512, 88)
        assert metrics and frozen.isfinite().all()
        slots = attach(m, op, frozen)
        c = m.electronic(d)[0][:, slots]
        assert c.norm() > 0
        torch.testing.assert_close(m.electronic(1 - d)[0][:, slots], sign * c)
        torch.testing.assert_close(
            m.electronic(d.flip(1))[0][:, slots], sign * c * m.vibration.characters[slots]
        )
