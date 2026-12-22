"""Compare the sampled free-chain response to the full electronic sector."""

import itertools

import torch

from nqs_torch.hamiltonian.vibronic import PeierlsChain
from tools.validation.ipi_phase6 import compact_charge as compact
from tools.validation.ipi_phase6 import mixed_response
from tools.validation.ipi_phase6.banks import prepare
from tools.validation.ipi_phase6.coulomb import with_coulomb


def test_vacuum_response_preserves_first_order_and_support():
    n = 6
    op = PeierlsChain(n)
    occ = torch.tensor([row for row in itertools.product((0, 1), repeat=n) if sum(row) == n // 2])
    d = torch.cat((occ.repeat_interleave(len(occ), 0), occ.repeat(len(occ), 1)), 1)
    changed = d[:, None] != d[None]
    hopping = torch.zeros((len(d), len(d)), dtype=torch.double)
    for i in range(2 * n - 1):
        if i != n - 1:
            hopping -= (
                op.t * ((changed.sum(2) == 2) & changed[:, :, i] & changed[:, :, i + 1]).double()
            )
    for name, sign in (("gs", 1), ("opt0", -1)):
        m, guide, _ = prepare(op, name, 48, 73, response=True, conditioned=True)
        with_coulomb(m, op)
        f, h = compact.actions(op, m.electronic, d)
        q, c = f[:, :2].T
        dv = op.electronic_diagonal(d)
        dv = dv - q.square() @ dv
        a = hopping - (q @ hopping @ q) * torch.eye(len(q), dtype=q.dtype)
        torch.testing.assert_close(h, a @ f, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(a @ c, dv * q)
        target = dv * c - q * (q @ (dv * c))
        coeff, info = compact.project(f, h)
        original = m.electronic(d)[0]
        slot = compact.attach(m, op, coeff)
        b = m.electronic(d)[0][:, slot].flatten()
        torch.testing.assert_close(b, f @ coeff)
        torch.testing.assert_close(b @ q, q.new_zeros(()))
        relative = (a @ b - target).norm() / target.norm()
        assert abs(float(relative) - info["defect"]) < 1e-10 and relative < 1
        assert torch.equal(m.electronic(d)[0][:, : 1 + 7 * n // 2], original[:, : 1 + 7 * n // 2])
        for r in (1 - d, d.flip(1)):
            torch.testing.assert_close(m.electronic(r)[0][:, slot].flatten(), sign * b)
        transform, _ = mixed_response.fit(op, m, guide, 512, 77)
        ids = mixed_response.attach(m, op, transform)
        assert len(ids) == n and not torch.isin(slot, ids).any()
        torch.testing.assert_close(m.electronic(d)[0][:, slot].flatten(), b)


def test_optical_and_ground_connected_response_against_dense_action():
    from tools.validation.ipi_phase6.orbital_mixed import MixedOrbitals, attach

    n = 6
    op = PeierlsChain(n)
    occ = torch.tensor([row for row in itertools.product((0, 1), repeat=n) if sum(row) == n // 2])
    d = torch.cat((occ.repeat_interleave(len(occ), 0), occ.repeat(len(occ), 1)), 1)
    changed = d[:, None] != d[None]
    bonds = []
    for i in range(n - 1):
        bonds.append(
            sum(
                ((changed.sum(2) == 2) & changed[:, :, i + s] & changed[:, :, i + s + 1]).double()
                for s in (0, n)
            )
        )
    hop = -op.t * torch.stack(bonds).sum(0)
    force = (
        0.5
        * op.t
        * op.g
        * torch.nn.functional.pad(torch.stack(bonds), (0, 0, 0, 0, 1, 1)).diff(dim=0)
    )
    eye = torch.eye(len(d), dtype=hop.dtype)
    for label, sign in (("gs", 1), ("opt0", -1)):
        model, _, _ = prepare(op, label, 48, 73, response=True, conditioned=True)
        q = model.electronic.bonds(d)[0]
        shift = hop - (q @ hop @ q) * eye
        v = op.electronic_diagonal(d)
        vc = v - q.square() @ v
        f = force - (q @ (force @ q).T)[:, None, None] * eye
        x = shift + op.omega[:, None, None] * eye
        s = torch.linalg.pinv(shift, hermitian=True, rtol=1e-11) @ (-vc * q)
        t = torch.linalg.solve(x, -(f @ q).unsqueeze(-1)).squeeze(-1)
        rhs = -vc * t - f @ s
        mixed = MixedOrbitals(op, label == "opt0")
        actual = mixed(d)
        check = (x @ actual.T.unsqueeze(-1)).squeeze(-1)
        assert float((check - rhs).norm() / rhs.norm()) < 1e-10
        torch.testing.assert_close(check, rhs, atol=2e-11, rtol=1e-9)
        torch.testing.assert_close(mixed(1 - d), sign * actual, atol=1e-11, rtol=1e-8)
        torch.testing.assert_close(mixed(d.flip(1)), -sign * actual.flip(1), atol=1e-11, rtol=1e-8)
        with_coulomb(model, op)
        coeff, _ = compact.project(*compact.actions(op, model.electronic, d))
        compact.attach(model, op, coeff)
        slots = attach(model, op)
        feat = model.electronic(d)[0][:, slots]
        vib = model.vibration(torch.eye(n, dtype=torch.long))[0][:, slots]
        torch.testing.assert_close(2 * feat @ vib.T, actual, atol=1e-11, rtol=1e-9)
