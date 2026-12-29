"""Independent fixed-basis oracles for ED and local energy through one operator."""

from functools import reduce

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, Q, exact, local_energy
from nqs_torch.hamiltonian import (
    Connections,
    PackedConnections,
    PackedRows,
    PreparedRows,
)
from nqs_torch.hilbert import Space
from nqs_torch.lattice import grid_bonds
from nqs_torch.vqs import FullSumState

devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])


def test_grid_bonds_and_one_particle_hubbard():
    assert grid_bonds((1,), periodic=True).shape == (0, 2)
    assert grid_bonds((2, 3), periodic=True).shape == (9, 2)
    with pytest.raises(ValueError, match="periodic"):
        grid_bonds((2, 3), periodic=(True,))
    shape = (2, 3, 2)
    n = int(np.prod(shape))
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    q = driver.Q
    driver.initialize_system(n, target=q(1, 1))
    basis = [(q(0, 0), 1), (q(1, 1), 1), (q(1, -1), 1), (q(2, 0), 1)]
    up = np.zeros((4, 4))
    up[1, 0] = up[3, 2] = 1
    ops = {"": np.eye(4), "c": up, "d": up.T, "N": np.diag([0, 0, 0, 1])}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * n, [ops] * n)
    for periodic in (False, True):
        pairs = grid_bonds(shape, periodic=periodic)
        assert len(pairs) == (24 if periodic else 20)
        b = driver.expr_builder()
        b.add_term("cd", pairs, -1).add_term("cd", pairs[:, ::-1], -1)
        b.add_term("N", range(n), 3.0)
        h = driver.get_hamiltonian(b.finalize())
        # Open length-two axes have eigenvalues ±1. The length-three ring has -2,1,1.
        expected = -2 - (2 if periodic else np.sqrt(2))
        assert h.diagonalize().eigenvalues.item() == pytest.approx(expected, abs=1e-11, rel=0)


@devices
def test_binary_one_and_two_site_flips(device):
    n = 4
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(n)
    for phase in (1, 1j):
        flip = np.array([[0, phase], [np.conj(phase), 0]])
        z = np.diag([1, -1])
        ops = {"": np.eye(2), "Z": z, "X": flip}
        driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * n, [ops] * n)
        b = driver.expr_builder().add_const(0.25)
        dense = 0.25 * np.eye(2**n, dtype=flip.dtype)
        for name, sites, weight in [
            ("ZZ", grid_bonds((n,), periodic=True), -0.9),
            ("XX", [(1, 3)], 0.2),
            ("Z", [(2,)], -0.1),
            ("X", [(i,) for i in range(n)], -1.25),
        ]:
            b.add_term(name, sites, weight)
            for row in sites:
                factors = [np.eye(2)] * n
                for site, label in zip(row, name, strict=True):
                    factors[site] = ops[label]
                dense += weight * reduce(np.kron, factors)
        h = driver.get_hamiltonian(b.finalize(fermionic_ops=""))
        np.testing.assert_allclose(h.to_scipy_csr(chunk_size=3).toarray(), dense, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(h.as_linear_operator() @ np.eye(16)), dense, atol=1e-13
        )
        result = h.diagonalize(device=device, representation="matrix_free", k=2)
        np.testing.assert_allclose(
            result.eigenvalues.cpu(), np.linalg.eigvalsh(dense)[:2], rtol=0, atol=1e-10
        )
        x = h.index.unrank(torch.arange(16, device=device))

        def model(states):
            return states.sum(1, dtype=torch.float64) * (0.1 + 0.15j)

        psi = model(x).exp()
        expected = torch.as_tensor(dense, dtype=psi.dtype, device=device) @ psi / psi
        torch.testing.assert_close(local_energy(h, model, x), expected, rtol=0, atol=1e-12)


@devices
def test_external_ed_uses_the_same_prepared_rows_as_local_energy(device):
    class Field:
        space = Space([(Q(), Q())] * 3)
        dtype = torch.float64
        calls = 0
        capacity = 1

        def connections(self, x):
            offsets = torch.arange(len(x) + 1, device=x.device)
            values = x.new_full((len(x),), -0.5, dtype=self.dtype)
            return Connections(x[:, 0].double(), offsets, x ^ x.new_tensor([0, 0, 1]), values)

        def prepare_rows(self, *, device, execution):
            self.calls += 1
            shifts = torch.arange(3, device=device)

            def evaluate(x):
                assert x.device == device
                rows = self.connections(x)
                centers = (x << shifts).sum(1)
                packed = PackedConnections(
                    rows.diagonal, rows.row_offsets, centers ^ 4, rows.values
                )
                return PackedRows(centers, packed, 1)

            return PreparedRows(evaluate, capacity=self.capacity)

    class Trial(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.zeros((), dtype=torch.float64, device=device))

        def forward(self, rows):
            return self.theta * rows[:, 0].double()

    h = Field()
    x = torch.ones((3, 3), dtype=torch.int64, device=device)
    torch.testing.assert_close(
        local_energy(h, lambda y: y[:, 0].double(), x), x[:, 0] * 0.5, check_dtype=False
    )
    assert h.calls == 1
    for representation in ("csr", "matrix_free"):
        h.calls = 0
        for execution in ("torch", "auto"):
            result = exact.diagonalize(
                h, device=device, execution=execution, representation=representation
            )
            assert result.eigenvalues.item() == pytest.approx(-0.5, abs=1e-11, rel=0)
            assert h.calls == int(execution == "auto")
    for execution in ("torch", "auto"):
        h.calls = 0
        state = FullSumState(h.space, Trial(), execution=execution, chunk_size=3)
        energy, (grad,) = state.expect_and_grad(h)
        # <H> = sigmoid(2 theta) - 1/2 for a tilt on the first site.
        assert energy.item() == pytest.approx(0, abs=1e-13)
        assert grad.item() == pytest.approx(0.5, abs=1e-13)
        assert h.calls == int(execution == "auto")
    h.capacity = 128
    with pytest.raises(MemoryError, match="one complete matrix row"):
        FullSumState(h.space, Trial(), memory_budget_bytes=4096).expect(h)
    h.capacity = 0
    with pytest.raises(ValueError, match="capacity"):
        FullSumState(h.space, Trial()).expect(h)
    with pytest.raises(ValueError, match="capacity"):
        exact.diagonalize(h)
