"""Transverse-field Ising model on a rectangular grid, using Pauli matrices."""

from math import prod

import numpy as np
import torch

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.lattice import grid_bonds

shape = (3, 4)
n = prod(shape)
bonds = grid_bonds(shape, periodic=(False, True))  # Open rows, periodic columns.

driver = HamiltonianDriver()
driver.set_symmetry_groups()  # A transverse field changes the total Z projection.
driver.initialize_system(n)
basis = [(driver.Q(), 2)]
ops = {"": np.eye(2), "Z": np.diag([1, -1]), "X": np.array([[0, 1], [1, 0]])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * n, [ops] * n)

terms = driver.expr_builder()
terms.add_term("ZZ", bonds, -1.0)
terms.add_term("X", range(n), -1.25)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops=""))


def log_psi(x):
    return 0.1 * x.sum(dim=1, dtype=torch.float64)


x = torch.zeros((1, n), dtype=torch.int64)
print("Ground energy", H.diagonalize().eigenvalues.item())
print("Local energy at all spins up", local_energy(H, log_psi, x).item())
