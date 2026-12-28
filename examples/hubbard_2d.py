"""Lowest eigenpairs of the 2D spinful Fermi–Hubbard model under U(1) × U(1) symmetry.

    python examples/hubbard_2d.py

Builds local Fock operators explicitly via ``HamiltonianDriver`` and ``expr_builder``,
then verifies the lowest three singlet-projection eigenpairs by sparse CSR diagonalization.
"""

import numpy as np

from nqs_torch import HamiltonianDriver
from nqs_torch.lattice import grid_bonds

shape = (2, 3)  # Change to (2, 2, 2) for a cubic lattice.
t, u = 1.0, 4.0
n_sites = int(np.prod(shape))
n_up = n_down = n_sites // 2

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
Q = driver.Q
driver.initialize_system(n_sites=n_sites, target=Q(n_up + n_down, n_up - n_down))

# A. Define the local basis and operators in Fock order vacuum, up, down, up-down.
basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
up = np.zeros((4, 4))
down = np.zeros((4, 4))
up[1, 0] = up[3, 2] = down[2, 0] = 1
down[3, 1] = -1
ops = {
    "": np.eye(4),
    "c": up,
    "d": up.T,
    "C": down,
    "D": down.T,
    "N": np.diag([0, 0, 0, 1]),
}
driver.ghamil = driver.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)

# B. Count each nearest-neighbor bond once and add both hopping directions.
bonds = grid_bonds(shape, periodic=True)
directed = np.concatenate((bonds, bonds[:, ::-1]))
terms = driver.expr_builder()
terms.add_term("cd", directed, -t)
terms.add_term("CD", directed, -t)
terms.add_term("N", range(n_sites), u)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))

# C. Print the lowest three energies and their residuals.
result = H.diagonalize(k=3, device="cpu", representation="csr", tol=1e-10)
print(f"sites={n_sites} bonds={len(bonds)} dimension={H.index.dimension}")
for i, (e, residual) in enumerate(zip(result.eigenvalues.tolist(), result.residuals.tolist())):
    print(f"E[{i}] = {e:.15f} t   relative residual = {residual:.2e}")
