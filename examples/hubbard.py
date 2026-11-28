"""Matrix-free exact diagonalization of a four-site Hubbard ring."""

import numpy as np

from nqs_torch import HamiltonianDriver

N_SITES, N_ELEC = 4, 4
T, U = 1.0, 4.0

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
Q = driver.Q
driver.initialize_system(n_sites=N_SITES, target=Q(N_ELEC, 0))

# A. Define local states in Fock order vacuum, up, down, up-down.
basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
up = np.zeros((4, 4))
down = np.zeros((4, 4))
up[1, 0] = up[3, 2] = down[2, 0] = 1
down[3, 1] = -1
ops = {"": np.eye(4), "c": up, "d": up.T, "C": down, "D": down.T, "N": np.diag([0, 0, 0, 1])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * N_SITES, [ops] * N_SITES)

# B. Add both hopping directions and the on-site repulsion.
terms = driver.expr_builder()
for i in range(N_SITES):
    j = (i + 1) % N_SITES
    terms.add_term("cd", [i, j, j, i], -T)
    terms.add_term("CD", [i, j, j, i], -T)
terms.add_term("N", range(N_SITES), U)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))

# C. Compute the ground-state energy from matrix-vector products.
result = H.diagonalize(k=1, representation="matrix_free")
print(f"Basis dimension {H.index.dimension}")
print(f"Ground-state energy {result.eigenvalues.item():.15f}")
