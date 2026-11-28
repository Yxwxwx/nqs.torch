"""Exact diagonalization of a four-site Heisenberg open chain."""

import numpy as np

from nqs_torch import HamiltonianDriver

N_SITES = 4
J = 1.0

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1")
Q = driver.Q
driver.initialize_system(n_sites=N_SITES, target=Q(0))

# A. Define the local spin-1/2 basis and spin operators.
basis = [(Q(-1), 1), (Q(1), 1)]
raise_spin = np.array([[0.0, 0.0], [1.0, 0.0]])
ops = {"": np.eye(2), "Z": np.diag([-0.5, 0.5]), "P": raise_spin, "M": raise_spin.T}
driver.ghamil = driver.get_custom_hamiltonian([basis] * N_SITES, [ops] * N_SITES)

# B. Add J times the spin exchange on every open-chain bond.
bonds = [site for i in range(N_SITES - 1) for site in (i, i + 1)]
terms = driver.expr_builder()
terms.add_term("ZZ", bonds, J)
terms.add_term("PM", bonds, J / 2)
terms.add_term("MP", bonds, J / 2)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops=""))

# C. Solve in the zero-magnetization sector.
result = H.diagonalize(k=1, representation="csr")
print(f"Ground-state energy {result.eigenvalues.item():.15f}")
