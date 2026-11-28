"""Exact diagonalization of a four-site Hubbard–Holstein chain."""

import numpy as np

from nqs_torch import HamiltonianDriver

N_SITES, N_ELEC = 4, 4
N_PH = 3  # Keep occupations 0, 1 and 2 for each mode.
T, U, OMEGA, G = 1.0, 2.0, 0.25, 0.5

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
Q = driver.Q
driver.initialize_system(n_sites=2 * N_SITES, target=Q(N_ELEC, 0))

# A. Order the electronic sites first and the neutral phonon modes second.
electron_basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
up = np.zeros((4, 4))
down = np.zeros((4, 4))
up[1, 0] = up[3, 2] = down[2, 0] = 1
down[3, 1] = -1  # Local Fock order is vacuum, up, down, up-down.
electron_ops = {"": np.eye(4), "c": up, "d": up.T, "C": down, "D": down.T}

phonon_basis = [(Q(0, 0), N_PH)]
raise_phonon = np.diag(np.sqrt(np.arange(1, N_PH)), k=-1)
phonon_ops = {"": np.eye(N_PH), "E": raise_phonon, "F": raise_phonon.T}

site_basis = [electron_basis] * N_SITES + [phonon_basis] * N_SITES
site_ops = [electron_ops] * N_SITES + [phonon_ops] * N_SITES
driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)

# B. Add hopping, repulsion, oscillator energy and on-site density–phonon coupling.
terms = driver.expr_builder()
for i in range(N_SITES - 1):
    bond = [i, i + 1, i + 1, i]
    terms.add_term("cd", bond, -T)
    terms.add_term("CD", bond, -T)

for i in range(N_SITES):
    phonon = i + N_SITES
    terms.add_term("cdCD", [i, i, i, i], U)
    terms.add_term("EF", [phonon, phonon], OMEGA)
    for operator in ("cdE", "cdF", "CDE", "CDF"):
        terms.add_term(operator, [i, i, phonon], G)

H = driver.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))

# C. Solve for the lowest energy in the selected charge sector.
result = H.diagonalize(k=1, representation="csr")
print(f"Basis dimension {H.index.dimension}")
print(f"Ground-state energy {result.eigenvalues.item():.15f}")
