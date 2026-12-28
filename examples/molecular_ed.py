"""Resolve H₂ by electron number, spin projection, and D₂h irrep using arrays only.

    python examples/molecular_ed.py

Compiles compressed 8-fold chemist integrals directly into ``AbelianPG`` symmetry sectors
without requiring PySCF.
"""

import numpy as np

from nqs_torch import HamiltonianDriver

# A. RHF/STO-3G integrals in Hartree for H₂ at 0.74 Å, ordered as Ag (0) and B1u (5).
h1e = np.diag([-1.2533097866459775, -0.4750688487721778])
# The six s8 entries are (00|00), (10|00), (10|10), (11|00), (11|10), (11|11).
g2e = np.array(
    [0.6747559268144483, 0, 0.181210462015197, 0.6637114013508135, 0, 0.6976515044904626]
)
ecore = 0.7151043390810812

# B. Diagonalize the Ag and B1u two-electron sectors separately.
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
Q = driver.Q
for irrep, label in [(0, "Ag"), (5, "B1u")]:
    driver.initialize_system(2, target=Q(2, 0, irrep), orb_sym=[0, 5])
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)
    result = H.diagonalize(k=2, representation="dense")
    for root, energy in enumerate(result.eigenvalues.tolist()):
        print(f"{label:3}  root {root}  E = {energy:.12f} Eh")
