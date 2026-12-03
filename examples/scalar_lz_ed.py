"""Two electrons in three axial spatial orbitals, using only NumPy and nqs.torch."""

import numpy as np

from nqs_torch import HamiltonianDriver

m_l = (-1, 0, 1)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "LZ")
driver.initialize_system(len(m_l), target=driver.Q(2, 0, 0))
modes = [driver.Q(1, spin, m) for m in m_l for spin in (1, -1)]

h1 = np.diag([0.3, -0.4, 0.3])
g2 = np.zeros((3, 3, 3, 3), dtype=np.complex128)
# Scatter two m=0 electrons into m=-1 and +1, and include the adjoint.
g2[0, 1, 2, 1] = g2[2, 1, 0, 1] = 0.12j
g2[1, 0, 1, 2] = g2[1, 2, 1, 0] = -0.12j

H = driver.get_qc_hamiltonian(
    h1e=h1,
    g2e=g2,
    ecore=0.25,
    orbital_layout="spatial",
    orbital_charges=modes,
    integral_layout="general_s1",
)
solution = H.diagonalize(k=1, representation="dense")
print(f"M_L=0, dimension {H.index.dimension}")
print(f"E0 {solution.eigenvalues[0]:.12f} Eh, residual {solution.absolute_residuals[0]:.2e} Eh")
