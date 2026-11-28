"""Lowest eigenpairs of the spinful Hubbard model on a 2D lattice."""

import numpy as np

from nqs_torch import HamiltonianDriver

lx, ly = 2, 3
t, u = 1.0, 4.0
n_up, n_down = 3, 3
periodic = True
n_sites = lx * ly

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
bonds = set()
for x in range(lx):
    for y in range(ly):
        i = x * ly + y
        for x_next, y_next in ((x + 1, y), (x, y + 1)):
            if not periodic and (x_next >= lx or y_next >= ly):
                continue
            j = (x_next % lx) * ly + y_next % ly
            if i != j:
                bonds.add((min(i, j), max(i, j)))

directed = [site for i, j in sorted(bonds) for site in (i, j, j, i)]
terms = driver.expr_builder()
terms.add_term("cd", directed, -t)
terms.add_term("CD", directed, -t)
terms.add_term("N", range(n_sites), u)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))

# C. Print the lowest three energies and their residuals.
result = H.diagonalize(k=3, device="cpu", representation="csr", tol=1e-10)
print(f"sites={n_sites} bonds={len(bonds)} dimension={H.index.dimension}")
for i, (e, residual) in enumerate(zip(result.eigenvalues.tolist(), result.residuals.tolist())):
    print(f"E[{i}] = {e:.15f}   relative residual = {residual:.2e}")
