"""Four-site Hubbard ring in a fixed alpha/beta sector."""

import numpy as np

from nqs_torch import HamiltonianDriver

d = HamiltonianDriver()
d.set_symmetry_groups("U1Fermi", "U1")
Q = d.Q
d.initialize_system(4, target=Q(4, 0))
basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
a = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
b = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, -1, 0, 0]])
ops = {"": np.eye(4), "c": a, "d": a.T, "C": b, "D": b.T, "N": np.diag([0, 0, 0, 1])}
d.ghamil = d.get_custom_hamiltonian([basis] * 4, [ops] * 4)
bonds = [0, 1, 1, 0, 1, 2, 2, 1, 2, 3, 3, 2, 3, 0, 0, 3]
terms = d.expr_builder().add_term("cd", bonds, -1).add_term("CD", bonds, -1)
terms.add_term("N", range(4), 4)
H = d.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))
assert H.to_scipy_csr().nnz == 222
E = H.diagonalize(k=1, representation="matrix_free").eigenvalues.item()
assert abs(E + 2.102748483462075) < 1e-11
print(f"D={H.index.dimension} E0={E:.15f}")
