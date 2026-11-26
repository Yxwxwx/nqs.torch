"""One occupied spinless orbital coupled to a truncated, neutral oscillator."""

import numpy as np

from nqs_torch import HamiltonianDriver, Q

d = HamiltonianDriver()
d.initialize_system(2, sector={"n": 1})
plus = np.diag(np.sqrt([1.0, 2.0]), -1)
d.ghamil = d.get_custom_hamiltonian(
    [[(Q(0, 0, 0), 1), (Q(1, 0, 0), 1)], [(Q(0, 0, 0), 3)]],
    [{"": np.eye(2), "N": np.diag([0, 1])}, {"": np.eye(3), "E": plus, "F": plus.T}],
    site_parity=[[0, 1], [0, 0, 0]],
)
b = d.expr_builder().add_term("EF", [1, 1], 0.7)
b.add_term("NE", [0, 1], 0.25).add_term("NF", [0, 1], 0.25)
H = d.get_hamiltonian(b.finalize(fermionic_ops=""))
A = H.to_scipy_csr()
expected = np.diag([0, 0.7, 1.4]) + 0.25 * (plus + plus.T)
np.testing.assert_allclose(A.toarray(), expected, atol=1e-12)
print(A.toarray())
print(H.diagonalize(k=1).eigenvalues)
