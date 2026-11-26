"""Four-site spin chain: define a Hamiltonian, query one row, then compute its low spectrum."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver, exact

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1")
Q = driver.Q
driver.initialize_system(n_sites=4, target=Q(0))
plus = np.array([[0.0, 0.0], [1.0, 0.0]])
basis = [[(Q(-1), 1), (Q(1), 1)]] * 4
ops = [{"": np.eye(2), "Z": np.diag([-0.5, 0.5]), "P": plus, "M": plus.T}] * 4
driver.ghamil = driver.get_custom_hamiltonian(basis, ops)
b = driver.expr_builder()
bonds = [0, 1, 1, 2, 2, 3]
b.add_term("ZZ", bonds, 1.0).add_term("PM", bonds, 0.5).add_term("MP", bonds, 0.5)
H = driver.get_hamiltonian(b.finalize(fermionic_ops=""))

x = torch.tensor([[1, 0, 1, 0]])
rows = H.connections(x)
A = H.to_scipy_csr()
sol = exact.diagonalize(H, k=1, representation="csr")
print(rows)
print(A.shape, sol.eigenvalues, sol.residuals)
assert abs(sol.eigenvalues.item() + (3 + 2 * np.sqrt(3)) / 4) < 1e-12

# The wavefunction is external to H. The same bra-row interface yields its local energy.
psi = torch.arange(1, 7, dtype=torch.float64) + 0.3j
bra = H.index.rank(x)
ket = H.index.rank(rows.states)
local = rows.diagonal.item() + (rows.values.to(psi.dtype) @ psi[ket]) / psi[bra]
assert abs(local.item() - (A @ psi.numpy())[bra.item()] / psi[bra].item()) < 1e-12
print("local energy", local.item())
