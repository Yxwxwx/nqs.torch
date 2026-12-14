"""Train a singlet SA-NNBF for H₂ and compare the final state with exact diagonalization."""

import torch
from pyscf import gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch._pyscf.ao2mo import integrals
from nqs_torch.driver import VMC
from nqs_torch.logging import ConsoleLogger
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.vqs import FullSumState

# A. Use the same spatial orbitals for both spin channels.
mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run()
if not mf.converged:
    raise RuntimeError("RHF failed to converge")
n, ne, ms2, ecore, h1e, g2e, _ = integrals.get_rhf_integrals(mf, g2e_symm=8)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(n, target=driver.Q(ne, ms2))
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

# B. The sector fixes M_S. The spin-adapted wavefunction also fixes S = 0.
torch.manual_seed(42)
model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(16,))
state = FullSumState(H.space, model)  # Just 16 configurations in this sector.
vmc = VMC(
    H,
    state=state,
    optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
)
vmc.run(300, log=ConsoleLogger(), log_every=60)

# C. Compare the final variational energy with the lowest root of the same H.
energy = state.expect(H).real.item()
reference = H.diagonalize(k=1, representation="dense").eigenvalues.item()
print(f"SA-NNBF {energy:.10f} Eh   ED {reference:.10f} Eh")
