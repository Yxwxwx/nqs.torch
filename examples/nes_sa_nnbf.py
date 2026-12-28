"""Optimize two H₂/6-31G singlets jointly with Natural Excited States (NES).

    python examples/nes_sa_nnbf.py

Requires ``pip install 'nqs-torch[pyscf]'``. Diagonalizes the Hamiltonian in the learned
two-state SU(2)-adapted subspace and compares both Ritz roots and <S²> against singlet FCI.
"""

import torch
from pyscf import fci, gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch._pyscf.ao2mo import integrals
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

# A. Build the same Hamiltonian as in the ground-state calculation.
mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run()
if not mf.converged:
    raise RuntimeError("RHF failed to converge")
n, ne, ms2, ecore, h1e, g2e, _ = integrals.get_rhf_integrals(mf, g2e_symm=8)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(n, target=driver.Q(ne, ms2))
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

# B. Train one subspace with two independently initialized singlet wavefunctions.
torch.manual_seed(42)
roots = 2
family = StateCollection(
    [SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(16,)) for _ in range(roots)]
)
# Sum over the 16 physical configurations without sampling noise.
state = MultiState(H.space, model=family, sampling=ExactSum())
vmc = ExcitedVMC(
    H,
    state=state,
    objective=NES(),
    optimizer=torch.optim.SGD(family.parameters(), lr=0.1),
    preconditioner=MinSR(diag_shift=0.01),
)
vmc.run(80)

# C. Diagonalize in the learned subspace. Individual heads need not be eigenstates.
estimate = estimate_subspace(H, states=family, sampling=ExactSum(), measure_spin=True)
electronic, _ = fci.direct_spin0.FCI(mol).kernel(h1e, g2e, n, ne, nroots=roots)
assert estimate.spin_squared is not None
for i in range(roots):
    reference = electronic[i] + ecore
    delta_meh = (float(estimate.energies[i]) - reference) * 1e3
    print(
        f"Singlet {i}  NES {estimate.energies[i]:.10f} Eh  "
        f"FCI {reference:.10f} Eh  ΔE {delta_meh:+.4f} mEh  <S²> {estimate.spin_squared[i]:.3g}"
    )
