"""Target one excited Hubbard eigenstate using a fixed shift and one NNBF."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_shifted_target
from nqs_torch.models import NNBF
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

# A. Two electrons on three sites, with spin projection zero.
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(3, target=driver.Q(2, 0))
hopping = np.diag([0.2, 0.0, -0.13]) - np.eye(3, k=1) - np.eye(3, k=-1)
interaction = np.zeros((3, 3, 3, 3))
i = np.arange(3)
interaction[i, i, i, i] = 2.0
H = driver.get_qc_hamiltonian(h1e=hopping, g2e=interaction, ecore=0.375)

# B. Use ED only to calibrate this small example and to check the final state.
levels = np.linalg.eigvalsh(H.to_scipy_csr().toarray())
omega = float((levels[1] + levels[2]) / 2)
torch.manual_seed(734)
model = NNBF(H.space, hidden_sizes=(6,), complex_phase=True)
state = MultiState(H.space, model=model, sampling=ExactSum())
vmc = ExcitedVMC(
    H,
    state=state,
    objective=ShiftedTarget(omega),
    preconditioner=MinSR(diag_shift=1e-3),
    optimizer=torch.optim.SGD(model.parameters(), lr=0.046),
)
vmc.run(70)

# C. Re-evaluate the updated parameters. The optimized quotient is not the energy.
result = estimate_shifted_target(H, state, omega=omega, spectrum=levels, target_index=2)
print(f"ST energy {result.physical_energy:.10f}   ED {levels[2]:.10f}")
print(f"Variance {result.variance_phys:.3g}   Root check {result.root_status}")
