"""Track the first excited singlet of H₂ with a spin-adapted neural correction."""

import os
from copy import deepcopy

import numpy as np
import torch
from pyscf import fci, gto, scf
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch._pyscf.ao2mo import integrals
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


class ExcitedSinglet(nn.Module):
    """Start at the analytic singlet. Allow new amplitudes at its nodes."""

    rms: torch.Tensor

    def __init__(self, space):
        super().__init__()
        self.live = SpinAdaptedNNBF(
            space, two_s=0, hidden_sizes=(16,), n_orbital_sets=3, decomposition="real_interpolation"
        )
        self.initial = deepcopy(self.live).requires_grad_(False)
        x = space.index.unrank(torch.arange(space.index.dimension))
        self.register_buffer("rms", self.initial.amplitude(x).square().mean().sqrt())

    def amplitude(self, x, *, log_scale=0.0):
        # The two determinants have opposite signs in interleaved Fock order.
        anchor = ((x[:, 0] == 1) & (x[:, 1] == 2)).double() - (
            (x[:, 0] == 2) & (x[:, 1] == 1)
        ).double()
        value = anchor / 2**0.5 + (self.live.amplitude(x) - self.initial.amplitude(x)) / self.rms
        return value * torch.exp(-torch.as_tensor(log_scale, dtype=value.dtype, device=x.device))

    def forward(self, x):
        return self.amplitude(x).to(torch.complex128).log()


# A. Define a common orbital basis and the noninteracting reference.
torch.manual_seed(701)
mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run()
if not mf.converged:
    raise RuntimeError("RHF failed")
n, ne, ms2, ecore, h, g, _ = integrals.get_rhf_integrals(mf, g2e_symm=8)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(n, target=driver.Q(ne, ms2))
h0 = np.diag(np.asarray(mf.mo_energy))
e0 = mf.e_tot - 2 * h0[0, 0]
H = driver.get_qc_hamiltonian(h1e=h, g2e=g, ecore=ecore)
model = ExcitedSinglet(H.space).to(os.environ.get("NQS_DEVICE", "cpu"))
state = MultiState(H.space, model=model, sampling=ExactSum())
optimizer = torch.optim.SGD(model.live.parameters(), lr=1.0)

# B. Predict one shift from the incoming wavefunction and hold it fixed per segment.
for lam in (0.25, 0.5, 0.75, 1.0):
    H = driver.get_qc_hamiltonian(
        h1e=(1 - lam) * h0 + lam * h, g2e=lam * g, ecore=(1 - lam) * e0 + lam * ecore
    )
    state.reset()
    omega = float(BlockIPI().evaluate(H, state).physical_energy)
    objective = BlockIPI(shift=omega)
    vmc = ExcitedVMC(
        H, state=state, objective=objective, optimizer=optimizer, preconditioner=IPISolver()
    )
    vmc.run(5)
    result = objective.evaluate(H, state)
    print(
        f"λ={lam:.2f}  energy={result.physical_energy:.10f} Eh  residual={result.loss.sqrt():.2e} Eh"
    )

# C. Use FCI only after transport.
levels, _ = fci.direct_spin0.FCI(mol).kernel(h, g, n, ne, nroots=2)
print(f"FCI first excited singlet  {levels[1] + ecore:.10f} Eh")
