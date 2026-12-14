"""Train a Hubbard ring with nearest-neighbor hops and inspect the frozen chains."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.lattice import grid_bonds
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisFermionHop
from nqs_torch.vqs import MCState

torch.manual_seed(3)
n = 6
bonds = grid_bonds((n,), periodic=True)

# A. Half filling, zero spin projection and on-site repulsion U = 4.
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(n, target=driver.Q(n, 0))
h1e = np.zeros((n, n))
g2e = np.zeros((n,) * 4)
i, j = bonds.T
h1e[i, j] = h1e[j, i] = -1
sites = np.arange(n)
g2e[sites, sites, sites, sites] = 4
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e)

# B. Compose the wavefunction, proposal, optimizer and state independently.
model = NNBF(H.space, (16,))
sampler = MetropolisFermionHop(
    H.space, bonds=bonds, n_chains=64, sweep_size=n, n_discard=16, n_rethermalize=2
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.025)
state = MCState(model, sampler, n_samples=512, seed=42)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(1e-2))
last = vmc.run(10)
assert last is not None
print(f"Step {last.iteration}, energy = {last.energy.real:.7f}")

# C. New chains at fixed parameters. Probe the occupation of the first site.
evaluation = MCState(model, sampler, n_samples=4096, seed=43)
print(evaluation.samples.shape)


def occupation(x):
    return (x[:, 0] & 1) + (x[:, 0] >> 1)


print(evaluation.sampling_statistics(occupation))
mean = occupation(evaluation.sample_batch.configurations).double().mean()
print(f"Mean occupation at site 0 = {mean:.5f}")
