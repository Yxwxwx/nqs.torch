"""Monte Carlo tVMC for an Ising quench with an analytic magnetization curve.

    python examples/tvmc.py

Companion to ``examples/tdvp.py``: replaces exact enumeration with ``MCState`` and
``ResampleEachStage`` RK4 integration while isolating observable measurement streams.
"""

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling
from nqs_torch.lattice import grid_bonds
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState


class Jastrow(nn.Module):
    def __init__(self):
        super().__init__()
        # Zero coupling gives the product state |+> on every site.
        self.coupling = nn.Parameter(torch.zeros(2, dtype=torch.float64))

    def forward(self, x):
        z = 1 - 2 * x
        bonds = (z * z.roll(1, dims=1)).sum(dim=1)
        return torch.complex(*self.coupling) * bonds


# A. Evolve with H = -Σ Zᵢ Zᵢ₊₁ and measure Mx = Σ Xᵢ / L on a ring.
length = 6
driver = HamiltonianDriver()
driver.set_symmetry_groups()
driver.initialize_system(length)
basis = [(driver.Q(), 2)]
ops = {"": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * length, [ops] * length)
bonds = grid_bonds((length,), periodic=True)
H = driver.get_hamiltonian(driver.expr_builder().add_term("ZZ", bonds, -1.0).finalize())
Mx = driver.get_hamiltonian(
    driver.expr_builder().add_term("X", range(length), 1 / length).finalize()
)

# B. Draw a fresh batch at each RK4 stage. Measurements use a separate RNG.
sampler = MetropolisSampler(H.space, n_chains=64, n_discard=8)
state = MCState(sampler, Jastrow(), n_samples=4096, seed=42)
evolution = TDVP(
    state=state,
    operator=H,
    integrator=integrators.RK4(dt=0.05),
    sampling=sampling.ResampleEachStage(),
)

# C. Measure the initial state and the accepted endpoints at the requested times.
observe = {"Mx": Mx}
initial = evolution.measure(observe)
assert initial is not None
print("    t       <Mx>      exact")
print(f"{0.0:5.2f}  {initial['Mx'].real:9.6f}  {1.0:9.6f}")
for step in evolution.run(t_end=1.0, times=np.arange(0.1, 1.0, 0.1), observe=observe):
    if step.observables is not None:
        exact = np.cos(2 * step.time) ** 2
        print(f"{step.time:5.2f}  {step.observables['Mx'].real:9.6f}  {exact:9.6f}")
