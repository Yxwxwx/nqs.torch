"""Train a causal Transformer on a transverse-field Ising chain."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState

torch.manual_seed(42)
length = 6
driver = HamiltonianDriver()
driver.set_symmetry_groups()
driver.initialize_system(length)
basis = [(driver.Q(), 2)]
ops = {"": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * length, [ops] * length)
bonds = [j for i in range(length) for j in (i, (i + 1) % length)]
terms = driver.expr_builder().add_term("ZZ", bonds, -0.5).add_term("X", range(length), -1.0)
H = driver.get_hamiltonian(terms.finalize())

model = Transformer(H.space, d_model=16, n_heads=2, n_layers=2, dim_feedforward=32)
sampler = AutoregressiveSampler(H.space, method="tree")
state = MCState(model, sampler, n_samples=256, seed=73)
vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.01))
step = vmc.run(10, log_every=5)
assert step is not None and step.statistics is not None
print(
    f"Step {step.iteration}, energy {step.energy.real:.8f} ± {step.statistics.standard_error:.2g}"
)
