"""Follow the lowest odd, translation-invariant branch of a four-site Ising ring."""

import os

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


class OddJastrow(nn.Module):
    """The sum of the spins is an exact one-flip state at zero coupling."""

    def __init__(self):
        super().__init__()
        self.coupling = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def amplitude(self, x, *, log_scale=0.0):
        spin = 1 - 2 * x.double()
        pairs = (spin * spin.roll(1, dims=1)).sum(1)
        return spin.sum(1) * torch.exp(self.coupling * pairs - log_scale)

    def forward(self, x):
        return self.amplitude(x).to(torch.complex128).log()


# A. No charge restriction. The model fixes parity and momentum.
n = 4
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1")
driver.initialize_system(n, target=driver.Q(0))
basis = [(driver.Q(0), 2)]
ops = {"": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * n, [ops] * n)
model = OddJastrow().to(os.environ.get("NQS_DEVICE", "cpu"))
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

# B. Reuse the same parameters as the interaction is turned on.
for lam in (0.1, 0.2, 0.3):
    terms = driver.expr_builder()
    terms.add_term("X", range(n), -1.0)
    terms.add_term("ZZ", [(i, (i + 1) % n) for i in range(n)], -lam)
    H = driver.get_hamiltonian(terms.finalize())
    state = MultiState(H.space, model=model, sampling=ExactSum())
    objective = BlockIPI(shift="ritz")
    vmc = ExcitedVMC(
        H, state=state, objective=objective, preconditioner=IPISolver(), optimizer=optimizer
    )
    vmc.run(4)
    result = objective.evaluate(H, state)
    print(f"λ={lam:.1f}  energy={result.physical_energy:.10f}  residual={result.loss.sqrt():.2e}")

# C. Verify the final branch with an independent diagonalization.
levels = H.diagonalize(k=2, device="cpu", representation="csr", tol=1e-12)
print(f"ED first excitation  {levels.eigenvalues[1]:.10f}")
