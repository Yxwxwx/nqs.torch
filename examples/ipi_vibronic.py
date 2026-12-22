"""Transport the bright odd branch of a one-mode BEDT–TTF dimer in eV."""

import os
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

levels = 24
omega, g, hopping = 1478 / 8065.543937, 0.14, 0.30
device = os.environ.get("NQS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


class Vibronic(nn.Module):
    """The initial oscillator vacuum can acquire signed amplitudes at every node."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Embedding(levels, 4), nn.Tanh(), nn.Linear(4, 1)).double()
        self.initial = deepcopy(self.network).requires_grad_(False)

    def amplitude(self, x, *, log_scale=0.0):
        n = x[:, 0]
        correction = (self.network(n) - self.initial(n)).flatten()
        envelope = torch.exp(-0.25 * torch.lgamma(n.double() + 1))
        value = (n == 0).double() + envelope * correction
        return value * torch.exp(-torch.as_tensor(log_scale, device=x.device, dtype=value.dtype))

    def forward(self, x):
        return self.amplitude(x).to(torch.complex128).log()


# At fixed joint parity s the electronic sigma_x eigenvalue is s times (-1)^n.
def transport(parity):
    n = np.arange(levels)
    b = np.diag(np.sqrt(n[1:]), 1)
    diagonal = omega * n - parity * hopping * (-1) ** n
    root = int(np.count_nonzero(diagonal < diagonal[0]))
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(1, target=driver.Q(0))
    basis = [(driver.Q(0), levels)]
    ops = {"": np.eye(levels), "N": np.diag(diagonal), "X": b + b.T}
    driver.ghamil = driver.get_custom_hamiltonian([basis], [ops])

    model = Vibronic().to(device)
    optimizer = torch.optim.SGD(model.network.parameters(), lr=1.0)
    objective = BlockIPI(shift="ritz")
    for stage in range(1, 9):
        terms = driver.expr_builder()
        terms.add_term("N", [0], 1.0)
        terms.add_term("X", [0], stage / 8 * g / np.sqrt(2))
        H = driver.get_hamiltonian(terms.finalize())
        state = MultiState(H.space, model=model, sampling=ExactSum())
        vmc = ExcitedVMC(
            H,
            state=state,
            objective=objective,
            optimizer=optimizer,
            preconditioner=IPISolver(rcond=1e-8),
        )
        vmc.run(5)

    x = torch.arange(levels, device=device)[:, None]
    q = model.amplitude(x).detach().cpu().numpy()
    return root, q / np.linalg.norm(q), np.diag(diagonal) + g * (b + b.T) / np.sqrt(2)


torch.manual_seed(12031)
ground, bright = transport(1), transport(-1)
energies = []
for k, q, matrix in (ground, bright):
    energy = q @ matrix @ q
    energies.append(energy)
    # Independent check after both transports. Energy alone cannot identify the branch.
    _, vectors = np.linalg.eigh(matrix)
    fidelity = (vectors[:, k] @ q) ** 2
    residual = np.linalg.norm(matrix @ q - energy * q)
    print(f"k={k}  E={energy:.10f} eV  F={fidelity:.10f}  residual={residual:.3g} eV")
    if not (fidelity >= 0.999 and residual <= 5e-5):
        raise RuntimeError("Unresolved branch")
print(
    f"Transition {energies[1] - energies[0]:.9f} eV  charge weight {(ground[1] @ bright[1]) ** 2:.7f}"
)
