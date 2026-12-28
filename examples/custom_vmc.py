"""Optimize an ordinary PyTorch nn.Module for a custom two-level Hamiltonian.

    python examples/custom_vmc.py

Any deterministic ``nn.Module`` mapping ``int64[batch, sites] -> logψ[batch]`` plugs
directly into ``FullSumState``, ``MCState``, ``VMC``, and ``TDVP`` without subclassing.
"""

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.logging import ConsoleLogger
from nqs_torch.vqs import FullSumState


class Wavefunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.2, dtype=torch.float64))

    def forward(self, x):
        return self.bias * (2 * x[:, 0] - 1)


def main():
    # A. Compile H = -X + 0.4 Z on a single two-level site.
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(1)
    basis = [(driver.Q(), 2)]
    ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
    driver.ghamil = driver.get_custom_hamiltonian([basis], [ops])
    expr = driver.expr_builder().add_term("X", [0], -1.0).add_term("Z", [0], 0.4)
    H = driver.get_hamiltonian(expr.finalize())

    # B. Optimize the custom PyTorch module over the full Hilbert space.
    model = Wavefunction()
    state = FullSumState(H.space, model)
    vmc = VMC(H, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.1))
    vmc.run(n_steps=30, log=ConsoleLogger(), log_every=10)

    # C. Compare the variational energy against the exact eigenvalue -sqrt(1 + 0.4^2).
    energy = state.expect(H).real.item()
    exact = H.diagonalize(k=1, representation="dense").eigenvalues.item()
    print(f"Trained {energy:.10f}   Exact {exact:.10f}   ΔE {energy - exact:+.2e}")


if __name__ == "__main__":
    main()
