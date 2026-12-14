"""Optimize a user-defined wavefunction for a custom two-level Hamiltonian."""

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
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(1)
    basis = [(driver.Q(), 2)]
    ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
    driver.ghamil = driver.get_custom_hamiltonian([basis], [ops])
    expr = driver.expr_builder().add_term("X", [0], -1.0).add_term("Z", [0], 0.4)
    H = driver.get_hamiltonian(expr.finalize())

    model = Wavefunction()
    state = FullSumState(H.space, model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    vmc = VMC(H, state=state, optimizer=optimizer)
    print(f"Initial energy  {state.expect(H).item():.10f}")
    vmc.run(n_steps=30, log=ConsoleLogger(), log_every=10)
    print(f"Trained energy  {state.expect(H).item():.10f}")


if __name__ == "__main__":
    main()
