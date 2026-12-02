"""Evaluate a transverse field with a model method and an external adapter."""

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.wavefunction import PreparedNeighbors, prepare_neighbors


class ProductState(nn.Module):
    def __init__(self, fields):
        super().__init__()
        self.fields = nn.Parameter(fields)

    def forward(self, x):
        return (x * self.fields).sum(dim=1)


class CachedProductState(ProductState):
    def prepare_neighbors(self, x, *, n_neighbors):
        logs = self(x)

        def evaluate(parent, y):
            return logs[parent] + ((y - x[parent]) * self.fields).sum(dim=1)

        return PreparedNeighbors(logs, evaluate)


class ExternalProductState(ProductState):
    """Stand-in for a model from another package."""


prepare_neighbors.register(ExternalProductState, CachedProductState.prepare_neighbors)


if __name__ == "__main__":
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(3)
    basis = [(driver.Q(), 2)]
    ops = {"": np.eye(2), "X": np.array([[0, 1], [1, 0]])}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * 3, [ops] * 3)
    terms = driver.expr_builder().add_term("X", [0, 1, 2], -1)
    h = driver.get_hamiltonian(terms.finalize())
    x = torch.tensor([[1, 0, 1], [0, 1, 1]])
    fields = torch.tensor([0.1, -0.3, 0.2], dtype=torch.float64)
    for ansatz in (ProductState, CachedProductState, ExternalProductState):
        energy = local_energy(h, ansatz(fields), x)
        torch.testing.assert_close(energy.real, -((1 - 2 * x) * fields).exp().sum(1))
        print(ansatz.__name__, energy.tolist())
