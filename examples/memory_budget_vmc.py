"""Run a sampled VMC update under an explicit byte budget."""

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.memory import MemoryPolicy
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSampler
from nqs_torch.vqs import MCState


class Wavefunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.parameters_real = nn.Parameter(torch.tensor([0.2, -0.1], dtype=torch.float64))

    def forward(self, x):
        return torch.complex(*self.parameters_real) * (2 * x[:, 0] - 1)


def main():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(1)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(driver.Q(), 2)]], [{"": np.eye(2), "A": [[0.4, 1j], [-1j, -0.4]]}]
    )
    H = driver.get_hamiltonian(driver.expr_builder().add_term("A", [0], 1).finalize())

    model = Wavefunction()
    state = MCState(
        model,
        ExactSampler(H.space),
        n_samples=128,
        seed=42,
        chunk_size="auto",
        memory=MemoryPolicy(budget_bytes=64 << 20, tune=False),
    )
    vmc = VMC(
        H,
        state=state,
        estimator=LocalEnergyEstimator(chunk_size="auto", amplitude_cache_bytes=0),
        optimizer=torch.optim.Adam(model.parameters(), lr=0.02),
        preconditioner=MinSR(
            diag_shift=0.05,
            memory_budget_bytes="auto",
            gram_storage="auto",
            solver="auto",
        ),
    )
    step = vmc.step()
    print(f"Sampled energy {step.energy.real:.10f}")
    print(
        f"MinSR residuals {step.solver_residual:.2e} primal, {step.solver_dual_residual:.2e} dual"
    )
    print(state.memory_report())


if __name__ == "__main__":
    main()
