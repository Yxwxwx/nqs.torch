"""Pretrain an ordinary PyTorch wavefunction, then refine it in FP64."""

import argparse

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.precision import PrecisionPolicy
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.stats import energy_statistics
from nqs_torch.vqs import MCState


class Wavefunction(nn.Module):
    def __init__(self, sites, device):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(sites, 64, dtype=torch.float64, device=device),
            nn.GELU(),
            nn.Linear(64, 1, dtype=torch.float64, device=device),
        )

    def forward(self, x):
        return self.network(2 * x.to(torch.float64) - 1).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(42)

    sites = 8
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(sites)
    basis = [(driver.Q(), 2)]
    ops = {"": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1])}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * sites, [ops] * sites)
    terms = driver.expr_builder()
    terms.add_term("X", list(range(sites)), -1.0)
    terms.add_term("ZZ", [j for i in range(sites) for j in (i, (i + 1) % sites)], -0.5)
    H = driver.get_hamiltonian(terms.finalize())

    model = Wavefunction(sites, args.device)
    sampler = MetropolisSampler(H.space, n_chains=64, n_discard=16, sweep_size=sites)
    pretrain = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
    state = MCState(model, sampler, n_samples=512, precision=pretrain)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    vmc = VMC(H, state=state, optimizer=optimizer)
    vmc.run(5, log_every=5)
    print("Pretraining precision", state.precision_report()["effective"])

    state.set_precision("reference")
    vmc.run(5, log_every=5)

    reference = MCState(model, sampler, n_samples=4096, seed=123, precision="reference")
    estimate = reference.estimate(H)
    stats = energy_statistics(estimate.samples, estimate.values, estimate.weights, estimate.mean)
    print(f"Reference energy {stats.real:.8f} ± {stats.standard_error:.3g}")


if __name__ == "__main__":
    main()
