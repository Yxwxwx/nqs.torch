"""Pretrain an ordinary PyTorch wavefunction in FP32, then refine and audit in FP64.

    python examples/mixed_precision_vmc.py

Demonstrates two-stage ``PrecisionPolicy`` switching (``forward_dtype=torch.float32``
for neural forward/backward passes, followed by ``"reference"`` ``float64`` refinement)
while keeping ``float64`` parameter master weights and statistical accumulation throughout.
"""

import argparse

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.logging import ConsoleLogger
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

    # A. Build an 8-site periodic transverse-field Ising Hamiltonian.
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

    # B. Stage 1: pretrain with FP32 neural evaluation and FP64 master weights.
    model = Wavefunction(sites, args.device)
    sampler = MetropolisSampler(H.space, n_chains=64, n_discard=16, sweep_size=sites)
    pretrain = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
    state = MCState(sampler, model, n_samples=512, seed=42, precision=pretrain)
    vmc = VMC(H, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.02))
    logger = ConsoleLogger()
    vmc.run(5, log=logger, log_every=5)
    eff = state.precision_report()["effective"]
    for name, (forward, derivative) in eff.items():
        print(f"Pretrain {name}   forward={forward}  derivative={derivative}")

    # C. Stage 2: switch the live state back to strict FP64 reference precision.
    state.set_precision("reference")
    vmc.run(5, log=logger, log_every=5)

    # D. Certify the final state on an independent FP64 sample against exact diagonalization.
    reference = MCState(sampler, model, n_samples=4096, seed=123, precision="reference")
    estimate = reference.estimate(H)
    stats = energy_statistics(estimate.samples, estimate.values, estimate.weights, estimate.mean)
    exact = H.diagonalize(k=1, representation="dense").eigenvalues.item()
    print(f"Reference energy  {stats.real:.8f} ± {stats.standard_error:.3g}   ED {exact:.8f}")


if __name__ == "__main__":
    main()
