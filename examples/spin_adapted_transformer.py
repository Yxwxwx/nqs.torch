"""Sample exact singlet determinants and evaluate an operator in the original Fock basis."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.local_energy import apply_operator
from nqs_torch.models import SpinAdaptedTransformer
from nqs_torch.sampler import AutoregressiveSampler


def main():
    torch.manual_seed(6151)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    hopping = -np.diag(np.ones(3), 1)
    repulsion = np.zeros((4,) * 4)
    i = np.arange(4)
    repulsion[i, i, i, i] = 4.0
    H = driver.get_qc_hamiltonian(h1e=hopping + hopping.T, g2e=repulsion, ecore=0.0)

    model = SpinAdaptedTransformer(H.space, two_s=0, d_model=16, n_layers=2, tail_hidden=32)
    sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
    batch, _ = sampler.sample(model, n_samples=4096, generator=torch.Generator().manual_seed(7151))
    assert batch.log_psi is not None
    x = batch.configurations
    log_density = 2 * batch.log_psi.real
    with torch.no_grad():
        psi = model.amplitude(x)
        action = apply_operator(H, model, x)
        energy = (batch.normalized_weights() * (action / psi)).sum()
    print(f"{len(x)} unique determinants, first log probability {log_density[0]:.6f}")
    print(f"Sampled singlet energy {energy.real:.8f} t")


if __name__ == "__main__":
    main()
