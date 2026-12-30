"""Sample strictly spin-adapted singlet determinants with SpinAdaptedTransformer.

    python examples/spin_adapted_transformer.py

Demonstrates exact SU(2) singlet sampling (S = 0, N_e = 4, 2S_z = 0) via coherent
Clebsch-Gordan spin coupling in the original Fock basis, verifying exact <S²> = 0.
"""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import audit_subspace
from nqs_torch.local_energy import apply_operator
from nqs_torch.models import SpinAdaptedTransformer
from nqs_torch.sampler import AutoregressiveSampler, ExactSum


def main():
    torch.manual_seed(6151)

    # A. Build a half-filled 4-orbital Hubbard chain (36 determinants in the Sz = 0 sector).
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    hopping = -np.diag(np.ones(3), 1)
    repulsion = np.zeros((4,) * 4)
    i = np.arange(4)
    repulsion[i, i, i, i] = 4.0
    H = driver.get_qc_hamiltonian(h1e=hopping + hopping.T, g2e=repulsion, ecore=0.0)

    # B. Draw normalized singlet determinants directly via counted-tree sampling.
    model = SpinAdaptedTransformer(H.space, two_s=0, d_model=16, n_layers=2, tail_hidden=32)
    sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
    batch, _ = sampler.sample(model, n_samples=4096, generator=torch.Generator().manual_seed(7151))
    assert batch.log_psi is not None
    x = batch.configurations
    log_density = 2 * batch.log_psi.real

    # C. Evaluate sampled energy and verify exact spin purity <S²> = 0.
    with torch.no_grad():
        psi = model.amplitude(x)
        action = apply_operator(H, model, x)
        energy = (batch.normalized_weights() * (action / psi)).sum()
    report = audit_subspace(H, states=model, sampling=ExactSum(), measure_spin=True)
    assert report.estimate.spin_squared is not None
    print(f"Unique determinants {len(x):2d}   first log p(x) {log_density[0]:.6f}")
    print(
        f"Sampled singlet E   {energy.real:+.8f} t   "
        f"exact E {report.values[0]:+.8f} t   <S²> {report.estimate.spin_squared[0]:.2e}"
    )


if __name__ == "__main__":
    main()
