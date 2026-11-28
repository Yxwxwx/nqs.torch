"""Evaluate exact and unbiased semi-stochastic local energies on a four-hydrogen chain."""

import argparse

import numpy as np
import torch

from nqs_torch import HamiltonianDriver, local_energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--draws", type=int, default=100)
    args = parser.parse_args()

    from pyscf import ao2mo, gto, scf

    # A. Build the four-orbital Hamiltonian in orthogonalized atomic orbitals.
    n = 4
    mol = gto.M(
        atom=[("H", (0, 0, 2 * i)) for i in range(n)],
        basis="sto-6g",
        unit="Bohr",
        verbose=0,
    )
    overlap = mol.intor_symmetric("int1e_ovlp")
    eigenvalues, orbitals = np.linalg.eigh(overlap)
    oao = (orbitals * eigenvalues**-0.5) @ orbitals.T
    h1 = oao.T @ scf.hf.get_hcore(mol) @ oao
    g2 = ao2mo.restore(8, ao2mo.kernel(mol, oao), n)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n_sites=n, target=driver.Q(4, 0))
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=mol.energy_nuc())

    # B. Define a user wavefunction with unit magnitude and a configuration-dependent phase.
    def logpsi(x):
        alpha, beta = (x & 1).double(), (x >> 1).double()
        angle = 0.17 * (alpha[:, :-1] * beta[:, 1:]).sum(1) + 0.11 * (alpha * beta).sum(1)
        return torch.complex(torch.zeros_like(angle), angle)

    # C. Repeat each center to estimate the sampling error of both stochastic methods.
    x = torch.tensor([[3, 0, 3, 0], [1, 2, 1, 2], [2, 3, 0, 1]], device=args.device)
    copies = 256
    repeated = x.repeat_interleave(copies, dim=0)
    print("Exact local energies [Eh]", local_energy(H, logpsi, x).tolist())
    for method in ("semistochastic", "direct"):
        rng = torch.Generator(device=x.device).manual_seed(29)
        draws = local_energy(
            H, logpsi, repeated, method=method, threshold=0.01, n_draws=args.draws, generator=rng
        ).reshape(len(x), copies)
        print(method, draws.mean(1).tolist())
        print(
            "real/imaginary standard errors",
            (draws.real.std(1) / copies**0.5).tolist(),
            (draws.imag.std(1) / copies**0.5).tolist(),
        )


if __name__ == "__main__":
    main()
