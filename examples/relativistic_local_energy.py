"""Compare exact and direct local energies for a complex no-pair Hamiltonian."""

import argparse

import torch
from pyscf import gto, scf

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch._pyscf.ao2mo import integrals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    # Extract the electronic branch of a four-component Dirac–Hartree–Fock reference.
    mol = gto.M(atom="N 0 0 0; N 0.31 0.27 1.02", basis="sto-3g", verbose=0)
    mf = scf.DHF(mol).set(with_gaunt=True, with_breit=True).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError("DHF did not converge")
    n, ne, _, ecore, h1e, g2e, _ = integrals.get_dhf_integrals(mf, ncore=2)

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(n, target=driver.Q(ne))
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

    # User wavefunction with complex site amplitudes in the original spinor order.
    site = torch.linspace(-0.3, 0.3, n, dtype=torch.float64, device=device)

    def model(x):
        return (x.to(site.dtype) @ site) * (0.2 + 0.8j)

    x = H.index.unrank(torch.arange(4)).to(device)
    generator = torch.Generator(device=x.device).manual_seed(628)
    exact = local_energy(H, model, x)
    sampled = local_energy(
        H, model, x, method="direct", threshold=0.01, n_draws=1000, generator=generator
    )
    for row, (reference, estimate) in enumerate(zip(exact.tolist(), sampled.tolist(), strict=True)):
        print(f"row {row}  exact {reference:.10g} Eh   direct {estimate:.10g} Eh")


if __name__ == "__main__":
    main()
