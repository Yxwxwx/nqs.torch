"""Extract molecular integrals and compute the lowest active-space energy."""

import argparse

from pyscf import gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch._pyscf.ao2mo import integrals as itg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scf", choices=("rhf", "uhf", "ghf", "dhf"), default="dhf")
    parser.add_argument("--ncore", type=int, default=0, help="number of occupied pairs to freeze")
    parser.add_argument("--ncas", type=int, help="active orbitals or pairs before spinor expansion")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # A. Run the requested mean-field calculation and extract active-space integrals.
    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", symmetry="D2h", verbose=0)
    method = {"rhf": scf.RHF, "uhf": scf.UHF, "ghf": scf.GHF, "dhf": scf.DHF}
    mf = method[args.scf](mol)
    if args.scf == "dhf":
        mf.with_gaunt = mf.with_breit = True
    mf.run(conv_tol=1e-12)

    extract = {
        "rhf": itg.get_rhf_integrals,
        "uhf": itg.get_uhf_integrals,
        "ghf": itg.get_ghf_integrals,
        "dhf": itg.get_dhf_integrals,
    }[args.scf]
    point_group = args.scf != "dhf"
    n, electrons, spin, ecore, h1, g2, labels = extract(
        mf, ncore=args.ncore, ncas=args.ncas, pg_symm=point_group
    )
    # B. Build the Hamiltonian in the selected particle-number sector.
    driver = HamiltonianDriver()
    spin_resolved = args.scf in ("rhf", "uhf")
    groups = ("U1Fermi", "U1") if spin_resolved else ("U1Fermi",)
    sector = {0: electrons, 1: spin} if spin_resolved else {0: electrons}
    if point_group:
        groups += ("AbelianPG",)
    driver.set_symmetry_groups(*groups)
    driver.initialize_system(n_sites=n, sector=sector, orb_sym=labels)
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)

    # C. Solve for the ground state and print the residual in Hartree.
    result = H.diagonalize(
        k=1,
        device=args.device,
        representation="csr",
        chunk_size=128,
        memory_budget_bytes=4 << 30,
    )
    print(f"{args.scf.upper()} reference {mf.e_tot:.15f} Eh")
    print(f"ED dimension {H.index.dimension}, dtype {result.dtype}")
    print(f"Ground energy {result.eigenvalues.item():.15f} Eh")
    print(f"Absolute residual {result.absolute_residuals.item():.3e} Eh")


if __name__ == "__main__":
    main()
