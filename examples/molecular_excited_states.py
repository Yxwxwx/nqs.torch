"""Molecular excited-state VMC with frozen integrals, SpinAdaptedNNBF (D>1), and S^2 checks.

PySCF is imported only at the integral-extraction boundary to produce frozen
molecular integrals and an independent FCI reference for a small active space
(linear H4 / STO-3G, 4e/4o). The core excited-state solvers (OverlapPenalty and
NES) consume only the resulting Hamiltonian and spin-adapted models.

Run:
    .venv/bin/python examples/molecular_excited_states.py --two-s 0 --n-roots 2
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import OneBodyOperator, estimate_subspace
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, NESMetropolis
from nqs_torch.vqs import MultiState


def extract_h4_integrals(bond_angstrom: float = 1.2):
    """Extract frozen MO integrals and independent FCI reference via optional PySCF."""
    from pyscf import ao2mo, fci, gto, scf

    coords = "; ".join(f"H 0 0 {i * bond_angstrom:.6f}" for i in range(4))
    mol = gto.M(atom=coords, basis="sto-3g", spin=0, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    mo = mf.mo_coeff
    h1 = mo.T @ mf.get_hcore() @ mo
    g2 = ao2mo.restore(1, ao2mo.kernel(mol, mo), mo.shape[1])
    ecore = float(mol.energy_nuc())

    # Independent PySCF FCI reference resolved by total spin S^2
    solver = fci.direct_spin1.FCI(mol)
    solver.nroots = 8
    fci_e, fci_vecs = solver.kernel(h1, g2, mo.shape[1], (2, 2), ecore=ecore)
    fci_s2 = [float(fci.spin_op.spin_square0(v, mo.shape[1], (2, 2))[0]) for v in fci_vecs]
    return h1, g2, ecore, np.asarray(fci_e), np.asarray(fci_s2)


def main():
    parser = argparse.ArgumentParser(description="Molecular excited-state VMC (H4 STO-3G).")
    parser.add_argument("--bond", type=float, default=1.2, help="H-H spacing in Angstrom.")
    parser.add_argument(
        "--two-s", type=int, default=0, choices=(0, 2), help="Target 2S (0=singlet, 2=triplet)."
    )
    parser.add_argument("--n-roots", type=int, default=2)
    parser.add_argument(
        "--n-orbital-sets", type=int, default=2, help="D_orb per SpinAdaptedNNBF state."
    )
    parser.add_argument("--n-steps", type=int, default=150)
    parser.add_argument(
        "--mc", action="store_true", help="Use guided NESMetropolis instead of ExactSum."
    )
    args = parser.parse_args()

    h1, g2, ecore, fci_e, fci_s2 = extract_h4_integrals(args.bond)
    target_s2 = (args.two_s / 2.0) * (args.two_s / 2.0 + 1.0)
    sector_ref = fci_e[np.abs(fci_s2 - target_s2) < 1e-4][: args.n_roots]

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    two_sz = args.two_s  # Ms = S
    driver.initialize_system(4, target=driver.Q(4, two_sz))
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)

    print(
        f"H4 (R={args.bond} A, STO-3G) | 2S={args.two_s}, 2Sz={two_sz} | "
        f"PySCF FCI target roots (Eh): {np.round(sector_ref, 6)}"
    )

    # Route B: Spin-adapted NES with D_orb = n_orbital_sets
    states = []
    for root in range(args.n_roots):
        torch.manual_seed(400 + root)
        states.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=args.two_s,
                two_sz=two_sz,
                hidden_sizes=(16,),
                n_orbital_sets=args.n_orbital_sets,
                dtype=torch.float64,
            )
        )
    family = StateCollection(states)
    sampling = (
        NESMetropolis(
            guide=H.space.constrained_proposal,
            guide_strength=1e-2,
            mode="guided",
            n_chains=32,
            n_discard=16,
        )
        if args.mc
        else ExactSum()
    )
    state = MultiState(
        H.space,
        model=family,
        sampling=sampling,
        n_samples=512,
        seed=42,
        memory=MemoryPolicy(budget_bytes=2 << 30),
    )
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(energy_reduction="sum"),
        optimizer=torch.optim.SGD(family.parameters(), lr=0.15),
        preconditioner=MinSR(diag_shift=1e-3),
    )
    engine.run(n_steps=args.n_steps)

    # Independent frozen evaluation with S^2 and one-body transition observable
    z_op = OneBodyOperator(H.space, np.diag([-1.5, -0.5, 0.5, 1.5]))
    est = estimate_subspace(
        H,
        states=family,
        sampling=ExactSum(),
        observables={"z_dipole": z_op},
        measure_spin=True,
    )
    errs_mEh = 1e3 * (est.energies.numpy() - sector_ref)
    print(f"NES Ritz energies (Eh): {np.round(est.energies.numpy(), 6)}")
    print(f"Error vs PySCF FCI (mEh): {np.round(errs_mEh, 4)}")
    print(f"Measured <S^2>: {np.round(est.spin_squared.numpy(), 6)} (target {target_s2})")
    print(f"Spin variance: {np.round(est.spin_variances.numpy(), 8)}")
    print(f"Transition |<i|z|j>|: {np.round(est.observables['z_dipole'].abs().numpy(), 4)}")

    # Route A sequential check for the first two roots
    if not args.mc and args.n_roots >= 2:
        beta = float(sector_ref[-1] - sector_ref[0]) + 1.0
        refs = []
        for root in range(args.n_roots):
            torch.manual_seed(500 + root)
            m = SpinAdaptedNNBF(
                H.space,
                two_s=args.two_s,
                two_sz=two_sz,
                hidden_sizes=(16,),
                n_orbital_sets=args.n_orbital_sets,
                dtype=torch.float64,
            )
            fam_a = StateCollection([m])
            st_a = MultiState(H.space, model=fam_a, sampling=ExactSum())
            ExcitedVMC(
                H,
                state=st_a,
                objective=OverlapPenalty(references=refs, beta=beta),
                optimizer=torch.optim.SGD(fam_a.parameters(), lr=0.15),
                preconditioner=MinSR(diag_shift=1e-3),
            ).run(n_steps=args.n_steps)
            refs.append(st_a.freeze(0))
        est_a = estimate_subspace(H, states=refs, sampling=ExactSum(), measure_spin=True)
        errs_a = 1e3 * (est_a.energies.numpy() - sector_ref)
        print(f"Route A Ritz energies (Eh): {np.round(est_a.energies.numpy(), 6)}")
        print(f"Route A error vs PySCF FCI (mEh): {np.round(errs_a, 4)}")


if __name__ == "__main__":
    main()
