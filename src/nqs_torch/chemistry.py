"""Small restricted-orbital PySCF adapter, with energies and integrals in Hartree."""

from dataclasses import dataclass

import numpy as np

from .hamiltonian import Hamiltonian, HamiltonianDriver


@dataclass(frozen=True)
class MolecularHamiltonian:
    """Electronic H in ascending spatial-orbital order plus its nuclear offset."""

    electronic: Hamiltonian
    nuclear_repulsion: float
    total: Hamiltonian


def from_pyscf_rhf(mf):
    """Use all real molecular orbitals from a converged RHF calculation, with no frozen core.

    The local basis is vacuum, alpha, beta, alpha-beta, with alpha creation
    before beta creation. PySCF supplies chemist ERIs (p q | r s), entering
    as 1/2 (p q | r s) a†[p,σ] a†[r,τ] a[s,τ] a[q,σ].
    """
    from pyscf import ao2mo

    if not mf.converged or mf.mol.spin != 0 or np.iscomplexobj(mf.mo_coeff):
        raise ValueError("expected converged spin-zero real RHF orbitals")
    coeff = mf.mo_coeff
    if coeff.ndim != 2:
        raise ValueError("expected one shared set of alpha and beta orbitals")
    n = coeff.shape[1]
    h1 = coeff.T @ mf.get_hcore() @ coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, coeff), n)
    d = HamiltonianDriver()
    d.set_symmetry_groups("U1Fermi", "U1")
    Q = d.Q
    d.initialize_system(n, target=Q(mf.mol.nelectron, 0))
    basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
    a = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
    b = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, -1, 0, 0]])
    d.ghamil = d.get_custom_hamiltonian(
        [basis] * n, [{"": np.eye(4), "c": a, "d": a.T, "C": b, "D": b.T}] * n
    )
    terms = d.expr_builder()
    for creation, annihilation in ("cd", "CD"):
        terms.add_sum_term(creation + annihilation, h1, cutoff=0)
        for create_other, destroy_other in ("cd", "CD"):
            terms.add_sum_term(
                creation + create_other + destroy_other + annihilation,
                eri,
                cutoff=0,
                perm=(0, 2, 3, 1),
                factor=0.5,
            )
    electronic = d.get_hamiltonian(terms.finalize())
    offset = float(mf.mol.energy_nuc())
    total = d.get_hamiltonian(terms.add_const(offset).finalize())
    return MolecularHamiltonian(electronic, offset, total)
