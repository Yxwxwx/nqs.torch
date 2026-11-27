"""Extract real active-space MO integrals and finite Abelian orbital labels."""

from numbers import Integral

import numpy as np

_FINITE_GROUPS = frozenset(("C1", "Ci", "Cs", "C2", "C2v", "C2h", "D2", "D2h"))


def get_rhf_integrals(mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=1):
    """Return (ncas, n_elec, spin, ecore, h1e, g2e, orb_sym) from real restricted MOs.

    Indices preserve the original MO ordering. The first ncore MOs must
    be doubly occupied. The returned constant includes nuclear repulsion,
    and the one-electron operator includes the corresponding core potential.
    """
    try:
        from pyscf import ao2mo, symm
    except ModuleNotFoundError as exc:
        if exc.name != "pyscf":
            raise
        raise ImportError("Install nqs-torch[pyscf] to extract PySCF integrals") from exc

    mo = np.asarray(mf.mo_coeff)
    mol = mf.mol
    if not mf.converged or mo.ndim != 2 or np.iscomplexobj(mo) or not np.isfinite(mo).all():
        raise ValueError("expected converged, real, restricted molecular orbitals")
    if not isinstance(ncore, Integral) or isinstance(ncore, bool) or not 0 <= ncore < mo.shape[1]:
        raise ValueError("ncore must leave at least one active orbital")
    ncore = int(ncore)
    if ncas is None:
        ncas = mo.shape[1] - ncore
    if (
        not isinstance(ncas, Integral)
        or isinstance(ncas, bool)
        or not 1 <= ncas <= mo.shape[1] - ncore
    ):
        raise ValueError("ncas must fit after the frozen core")
    ncas = int(ncas)
    spin, n_elec = int(mol.spin), int(mol.nelectron - 2 * ncore)
    if (n_elec - spin) % 2 or not abs(spin) <= n_elec <= 2 * ncas - abs(spin):
        raise ValueError("active orbitals cannot hold the requested electron number and spin")
    if g2e_symm not in (1, 4, 8):
        raise ValueError("g2e_symm must be 1, 4 or 8")

    active = mo[:, ncore : ncore + ncas]
    if pg_symm and mol.symmetry:
        if mol.groupname not in _FINITE_GROUPS:
            raise ValueError("select and relabel orbitals in a supported finite Abelian subgroup")
        orb_sym = list(map(int, symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, active)))
    else:
        orb_sym = [0] * ncas

    ecore = float(mol.energy_nuc())
    hcore = mf.get_hcore()
    if ncore:
        if not np.equal(mf.mo_occ[:ncore], 2).all():
            raise ValueError("frozen core orbitals must all be doubly occupied")
        core = mo[:, :ncore]
        density = 2 * (core @ core.T)
        j, k = mf.get_jk(mol, density)
        potential = j - 0.5 * k
        ecore += float(np.einsum("ij,ji->", density, hcore + 0.5 * potential))
        hcore = hcore + potential
    h1e = active.T @ hcore @ active
    eri = getattr(mf, "_eri", None)
    eri = ao2mo.full(mol if eri is None else eri, active, compact=True)
    g2e = ao2mo.restore(g2e_symm, eri, ncas)
    return ncas, n_elec, spin, ecore, h1e, g2e, orb_sym
