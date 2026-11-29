"""Extract PySCF active-space MO integrals in the chemist convention."""

from numbers import Integral

import numpy as np

_FINITE_GROUPS = frozenset(("C1", "Ci", "Cs", "C2", "C2v", "C2h", "D2", "D2h"))


def _pyscf():
    try:
        from pyscf import ao2mo, lib, symm
    except ModuleNotFoundError as exc:
        if exc.name != "pyscf":
            raise
        raise ImportError("Install nqs-torch[pyscf] to extract PySCF integrals") from exc
    return ao2mo, lib, symm


def _coefficients(mf, shape, *, complex_ok=False):
    mo = np.asarray(mf.mo_coeff)
    if (
        not mf.converged
        or mo.shape[: len(shape)] != shape
        or mo.ndim != len(shape) + 1
        or mo.dtype.kind not in ("fci" if complex_ok else "fi")
        or not np.isfinite(mo).all()
    ):
        raise ValueError(
            "expected converged molecular orbitals in the requested SCF representation"
        )
    return np.asarray(mo, dtype=np.complex128 if complex_ok else np.float64)


def _active_counts(total, ncore, ncas):
    if not isinstance(ncore, Integral) or isinstance(ncore, bool) or not 0 <= ncore < total:
        raise ValueError("ncore must leave at least one active orbital")
    if ncas is None:
        ncas = total - ncore
    if not isinstance(ncas, Integral) or isinstance(ncas, bool) or not 1 <= ncas <= total - ncore:
        raise ValueError("ncas must fit after the frozen core")
    return int(ncore), int(ncas)


def _layout(g2e_symm):
    if g2e_symm not in (1, 4, 8):
        raise ValueError("g2e_symm must be 1, 4 or 8")
    return g2e_symm


def _labels(symm, mol, mo, pg_symm, *, components=1):
    if not pg_symm or not mol.symmetry:
        return [0] * mo.shape[1]
    if mol.groupname not in _FINITE_GROUPS:
        raise ValueError("select and relabel orbitals in a supported finite Abelian subgroup")
    basis, overlap = mol.symm_orb, None
    if components == 2:
        overlap = np.kron(np.eye(2), mol.intor_symmetric("int1e_ovlp"))
        basis = [np.kron(np.eye(2), matrix) for matrix in basis]
    return list(map(int, symm.label_orb_symm(mol, mol.irrep_id, basis, mo, s=overlap)))


def _electron_counts(mol, ncore, ncas, *, sz):
    spin, ne = int(mol.spin), int(mol.nelectron - 2 * ncore)
    if sz:
        valid = (ne - spin) % 2 == 0 and abs(spin) <= ne <= 2 * ncas - abs(spin)
    else:
        valid = 0 <= ne <= 2 * ncas
    if not valid:
        raise ValueError("active orbitals cannot hold the requested electron number and spin")
    return ne, spin


def _eri_source(mf):
    eri = getattr(mf, "_eri", None)
    return mf.mol if eri is None else eri


def _trace_energy(density, hcore, potential):
    return float((density * (hcore + 0.5 * potential).swapaxes(-1, -2)).sum().real)


def get_rhf_integrals(mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=1):
    """Return (ncas, n_elec, spin, ecore, h1e, g2e, orb_sym) for real restricted MOs."""
    ao2mo, _, symm = _pyscf()
    mol = mf.mol
    mo = _coefficients(mf, (mol.nao,))
    ncore, ncas = _active_counts(mo.shape[1], ncore, ncas)
    ne, spin = _electron_counts(mol, ncore, ncas, sz=True)
    layout = _layout(g2e_symm)
    active = mo[:, ncore : ncore + ncas]
    labels = _labels(symm, mol, active, pg_symm)

    ecore = float(mol.energy_nuc())
    hcore = mf.get_hcore()
    if ncore:
        if not np.equal(mf.mo_occ[:ncore], 2).all():
            raise ValueError("frozen core orbitals must all be doubly occupied")
        core = mo[:, :ncore]
        density = 2 * (core @ core.T)
        j, k = mf.get_jk(mol, density)
        potential = j - 0.5 * k
        ecore += _trace_energy(density, hcore, potential)
        hcore = hcore + potential
    h1e = active.T @ hcore @ active
    g2e = ao2mo.restore(layout, ao2mo.full(_eri_source(mf), active), ncas)
    return ncas, ne, spin, ecore, h1e, g2e, labels


def get_uhf_integrals(mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=1):
    """Return real SZ integrals as (hα, hβ) and (gαα, gαβ, gββ)."""
    ao2mo, _, symm = _pyscf()
    mol = mf.mol
    mo = _coefficients(mf, (2, mol.nao))
    ncore, ncas = _active_counts(mo.shape[2], ncore, ncas)
    ne, spin = _electron_counts(mol, ncore, ncas, sz=True)
    layout = _layout(g2e_symm)
    active = mo[:, :, ncore : ncore + ncas]
    a, b = active
    labels_a = _labels(symm, mol, a, pg_symm)
    labels_b = _labels(symm, mol, b, pg_symm)
    labels = labels_a if labels_a == labels_b else (labels_a, labels_b)

    ecore = float(mol.energy_nuc())
    hcore = np.broadcast_to(mf.get_hcore(), (2, mol.nao, mol.nao))
    if ncore:
        if not np.equal(np.asarray(mf.mo_occ)[:, :ncore], 1).all():
            raise ValueError("frozen UHF orbitals must be occupied in both spin channels")
        core = mo[:, :, :ncore]
        density = core @ core.transpose(0, 2, 1)
        j, k = mf.get_jk(mol, density)
        potential = j.sum(axis=0) - k
        ecore += _trace_energy(density, hcore, potential)
        hcore = hcore + potential

    h1e = tuple(active.transpose(0, 2, 1) @ hcore @ active)
    eri = _eri_source(mf)
    g2e = (
        ao2mo.restore(layout, ao2mo.full(eri, a), ncas),
        ao2mo.restore(min(layout, 4), ao2mo.general(eri, (a, a, b, b)), ncas),
        ao2mo.restore(layout, ao2mo.full(eri, b), ncas),
    )
    return ncas, ne, spin, ecore, h1e, g2e, labels


def _spinor_space(mf, mo, start, ncore, ncas):
    """Freeze pairs of occupied spin orbitals after the start of the electron branch."""
    if (mo.shape[1] - start) % 2:
        raise ValueError("expected pairs of molecular spin orbitals in the electron space")
    ncore, ncas = _active_counts((mo.shape[1] - start) // 2, ncore, ncas)
    ne, spin = _electron_counts(mf.mol, ncore, ncas, sz=False)
    first = start + 2 * ncore
    stop = first + 2 * ncas
    core, active = mo[:, start:first], mo[:, first:stop]
    occupation = np.asarray(mf.mo_occ)
    if not np.equal(occupation[start:first], 1).all():
        raise ValueError("frozen spin orbitals must all be occupied")
    if np.count_nonzero(occupation[first:stop]) != ne:
        raise ValueError("active window omits occupied spin orbitals")

    hcore = mf.get_hcore()
    ecore = float(mf.mol.energy_nuc())
    if first != start:
        density = core @ core.T.conj()
        j, k = mf.get_jk(mf.mol, density)
        potential = j - k
        ecore += _trace_energy(density, hcore, potential)
        hcore = hcore + potential
    return 2 * ncas, ne, spin, ecore, active.T.conj() @ hcore @ active, active


def get_ghf_integrals(mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=1):
    """Return real SGF integrals in the original GHF MO order.

    The ncore/ncas inputs count pairs, while the first return value counts spin orbitals.
    The returned PySCF spin is nominal and does not define a conserved SZ sector.
    """
    ao2mo, _, symm = _pyscf()
    mol = mf.mol
    mo = _coefficients(mf, (2 * mol.nao,))
    layout = _layout(g2e_symm)
    n, ne, spin, ecore, h1e, active = _spinor_space(mf, mo, 0, ncore, ncas)
    a, b = active[: mol.nao], active[mol.nao :]
    eri = _eri_source(mf)
    mixed = ao2mo.restore(4, ao2mo.general(eri, (a, a, b, b)), n)
    total = mixed + mixed.T
    for component in (a, b):
        total += ao2mo.restore(4, ao2mo.full(eri, component), n)
    labels = _labels(symm, mol, active, pg_symm, components=2)
    return n, ne, spin, ecore, h1e, ao2mo.restore(layout, total, n), labels


def get_dhf_integrals(mf, ncore=0, ncas=None, pg_symm=False):
    """Return no-pair complex128 SGF integrals for a four-component PySCF DHF reference.

    ncore/ncas count pairs in the positive-energy branch; the result counts spinors.
    The supplied PySCF Coulomb, Gaunt and Breit settings define the two-body operator.
    """
    ao2mo, lib, _ = _pyscf()
    mol = mf.mol
    if pg_symm and mol.symmetry and mol.groupname != "C1":
        raise ValueError("DHF spinors need double-group labels; use pg_symm=False")
    n2c = mol.nao_2c()
    mo = _coefficients(mf, (2 * n2c,), complex_ok=True)
    if mo.shape[1] != 2 * n2c:
        raise ValueError("expected the complete negative- and positive-energy DHF spinor branches")
    level = mf._coulomb_level.upper()
    if level not in ("SSLL", "SSSS"):
        raise ValueError("DHF integrals require the converged SSLL or SSSS Coulomb operator")
    if level == "SSLL" and not mf.with_ssss and mf.ssss_approx == "Visscher":
        raise ValueError("DHF Visscher SSSS corrections have no active-space two-body integrals")

    n, ne, spin, ecore, h1e, active = _spinor_space(mf, mo, n2c, ncore, ncas)
    large, small = active[:n2c], active[n2c:]
    small = small * (0.5 / lib.param.LIGHT_SPEED)

    def transform(components, integral, *, mixed=False):
        return ao2mo.general(
            mol, components, intor=integral, aosym="s1" if mixed else "s4", comp=1
        ).reshape((n,) * 4)

    swap_particles = (2, 3, 0, 1)
    eri = transform((large,) * 4, "int2e_spinor")
    mixed = transform((large, large, small, small), "int2e_spsp2_spinor")
    eri += mixed + mixed.transpose(swap_particles)
    if level == "SSSS":
        eri += transform((small,) * 4, "int2e_spsp1spsp2_spinor")
    if mf.with_breit or mf.with_gaunt:
        prefix = "int2e_breit_" if mf.with_breit else "int2e_"
        lsls = transform((large, small, large, small), prefix + "ssp1ssp2_spinor", mixed=True)
        lssl = transform((large, small, small, large), prefix + "ssp1sps2_spinor", mixed=True)
        magnetic = lsls + lsls.transpose(1, 0, 3, 2).conj() + lssl + lssl.transpose(swap_particles)
        eri += magnetic if mf.with_breit else -magnetic
    # Independent relativistic AO2MO contractions can differ at the 1e-12 Eh level.
    # Restore the known identities at extraction, keeping the numeric driver strict.
    for axes, conjugate in ((swap_particles, False), ((1, 0, 3, 2), True)):
        partner = eri.transpose(axes)
        difference = (partner.conj() if conjugate else partner) - eri
        if np.max(np.abs(difference)) > 1e-11:
            raise ValueError("DHF AO2MO integrals violate permutation symmetry (1e-11 Eh)")
        eri += 0.5 * difference
    return n, ne, spin, ecore, h1e, eri, [0] * n
