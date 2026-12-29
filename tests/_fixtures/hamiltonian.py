"""Shared lattice and molecular Hamiltonian fixtures."""

from __future__ import annotations

import numpy as np

from nqs_torch import HamiltonianDriver, Q


def _spin_model(n, edges, target=None):
    driver = HamiltonianDriver()
    driver.initialize_system(n, target=target)
    p = np.array([[0.0, 0.0], [1.0, 0.0]])
    z = np.diag([-0.5, 0.5])
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(Q(0, -1, 0), 1), (Q(0, 1, 0), 1)]] * n,
        [{"": np.eye(2), "Z": z, "P": p, "M": p.T}] * n,
    )
    terms = driver.expr_builder()
    bonds = [i for edge in edges for i in edge]
    terms.add_term("ZZ", bonds, 1.0)
    terms.add_term("PM", bonds, 0.5)
    terms.add_term("MP", bonds, 0.5)
    return driver.get_hamiltonian(terms.finalize(fermionic_ops=""))


def molecular_driver(n, irrep=None, *, labels=None):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
    if irrep is None:
        driver.initialize_system(n, orb_sym=labels, sector={0: 2, 1: 0})
    else:
        driver.initialize_system(n, orb_sym=labels, target=driver.Q(2, 0, irrep))
    return driver


def data(irreps=(0, 1, 1)):
    rng = np.random.default_rng(381)
    labels = np.asarray(irreps)
    n = len(labels)
    h = rng.normal(size=(n, n))
    h = (h + h.T) * (labels[:, None] == labels)
    p, q = np.tril_indices(n)
    gamma = labels[p] ^ labels[q]
    g = rng.normal(size=(len(p), len(p)))
    g = (g + g.T) * (gamma[:, None] == gamma)
    pair = np.zeros((n, n), dtype=int)
    pair[p, q] = pair[q, p] = np.arange(len(p))
    full = g[pair[:, :, None, None], pair[None, None, :, :]]
    return labels, h, full, g, g[np.tril_indices(len(p))]


def sgf_driver(n, ne, labels=None, target=0):
    driver = HamiltonianDriver()
    if labels is None:
        driver.set_symmetry_groups("U1Fermi")
        driver.initialize_system(n, target=driver.Q(ne))
    else:
        driver.set_symmetry_groups("U1Fermi", "AbelianPG")
        driver.initialize_system(n, target=driver.Q(ne, target), orb_sym=labels)
    return driver


# Characters of the Cartesian generators, read directly from AutoQC's representation.
# For C2h the second generator here is inversion (positive lift of Cartesian mask 7).
CHARACTERS = {
    "C1*": ((1, -1),),
    "Ci*": ((1, 1, -1, -1), (1, -1, 1, -1)),
    "C2*": ((1, -1, -1j, 1j),),
    "Cs*": ((1, -1, -1j, 1j),),
    "C2h*": ((1, -1, 1, -1, -1j, 1j, -1j, 1j), (1, -1, -1, 1, 1, 1, -1, -1)),
}


def _build_h4_qc(seed: int = 1):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(4, 4))
    h1 = 0.5 * (a + a.T)
    g2 = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for i in range(4):
        g2[i, i, i, i] = 0.4
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(4, target=drv.Q(4, 0))
    return drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=-1.25)
