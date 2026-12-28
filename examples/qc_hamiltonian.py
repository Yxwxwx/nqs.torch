"""Build RHF, UHF, GHF, and relativistic DHF Hamiltonians for H₂ from PySCF.

    python examples/qc_hamiltonian.py

Requires ``pip install 'nqs-torch[pyscf]'``. Verifies that the Slater–Condon diagonal
on each mean-field reference determinant reproduces PySCF's total SCF energy to 1e-8 Eh.
"""

import numpy as np
import torch
from pyscf import gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch._pyscf.ao2mo import integrals

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", symmetry="D2h", verbose=0)
methods = [
    ("RHF", scf.RHF, integrals.get_rhf_integrals),
    ("UHF", scf.UHF, integrals.get_uhf_integrals),
    ("GHF", scf.GHF, integrals.get_ghf_integrals),
    ("DHF", scf.DHF, integrals.get_dhf_integrals),
]

for name, solve, extract in methods:
    mf = solve(mol).run(conv_tol=1e-11)
    if not mf.converged:
        raise RuntimeError(f"{name} failed to converge")
    n, ne, ms2, ecore, h1e, g2e, labels = extract(mf, pg_symm=name != "DHF")

    driver = HamiltonianDriver()
    if name in ("RHF", "UHF"):
        # Spatial sites have four local states. UHF has separate α and β integrals.
        driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
        driver.initialize_system(n, sector={0: ne, 1: ms2}, orb_sym=labels)
        if name == "RHF":
            hf = 3 * (mf.mo_occ > 0)
        else:
            alpha, beta = mf.mo_occ
            hf = alpha + 2 * beta
    else:
        # A spinor site is empty or occupied. DHF keeps the positive-energy branch.
        driver.set_symmetry_groups("U1Fermi")
        driver.initialize_system(n, target=driver.Q(ne))
        hf = mf.mo_occ[-n:]

    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)
    x = torch.as_tensor(hf, dtype=torch.int64).reshape(1, n)
    energy = H.connections(x).diagonal.item()
    np.testing.assert_allclose(energy, mf.e_tot, atol=1e-8, rtol=0)
    print(f"{name}  sites={n:2}  dimension={H.index.dimension:2}  HF energy={energy.real:.10f} Eh")
