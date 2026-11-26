"""Exercise independently installed NetKet, PySCF, and block2 reference engines."""

import importlib.metadata as metadata
import os

import jax
import netket as nk
import numpy as np
import scipy
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyscf import fci, gto, scf

for name in ("netket", "jax", "jaxlib", "block2", "pyscf", "numpy", "scipy", "pytest"):
    print(f"{name}={metadata.version(name)}")
np.show_config()
scipy.show_config()

jax.config.update("jax_enable_x64", True)
hi = nk.hilbert.Spin(0.5, N=2)
h = nk.operator.Ising(hi, nk.graph.Chain(2), h=0.5, J=1.0)
e = nk.exact.lanczos_ed(h, k=1)[0]
assert abs(e + np.sqrt(2.0)) < 1e-12, e
print(f"NetKet Ising E0={e:.15f}")

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
e = fci.FCI(mf).kernel()[0]
assert abs(e + 1.137283834488502) < 1e-10, e
print(f"PySCF H2 total E0={e:.15f}")


driver = DMRGDriver(
    scratch=os.path.join(os.environ["TMPDIR"], "block2"), symm_type=SymmetryTypes.SZ, n_threads=1
)
driver.initialize_system(n_sites=2, n_elec=2, spin=0)
b = driver.expr_builder()
for token in ("cd", "CD"):
    b.add_term(token, [0, 1, 1, 0], -1.0)
mpo = driver.get_mpo(b.finalize())
state = driver.get_random_mps(tag="HUB", bond_dim=8, nroots=1)
e = driver.dmrg(mpo, state, n_sweeps=4, bond_dims=[8], iprint=0)
assert abs(e + 2.0) < 1e-10, e
print(f"block2 two-site U=0 Hubbard E0={e:.15f}")
