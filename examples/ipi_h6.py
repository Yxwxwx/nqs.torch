"""Track one excited triplet of H6 using one spin-adapted neural output."""

import argparse
import os
from typing import Any

import numpy as np

from nqs_torch.driver import IPIBranch, IPIPolicy, MolecularPath


def mean_field() -> dict:
    from pyscf import gto, scf

    from nqs_torch._pyscf.ao2mo import integrals

    z = (0.0, 0.750, 1.700, 2.580, 3.680, 4.910)
    mol = gto.M(atom=[("H", (0.0, 0.0, p)) for p in z], basis="sto-3g", spin=2, verbose=0)
    mf: Any = scf.ROHF(mol).run(conv_tol=1e-11)
    if not mf.converged:
        raise RuntimeError("ROHF did not converge")
    order = np.argsort(mf.mo_energy, kind="stable")
    eps = mf.mo_energy[order]
    mf.mo_coeff = mf.mo_coeff[:, order]
    c0 = mf.e_tot - mf.mo_occ[order] @ eps
    _, _, _, ecore, h, g, _ = integrals.get_rhf_integrals(mf, g2e_symm=8)
    return dict(eps=eps, ne=(4, 2), c0=c0, h=h, g=g, ecore=ecore)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--integrals", help="Use saved arrays and skip PySCF")
parser.add_argument("--checkpoint", default="h6.chk")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--attempts", type=int, help="Pause after this many additional trials")
args = parser.parse_args()

# A. Interpolate from diagonal orbital energies to the interacting Hamiltonian.
# Reuse the exact same orbital frame when restarting, including degenerate orbitals.
arrays = args.integrals or args.checkpoint + ".npz"
data: dict
if args.integrals or args.resume:
    with np.load(arrays, allow_pickle=False) as inputs:
        data = dict(inputs)
else:
    data = mean_field()
    np.savez(arrays, **data)
path = MolecularPath(
    eps=data["eps"], ne=data["ne"], c0=data["c0"], h1e=data["h"], g2e=data["g"], ecore=data["ecore"]
)

# B. Root 8 is zero-based within S = 1. Local codes are empty, alpha, beta, double.
target = IPIBranch(anchor=(1, 3, 3, 0, 1, 0), root=8)
support = path.prepare(target)
sampling = support.sampling(128, first=32, capacity=64)
driver = support.driver(
    sampling,
    seed=32001,
    floor=0.02,
    rcond=1.0e-6,
    lift="ket",
    guard_ridge_rel=0.003,
    device=os.getenv("NQS_DEVICE", "cpu"),
)

# C. Only the independent physical check can confirm the root identity.
result = driver.transport(
    path=path,
    target=target,
    policy=IPIPolicy(segments=16, acceptance="paired"),
    max_seconds=600,
    checkpoint=args.checkpoint,
    resume=args.resume,
    max_attempts=args.attempts,
)
print(result.status, result.reason, "last committed λ", result.coordinate)
print("Measured λ", result.estimates.get("evaluated_at"))
print("Ritz energies (Eh)", result.estimates.get("energies"))
print("Residuals (Eh)", result.estimates.get("residuals"))
