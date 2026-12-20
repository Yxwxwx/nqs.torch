"""Follow the three lowest excited triplets of O2 together with three neural outputs."""

import argparse
import os
from typing import Any

import numpy as np

from nqs_torch.driver import IPICluster, IPIPolicy, MolecularPath


def mean_field() -> dict:
    from pyscf import gto, scf

    from nqs_torch._pyscf.ao2mo import integrals

    mol = gto.M(atom="O 0 0 0; O 0 0 1.210", basis="sto-3g", spin=2, verbose=0)
    mf: Any = scf.ROHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError("ROHF did not converge")
    active = 4 + np.argsort(mf.mo_energy[4:], kind="stable")
    eps = mf.mo_energy[active]
    mf.mo_coeff = mf.mo_coeff[:, np.r_[np.arange(4), active]]
    c0 = mf.e_tot - mf.mo_occ[active] @ eps
    _, _, _, ecore, h, g, _ = integrals.get_rhf_integrals(mf, ncore=4, g2e_symm=8)
    return dict(eps=eps, ne=(5, 3), c0=c0, h=h, g=g, ecore=ecore)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--integrals", help="Use saved arrays and skip PySCF")
parser.add_argument("--checkpoint", default="o2.chk")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--attempts", type=int, help="Pause after this many additional trials")
args = parser.parse_args()

# A. The default active space is CAS(8e,6o). The same code accepts CAS(10e,9o) arrays.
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

# B. Resolve the entire first shell before keeping three slope eigenvectors.
target = IPICluster(anchors=path.first_shell(), roots=(1, 2, 3))
support = path.prepare(target)
n, k, cap, seconds = {6: (32, 16, 24, 120), 9: (192, 96, 288, 1800)}[len(path.eps)]
sampling = support.sampling(n, first=k, capacity=cap)
driver = support.driver(
    sampling,
    seed=32101,
    floor=1.0e-4,
    rcond=1.0e-3,
    lift="ket",
    guard_ridge_rel=0.03,
    device=os.getenv("NQS_DEVICE", "cpu"),
)

# C. The three heads represent a subspace. Report sorted physical Ritz energies.
result = driver.transport(
    path=path,
    target=target,
    policy=IPIPolicy(segments=4, acceptance="paired"),
    max_seconds=seconds,
    checkpoint=args.checkpoint,
    resume=args.resume,
    max_attempts=args.attempts,
)
print(result.status, result.reason, "last committed λ", result.coordinate)
print("Measured λ", result.estimates.get("evaluated_at"))
print("Ritz energies (Eh)", result.estimates.get("energies"))
print("Residuals (Eh)", result.estimates.get("residuals"))
