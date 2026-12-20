"""Mean-field-only inputs for molecular transport. No target eigenvectors."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

CHAINS = {
    "DI": (0, 0.750, 1.700, 2.580, 3.680, 4.910),
    "TIa": (0, 0.752, 1.699, 2.583, 3.681, 4.914),
    "TIb": (0, 0.770, 1.690, 2.610, 3.700, 4.950),
    "HA": (0, 0.742, 1.706, 2.575, 3.666, 4.898),
    "HB": (0, 0.765, 1.694, 2.602, 3.713, 4.969),
}
BONDS = {
    "OA": 1.247,
    "OB": 1.258,
    "M1": 0.74,
    "M2": 1.21,
    "M3": 1.25,
    "D6": 1.21,
    "D9": 1.21,
    "T6": 1.235,
    "T9": 1.275,
}


def generate(suite, path):
    from pyscf import ao2mo, gto, lib, mcscf, scf

    start = time.perf_counter()
    lib.num_threads(1)
    chain = suite in CHAINS
    oxygen = not chain and suite != "M1"
    large = suite in ("D9", "T9", "OB")
    bond = BONDS.get(suite, 0.0)
    positions = CHAINS[suite] if chain else (0.0, BONDS[suite])
    element = "O" if oxygen else "H"
    mol = gto.M(
        atom=[(element, (0.0, 0.0, z)) for z in positions],
        unit="Angstrom",
        basis="6-31g" if large or suite == "M1" else "sto-3g",
        spin=2 if oxygen or chain else 0,
        symmetry=False,
        verbose=0,
    )
    mf: Any = (scf.ROHF(mol) if mol.spin else scf.RHF(mol)).run(
        conv_tol=1e-11 if chain else 1e-12, max_cycle=150
    )
    if not mf.converged:
        raise RuntimeError("SCF failed")
    if chain:
        n, ne = 6, (4, 2)
    elif large:
        n, ne = 9, (6, 4)
    else:
        n, ne = (6, (5, 3)) if oxygen else (4, (1, 1))
    mc: Any = mcscf.CASCI(mf, n, ne)
    core = mc.ncore
    all_mo = np.r_[np.arange(core), core + np.argsort(mf.mo_energy[core:], kind="stable")]
    order = all_mo[core : core + n]
    mo = mf.mo_coeff[:, all_mo]
    h, ecore = mc.get_h1eff(mo)
    g = ao2mo.restore(8, mc.get_h2eff(mo), n)
    occ = np.array(mf.mo_occ[order]).round().astype(int)
    eps = np.asarray(mf.mo_energy[order])
    assert np.array_equal(occ, [2] * ne[1] + [1] * (ne[0] - ne[1]) + [0] * (n - ne[0]))
    if large and min(abs(np.diff(mf.mo_energy[all_mo])[[core - 1, core + n - 1]])) <= 1e-9:
        raise ValueError("active boundary cuts a degenerate orbital shell")
    c0 = mf.e_tot - float(occ @ eps)
    dst = path / f"{suite}.npz"
    if dst.exists():
        raise FileExistsError(dst)
    np.savez(
        dst,
        h=h,
        g=g,
        eps=eps,
        mo=mo,
        occ=occ,
        ne=ne,
        c0=c0,
        ecore=ecore,
        ehf=mf.e_tot,
        bond=bond,
        ncore=core,
    )
    record = dict(
        job=os.getenv("SLURM_JOB_ID"),
        suite=suite,
        sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
        mo_sha=hashlib.sha256(mo.tobytes()).hexdigest(),
        order_sha=hashlib.sha256(all_mo.tobytes()).hexdigest(),
        z_angstrom=positions,
        sector=ne,
        ncore=core,
        hf=mf.e_tot,
        eps=eps.tolist(),
        ecore=ecore,
        c0=c0,
        order=order.tolist(),
        basis=mol.basis,
        seed_source="mean field, energy-sorted active MOs, interleaved spatial occupations",
        seconds=time.perf_counter() - start,
    )
    (path / f"{suite}.json").write_text(json.dumps(record, indent=2))
    print(record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("suite", nargs="+")
    for key in cli.parse_args().suite:
        generate(key, Path(os.environ["IPI_RUN"]))
