"""Mean-field-only inputs for molecular transport. No target eigenvectors."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def generate(suite, path):
    from pyscf import ao2mo, gto, lib, mcscf, scf

    start = time.perf_counter()
    lib.num_threads(1)
    oxygen = suite != "M1"
    bond = {"M1": 0.74, "M2": 1.21, "M3": 1.25}[suite]
    element = "O" if oxygen else "H"
    mol = gto.M(
        atom=f"{element} 0 0 0; {element} 0 0 {bond}",
        unit="Angstrom",
        basis="sto-3g" if oxygen else "6-31g",
        spin=2 if oxygen else 0,
        verbose=0,
    )
    mf: Any = (scf.ROHF(mol) if oxygen else scf.RHF(mol)).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError("SCF failed")
    n, ne = (6, (5, 3)) if oxygen else (4, (1, 1))
    mc: Any = mcscf.CASCI(mf, n, ne)
    core = mc.ncore
    order = core + np.argsort(mf.mo_energy[core:], kind="stable")
    mo = mf.mo_coeff[:, np.r_[np.arange(core), order]]
    h, ecore = mc.get_h1eff(mo)
    g = ao2mo.restore(8, mc.get_h2eff(mo), n)
    occ = np.array(mf.mo_occ[order]).round().astype(int)
    eps = np.asarray(mf.mo_energy[order])
    assert np.array_equal(occ, [2, 2, 2, 1, 1, 0] if oxygen else [2, 0, 0, 0])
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
