"""Run in a separate block2 environment after the development seal. No training hook."""

import argparse
import hashlib
import json
import os
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    core = import_module("pyblock2.driver.core")

    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("seal", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("seed", type=int)
    cli.add_argument("--dims", type=int, nargs="+", default=[128, 256, 512])
    cli.add_argument("--sweeps", type=int, default=8)
    a = cli.parse_args()
    start = perf_counter()
    header = a.seal.parent / "header.json"
    sealed = json.loads(a.seal.read_text())
    if sealed["files"]["header.json"] != digest(header):
        raise ValueError("unsealed input identity")
    spec = json.loads(header.read_text())["spec"]
    integrals = a.inputs / (spec["case"] + ".npz")
    if digest(integrals) != spec["npz_sha256"]:
        raise ValueError("mismatched orbital basis")
    scratch = Path(os.environ["TMPDIR"]) / "independent"
    driver = core.DMRGDriver(
        scratch=str(scratch),
        stack_mem=4 << 30,
        symm_type=core.SymmetryTypes.SU2,
        n_threads=int(os.environ["OMP_NUM_THREADS"]),
    )
    driver.bw.b.Random.rand_seed(a.seed)
    driver.initialize_system(
        n_sites=spec["n_sites"], n_elec=spec["n_electrons"], spin=spec["two_s"]
    )
    with np.load(integrals) as src:
        mpo = driver.get_qc_mpo(
            src["h1e"],
            src["g2e"],
            ecore=float(src["ecore"]),
            reorder="fiedler",
            algo_type=core.MPOAlgorithmTypes.FastBipartite,
            iprint=1,
        )
    n = spec["n_states"] + 2
    ket = driver.get_random_mps(tag="SA", bond_dim=a.dims[0], nroots=n)
    job = os.environ["SLURM_JOB_ID"]
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / f"{spec['case']}-{a.seed}-{job}.json"
    report: dict = dict(
        job=job,
        case=spec["case"],
        input_sha=digest(integrals),
        development_seal=digest(a.seal),
        two_s=spec["two_s"],
        nroots=n,
        seed=a.seed,
        method="SU2 state-averaged DMRG",
        history=[],
        status="reference_limited",
    )

    def save():
        temp = path.with_suffix(".pending")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(path)

    previous = []
    ident = driver.get_identity_mpo()
    for stage, d in enumerate(a.dims):
        energies = driver.dmrg(
            mpo,
            ket,
            n_sweeps=a.sweeps,
            bond_dims=[d],
            tol=1e-10,
            noises=([1e-4, 1e-5] if not stage else [1e-5])
            + [0.0] * (a.sweeps - 2 + int(stage > 0)),
            thrds=[1e-10] * a.sweeps,
            iprint=1,
        )
        dims, discarded, sweep = driver.get_dmrg_results()
        info = dict(
            bond=d,
            energy=np.asarray(energies).tolist(),
            sweep_dims=dims.tolist(),
            discarded=discarded.tolist(),
            sweeps=sweep.tolist(),
            elapsed=perf_counter() - start,
        )
        report["history"].append(info)
        save()
        # Cauchy-Schwarz on each normalized lower-bond test state. This gives
        # a witness for insufficient accuracy, never a residual upper bound.
        current = [driver.split_mps(ket, i, f"K{stage}-{i}") for i in range(n)]
        norms = [float(driver.expectation(x, ident, x)) for x in current]
        if previous:
            overlap = np.empty((n, n))
            projected = np.empty_like(overlap)
            for i, (bra, norm) in enumerate(previous):
                for j, x in enumerate(current):
                    scale = np.sqrt(norm * norms[j])
                    overlap[i, j] = driver.expectation(bra, ident, x) / scale
                    projected[i, j] = (
                        driver.expectation(bra, mpo, x) / scale - energies[j] * overlap[i, j]
                    )
            info.update(
                lower_bond_overlap=overlap.tolist(),
                residual_lower_witness=np.abs(projected).max(axis=0).tolist(),
            )
        info.update(norms=norms, elapsed_with_checks=perf_counter() - start)
        save()
        previous = list(zip(current, norms, strict=True))
    report.update(elapsed=perf_counter() - start, complete=True)
    save()


if __name__ == "__main__":
    main()
