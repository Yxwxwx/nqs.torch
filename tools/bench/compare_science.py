"""Compare independent scientific artifacts and fail visibly on any mismatch."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from science import CATALOG, publish
from scipy.sparse import load_npz


def read(root, name):
    val = json.loads((root / f"{name}.json").read_text())
    if val.get("status") != "computed":
        raise ValueError(f"{root}/{name}: {val}")
    return val


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "netket", "pyscf", "independent", "bose-dmrg", "holstein-dmrg"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    cases = json.loads(CATALOG.read_text())
    results = {}
    failed = False
    for name, case in cases.items():
        suite = case["suite"]
        if suite not in {"netket", "pyscf", "block2"}:
            continue
        try:
            candidate = read(args.candidate, name)
            ref_path = args.independent if suite == "block2" else getattr(args, suite)
            reference = read(ref_path, name)
            energy = np.asarray(candidate["roots"])
            delta = abs(energy - reference["roots"])
            metrics = {"root_error": delta.tolist(), "roots": candidate["roots"]}
            assert np.max(delta) <= 1e-10
            for row in (candidate, reference):
                assert max(row.get("residuals", [0])) <= 1e-9
                assert row.get("orthogonality", 0) <= 1e-9
            metrics["largest_candidate_residual"] = max(candidate["residuals"])
            metrics["candidate_orthogonality"] = candidate["orthogonality"]
            if suite == "netket":
                a = load_npz(args.candidate / f"{name}.npz")
                b = load_npz(args.netket / f"{name}.npz")
                assert a.shape == b.shape and a.nnz == b.nnz
                metrics.update(
                    dimension=a.shape[0],
                    nnz=a.nnz,
                    max_matrix_error=float(np.max(abs((a - b).data), initial=0)),
                )
                assert metrics["max_matrix_error"] <= 1e-12
                rng = np.random.default_rng(413)
                v = rng.normal(size=a.shape[0]) + 1j * rng.normal(size=a.shape[0])
                metrics["max_complex_matvec_error"] = float(np.max(abs(a @ v - b @ v)))
                assert metrics["max_complex_matvec_error"] <= 1e-12
                if name in ("hubbard-1d-pbc", "hubbard-2d-pbc"):
                    d, nnz, e = (
                        (36, 222, -2.102748483462075)
                        if case["sites"] == 4
                        else (400, 4700, -3.78982307166775)
                    )
                    assert (a.shape[0], a.nnz) == (d, nnz) and abs(energy[0] - e) <= 1e-10
            elif suite == "pyscf":
                metrics["electronic"] = candidate["electronic"]
                metrics["electronic_error"] = abs(
                    np.array(candidate["electronic"]) - reference["electronic"]
                ).tolist()
                metrics["nuclear_repulsion"] = candidate["nuclear_repulsion"]
                assert max(metrics["electronic_error"]) <= 1e-10
                assert abs(candidate["nuclear_repulsion"] - reference["nuclear_repulsion"]) <= 1e-12
            else:
                dmrg = read(args.bose_dmrg if case["model"] == "bose" else args.holstein_dmrg, name)
                assert (candidate["dimension"], candidate["nnz"]) == (
                    reference["dimension"],
                    reference["nnz"],
                )
                metrics.update(
                    dimension=candidate["dimension"],
                    nnz=candidate["nnz"],
                    independent_ed=reference["roots"][0],
                    block2_dmrg=dmrg["roots"][0],
                    dmrg_error=abs(energy[0] - dmrg["roots"][0]),
                    dmrg_tolerance=case["dmrg_tol"],
                )
                assert metrics["dmrg_error"] <= case["dmrg_tol"]
            results[name] = {"status": "pass", **metrics}
        except Exception as e:
            failed = True
            results[name] = {"status": "failed", "error": repr(e)}
        print(name, results[name])
    out = args.output or Path("logs/hamiltonian") / os.environ["SLURM_JOB_ID"] / "comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    publish(out, results)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
