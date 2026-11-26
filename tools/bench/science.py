"""Run each science oracle in its own environment and retain comparable results."""

import argparse
import importlib.metadata
import json
import os
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import save_npz
from scipy.sparse.linalg import eigsh

CATALOG = Path("runs/hamiltonian/cases.json")
if not CATALOG.is_file():
    CATALOG = Path(__file__).with_name("cases.json")


def publish(path, body):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(body, indent=2) + "\n")
    temporary.replace(path)


def environment():
    versions = {
        "python": platform.python_version(),
        "node": platform.node(),
        "job": os.getenv("SLURM_JOB_ID"),
    }
    for name in ("numpy", "scipy", "torch", "pyscf", "netket", "block2", "jax", "jaxlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def diagnostics(matrix, energies, vectors):
    r = np.linalg.norm(matrix @ vectors - vectors * energies, axis=0)
    return {
        "roots": energies.tolist(),
        "absolute_residuals": r.tolist(),
        "residuals": (r / np.maximum(1, abs(energies))).tolist(),
        "orthogonality": float(
            np.linalg.norm(vectors.conj().T @ vectors - np.eye(len(energies)), 2)
        ),
    }


def _pyscf(case):
    from pyscf import gto, scf

    length = case["bond_angstrom"]
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {length}", basis=case["basis"], unit="Angstrom", verbose=0)
    return scf.RHF(mol).run()


def science_case(case, name, engine, out):
    start = perf_counter()
    if case["model"] == "h2":
        mf = _pyscf(case)
        if engine == "candidate":
            from nqs_torch.chemistry import from_pyscf_rhf

            both = from_pyscf_rhf(mf)
            sol = both.total.diagonalize(k=case["k"])
            electronic = both.electronic.diagonalize(k=case["k"])
            offset = both.nuclear_repulsion
            np.testing.assert_allclose(
                sol.eigenvalues.numpy(), electronic.eigenvalues.numpy() + offset, rtol=0, atol=1e-12
            )
            assert abs(offset - mf.mol.energy_nuc()) < 1e-15
            result = diagnostics(
                both.total.to_scipy_csr(), sol.eigenvalues.numpy(), sol.eigenvectors.numpy()
            )
            result["electronic"] = electronic.eigenvalues.tolist()
        else:
            from pyscf import fci

            cisolver = fci.FCI(mf, singlet=False)
            offset = mf.mol.energy_nuc()
            result = {"roots": cisolver.kernel(nroots=case["k"])[0].tolist()}
            result["electronic"] = (np.array(result["roots"]) - offset).tolist()
        result["nuclear_repulsion"] = offset
    elif engine == "candidate":
        from candidate_models import make_model

        h = make_model(case)
        assembly_start = perf_counter()
        matrix = h.to_scipy_csr()
        assembly_seconds = perf_counter() - assembly_start
        sol = h.diagonalize(k=case["k"], representation="csr")
        result = diagnostics(matrix, sol.eigenvalues.numpy(), sol.eigenvectors.numpy())
        result.update(dimension=matrix.shape[0], nnz=matrix.nnz, assembly_seconds=assembly_seconds)
        if case["suite"] == "netket":
            save_npz(out / f"{name}.npz", matrix, compressed=False)
            if case["model"] == "hubbard":
                sgf = make_model(case, sgf=True)
                low = sgf.diagonalize(k=1).eigenvalues.item()
                assert abs(low - result["roots"][0]) < 1e-10
                result["sgf_ground"] = low
    elif engine == "netket":
        from reference_models import netket_basis, netket_operator

        op = netket_operator(case)
        matrix = op.to_sparse().tocsr()
        perm, _, sign = netket_basis(case, op)
        matrix = matrix[perm, :][:, perm].multiply(sign[:, None] * sign[None, :]).tocsr()
        matrix.eliminate_zeros()
        energy, vectors = np.linalg.eigh(matrix.toarray())
        k = case["k"]
        result = diagnostics(matrix, energy[:k], vectors[:, :k])
        result.update(dimension=matrix.shape[0], nnz=matrix.nnz)
        save_npz(out / f"{name}.npz", matrix, compressed=False)
    elif engine == "block2":
        from reference_models import dmrg

        energy = dmrg(case, name)
        result = {"roots": [energy], "tutorial_error": abs(energy - case["dmrg_reference"])}
        if result["tutorial_error"] > case["dmrg_tol"]:
            raise AssertionError(result)
    else:
        from reference_models import independent_tutorial_matrix

        matrix = independent_tutorial_matrix(case)
        energy, vec = eigsh(
            matrix,
            k=case["k"],
            which="SA",
            tol=5e-12,
            v0=np.random.default_rng(0).normal(size=matrix.shape[0]),
        )
        result = diagnostics(matrix, energy, vec)
        result.update(dimension=matrix.shape[0], nnz=matrix.nnz)
    if max(result.get("residuals", (0,))) > 1e-9 or result.get("orthogonality", 0) > 1e-9:
        raise AssertionError(result)
    result.update(
        seconds=perf_counter() - start,
        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["candidate", "netket", "pyscf", "block2", "independent"])
    parser.add_argument("--case", action="append")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.catalog.read_text())
    engines = {
        "candidate": {"netket", "pyscf", "block2"},
        "netket": {"netket"},
        "pyscf": {"pyscf"},
        "block2": {"block2"},
        "independent": {"block2"},
    }
    out = args.output or Path("logs/hamiltonian") / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True, exist_ok=True)
    publish(out / "environment.json", environment())
    failed = []
    for name in args.case or [
        n for n, case in cases.items() if case["suite"] in engines[args.engine]
    ]:
        try:
            result = science_case(cases[name], name, args.engine, out)
            result["status"] = "computed"
        except Exception as exc:
            import traceback

            traceback.print_exc()
            failed.append(name)
            result = {"status": "failed", "error": repr(exc)}
        publish(out / f"{name}.json", result)
        print(name, json.dumps(result), flush=True)
    if failed:
        raise SystemExit(f"failed cases: {', '.join(failed)}")


if __name__ == "__main__":
    main()
