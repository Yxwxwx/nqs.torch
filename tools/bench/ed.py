"""Alternate fresh-model ED trials in persistent, independently pinned interpreters."""

import argparse
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from science import CATALOG, diagnostics, environment, publish

SEED = 308
TOL = 1e-9


def _candidate(case, device, representation, tol=TOL):
    import torch
    from candidate_models import make_model

    is_cuda = device == "cuda"
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    h = make_model(case)
    built = perf_counter()
    dimension = h.index.dimension
    index_seconds = perf_counter() - built
    assemble = h.to_scipy_csr
    stages = {"model_ms": (built - start) * 1000, "sector_index_ms": index_seconds * 1000}

    def measured(**options):
        t = perf_counter()
        a = assemble(**options)
        stages.update(csr_ms=(perf_counter() - t) * 1000, nnz=a.nnz)
        return a

    h.to_scipy_csr = measured
    result = h.diagonalize(
        k=case["k"], device=device, representation=representation, tol=tol, seed=SEED
    )
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return {
        "milliseconds": 1000 * elapsed,
        "dimensions": dimension,
        "dtype": str(h.dtype).split(".")[-1],
        "roots": result.eigenvalues.tolist(),
        "residuals": result.residuals.tolist(),
        "absolute_residuals": result.absolute_residuals.tolist(),
        "orthogonality": result.orthogonality,
        "cuda_allocator_peak_bytes": torch.cuda.max_memory_allocated() if is_cuda else None,
        "candidate_matvecs": result.matvecs,
        "iterations": result.iterations,
        "restarts": result.restarts,
        "solver": result.solver,
        **stages,
    }


def _reference(case, tol=TOL):
    from reference_models import netket_operator
    from scipy.sparse.linalg import LinearOperator, eigsh

    start = perf_counter()
    op = netket_operator(case)
    built = perf_counter()
    matrix = op.to_sparse().tocsr()
    assembled = perf_counter()
    n = matrix.shape[0]
    k = case["k"]
    calls = 0

    def mv(v):
        nonlocal calls
        calls += 1
        return matrix @ v

    rng = np.random.default_rng(SEED)
    ncv = min(n, max(20, 2 * k + 1))

    def solve(apply, count):
        v0 = rng.normal(size=n)
        if matrix.dtype.kind == "c":
            v0 = v0 + 1j * rng.normal(size=n)
        a = LinearOperator(matrix.shape, matvec=apply, dtype=matrix.dtype)
        return eigsh(a, k=count, which="SA", tol=0.05 * tol, v0=v0, ncv=ncv)

    def project(v):
        q = np.linalg.qr(v)[0]
        small = q.conj().T @ (matrix @ q)
        e, u = np.linalg.eigh((small + small.conj().T) * 0.5)
        return e, q @ u

    roots, vectors = solve(mv, k)
    roots, vectors = project(vectors)
    # Certify multiplicity against an independent start in the deflated operator.
    for _ in range(k if k > 1 else 0):
        shift = roots[-1] + max(1, abs(roots[-1]))
        conjugate = vectors.conj()

        def deflate(v):
            projection = np.einsum("ij,i->j", conjugate, v)
            return mv(v) + np.einsum("ij,j->i", vectors, (shift - roots) * projection)

        lower, direction = solve(deflate, 1)
        if lower[0] >= roots[-1] - tol * max(1, abs(roots[-1])):
            break
        roots, vectors = project(np.column_stack((vectors, direction)))
        roots, vectors = roots[:k], vectors[:, :k]
    stats = diagnostics(matrix, roots, vectors)
    stop = perf_counter()
    return {
        "milliseconds": 1000 * (stop - start),
        "dimensions": n,
        "dtype": matrix.dtype.name,
        "model_ms": 1000 * (built - start),
        "csr_ms": 1000 * (assembled - built),
        "nnz": matrix.nnz,
        "reference_matvecs": calls,
        **stats,
    }


def _worker(engine, device, representation, tol):
    cases = json.loads(CATALOG.read_text())
    if engine == "candidate":
        import scipy
        import torch

        affinity = len(os.sched_getaffinity(0))
        torch.set_num_threads(min(affinity, int(os.environ.get("OMP_NUM_THREADS", 1))))
        print(
            json.dumps(
                {
                    **environment(),
                    "torch_cuda": torch.version.cuda,
                    "torch_config": torch.__config__.show(),
                    "scipy_config": scipy.show_config(mode="dicts"),
                }
            ),
            flush=True,
        )
    elif engine == "reference":
        import jax
        import scipy

        jax.config.update("jax_enable_x64", True)
        print(
            json.dumps({**environment(), "blas": scipy.show_config(mode="dicts")}, default=str),
            flush=True,
        )
    else:
        from reference_models import hubbard_dmrg

        oracle = {}
        print(json.dumps(environment()), flush=True)
    for line in sys.stdin:
        name = line.strip()
        try:
            case = cases[name]
            if engine == "candidate":
                result = _candidate(case, device, representation, tol)
            elif engine == "reference":
                result = _reference(case, tol)
            else:
                result = hubbard_dmrg(case, SEED, tol, oracle)
            result["process_highwater_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["status"] = "computed"
        except Exception as e:
            import traceback

            traceback.print_exc()
            result = {"status": "failed", "error": repr(e)}
        print(json.dumps(result), flush=True)


def request(worker, name):
    worker.stdin.write(name + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"benchmark worker exited with code {worker.poll()}")
    return json.loads(line)


def summary(candidate, reference, tol=TOL):
    if any(p["status"] != "computed" for p in candidate + reference):
        return {"status": "failed"}
    error = max(max(abs(np.asarray(a["roots"]) - b["roots"])) for a, b in zip(candidate, reference))
    same_payload = all(
        a["dimensions"] == b["dimensions"]
        and a["dtype"] == b["dtype"]
        and len(a["roots"]) == len(b["roots"])
        for a, b in zip(candidate, reference)
    )
    if (
        not same_payload
        or error > 1e-10
        or any(
            max(p["residuals"]) > tol or p["orthogonality"] > 1e-9 for p in candidate + reference
        )
    ):
        return {"status": "numerical_mismatch", "root_error": float(error)}
    a = np.array([r["milliseconds"] for r in candidate])
    b = np.array([r["milliseconds"] for r in reference])
    ratio = a / b
    bootstrap = np.random.default_rng(691).choice(ratio, size=(10000, len(ratio)), replace=True)
    ci = np.quantile(np.median(bootstrap, axis=1), [0.025, 0.975])
    return {
        "status": "pass" if ci[1] < 1 else "performance_target_unmet",
        "root_error": float(error),
        "median_candidate_ms": float(np.median(a)),
        "median_reference_ms": float(np.median(b)),
        "median_paired_ratio": float(np.median(ratio)),
        "ratio_95ci": ci.tolist(),
        "candidate_iqr_ms": np.quantile(a, [0.25, 0.75]).tolist(),
        "reference_iqr_ms": np.quantile(b, [0.25, 0.75]).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", choices=["candidate", "reference", "block2"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--representation", choices=["csr", "matrix_free"], default="csr")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--tol", type=float, default=TOL)
    p.add_argument("--with-block2", action="store_true")
    p.add_argument("--case", action="append")
    p.add_argument("--suite", choices=["performance", "netket"], default="performance")
    args = p.parse_args()
    if args.worker:
        _worker(args.worker, args.device, args.representation, args.tol)
        return
    if args.rounds < 3:
        p.error("at least three paired rounds are required")
    if args.with_block2 and (
        args.case != ["hubbard-2d-pbc"] or args.device != "cpu" or args.representation != "csr"
    ):
        p.error("--with-block2 requires --case hubbard-2d-pbc with CPU CSR")
    cases = json.loads(CATALOG.read_text())
    out = Path("logs/ed-performance") / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True, exist_ok=True)
    workers = {}
    failures = []
    try:
        engines = [
            ("reference", ".venv-bench/bin/python"),
            ("candidate", ".venv/bin/python"),
        ]
        if args.with_block2:
            engines.append(("block2", ".venv-bench/bin/python"))
        for name, python in engines:
            command = [
                python,
                __file__,
                "--worker",
                name,
                "--device",
                args.device,
                "--representation",
                args.representation,
                "--tol",
                str(args.tol),
            ]
            env = {**os.environ, "JAX_PLATFORMS": "cpu"}
            workers[name] = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=env,
            )
        environments = {
            name: json.loads(worker.stdout.readline()) for name, worker in workers.items()
        }
        publish(out / "environment.json", environments)
        for name in args.case or [
            key for key, case in cases.items() if case["suite"] == args.suite
        ]:
            cold = {key: request(worker, name) for key, worker in workers.items()}
            print(name, "warmup", cold, flush=True)
            trials = {key: [] for key in workers}
            for i in range(
                args.rounds if all(r["status"] == "computed" for r in cold.values()) else 0
            ):
                order = list(workers)[:: (-1 if i % 2 else 1)]
                for key in order:
                    trials[key].append(request(workers[key], name))
                print(
                    name,
                    i,
                    {
                        key: rows[-1]["milliseconds"] if "milliseconds" in rows[-1] else rows[-1]
                        for key, rows in trials.items()
                    },
                    flush=True,
                )
            stats = (
                summary(trials["candidate"], trials["reference"], args.tol)
                if trials["candidate"]
                else {"status": "failed"}
            )
            if args.device == "cuda" and stats["status"] in {"pass", "performance_target_unmet"}:
                stats["status"] = "timed_cross_device"
            result = {
                "case": cases[name],
                "residual_gate": args.tol,
                "seed": SEED,
                "cold": cold,
                "trials": trials,
                "device": args.device,
                "representation": args.representation,
                "reference": "NetKet CPU CSR, SciPy ARPACK",
                "same_device_comparison": args.device == "cpu",
                **stats,
            }
            if args.with_block2:
                comparison = (
                    summary(trials["candidate"], trials["block2"], args.tol)
                    if trials["candidate"]
                    else {"status": "failed"}
                )
                result["block2_comparison"] = comparison
                print(name, "block2", comparison)
                if comparison["status"] in {"failed", "numerical_mismatch"}:
                    failures.append(name + " (block2)")
            publish(out / f"{name}.json", result)
            print(name, stats)
            mandatory = args.device == "cpu" and args.representation == "csr"
            if stats["status"] in {"failed", "numerical_mismatch"} or (
                mandatory and stats["status"] != "pass"
            ):
                failures.append(name)
    finally:
        for worker in workers.values():
            worker.stdin.close()
            worker.wait(timeout=30)
    if failures:
        raise SystemExit("ED gates unmet: " + ", ".join(failures))


if __name__ == "__main__":
    main()
