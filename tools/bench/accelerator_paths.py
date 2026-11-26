"""Compare NVIDIA sparse kernels and compilation at matched FP64/complex128 accuracy."""

import json
import os
import shutil
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from candidate_models import make_model
from science import CATALOG, environment, publish

from nqs_torch import exact
from nqs_torch.exact import _block
from nqs_torch.exact._binary import lower_binary
from nqs_torch.exact._operator import _matrix_free, _numpy_dtype


def wall(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000, value


def event_trials(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    results = []
    for _ in range(7):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        results.append(begin.elapsed_time(end) / 20)
    return {"event_ms": results, "median_ms": median(results)}


def csr_columns(csr, v):
    return torch.stack([torch.mv(csr, col.contiguous()) for col in v.unbind(1)], dim=1)


def spmm(h, csr, matrix, width):
    dtype = h.dtype
    x = torch.randn((matrix.shape[0], width), dtype=dtype, device="cuda")
    expected = matrix @ x.cpu().numpy()
    col = x.T.contiguous().T
    _, fused = wall(lambda: _matrix_free(h, 4096, device="cuda", index_budget=64 << 20))
    routes = {
        "csr_mm_row_major": lambda: torch.sparse.mm(csr, x),
        "csr_mm_column_input": lambda: torch.sparse.mm(csr, col),
        "csr_mm_column_conversion": lambda: torch.sparse.mm(csr, x.T.contiguous().T),
        "csr_separate_mv": lambda: csr_columns(csr, x),
        "packed_triton_matrix_free": lambda: fused(x),
    }
    if width == 1:
        routes["csr_mv"] = lambda: torch.mv(csr, x[:, 0])[:, None]
    result = {}
    for name, fn in routes.items():
        try:
            first, value = wall(fn)
        except (NotImplementedError, RuntimeError) as error:
            result[name] = {"error": str(error).splitlines()[0]}
            continue
        np.testing.assert_allclose(value.cpu().numpy(), expected, atol=1e-12, rtol=1e-12)
        result[name] = {
            "first_ms": first,
            "max_error": float(np.max(np.abs(value.cpu().numpy() - expected))),
            **event_trials(fn),
        }
    return result


def compare_solvers(h, k):
    """Test library composition and rank-safe QR alternatives in full ED."""
    qr, auto_csr = _block._orthogonalize, exact._device_csr_mm
    result = {}

    def qr_svd(x, basis=None, *, cholesky=False):
        return qr(x, basis, cholesky=False)

    def cholesky_qr2(x, basis=None, *, cholesky=False):
        return qr(x, basis, cholesky=True)

    def csr_spmm(sparse, v, *, tune=False):
        return torch.sparse.mm(sparse, v.contiguous())

    def csr_spmv(sparse, v, *, tune=False):
        return csr_columns(sparse, v)

    try:
        for representation in ("csr", "matrix_free"):

            def solve():
                return h.diagonalize(k=k, representation=representation, device="cuda", tol=1e-9)

            options = {
                "previous": (qr_svd, csr_spmm),
                "automatic": (qr, auto_csr),
                "cholesky_qr2": (cholesky_qr2, csr_spmm),
            }
            if representation == "csr":
                options.update(
                    column_spmv=(qr_svd, csr_spmv),
                    cholesky_and_column_spmv=(cholesky_qr2, csr_spmv),
                )
            rows = {name: {"warm_ms": []} for name in options}
            for i in range(6):
                for name in list(options)[:: (-1 if i % 2 else 1)]:
                    _block._orthogonalize, exact._device_csr_mm = options[name]
                    elapsed, sol = wall(solve)
                    if i == 0:
                        rows[name]["first_ms"] = elapsed
                    else:
                        rows[name]["warm_ms"].append(elapsed)
                    rows[name].update(
                        roots=sol.eigenvalues.tolist(),
                        max_residual=sol.residuals.max().item(),
                        orthogonality=sol.orthogonality,
                        matvecs=sol.matvecs,
                    )
            for row in rows.values():
                row["median_ms"] = median(row["warm_ms"])
                np.testing.assert_allclose(
                    row["roots"], rows["previous"]["roots"], atol=1e-10, rtol=0
                )
            result[representation] = rows
            _block._orthogonalize, exact._device_csr_mm = qr, auto_csr
    finally:
        _block._orthogonalize, exact._device_csr_mm = qr, auto_csr
    return result


def compile_packed(h, matrix):
    """Try fusion over a fixed-shape packed exchange apply before dynamic row compaction."""
    plan = lower_binary(h, _numpy_dtype(h), 64 << 20)
    if plan is None:
        return None

    def upload(values):
        return torch.as_tensor(np.asarray(values), device="cuda")

    def tables(entries):
        shifts = upload([key if len(key) == 2 else (key[0], -1) for key in entries])
        return shifts[:, 0], shifts[:, 1], upload(list(entries.values()))

    codes = upload(plan.codes.astype(np.int64))
    ranks = upload(plan.rank)
    da, db, diagonal = tables(plan.diagonal)
    ea, eb, exchange = tables(plan.exchanges)

    def apply(v):
        word = codes[:, None]
        left = (word >> da) & 1
        pattern = torch.where(db >= 0, left * 2 + ((word >> db.clamp_min(0)) & 1), left)
        diag = diagonal.gather(1, pattern.T).sum(0) + plan.constant
        left, right = (word >> ea) & 1, (word >> eb) & 1
        weights = exchange.gather(1, (2 * left + right).T).T
        mask = torch.where(left != right, (1 << ea) | (1 << eb), 0)
        targets = ranks[word ^ mask]
        return diag[:, None] * v + (weights[:, :, None] * v[targets]).sum(1)

    v = torch.randn((matrix.shape[0], 4), dtype=h.dtype, device="cuda")
    expected = matrix @ v.cpu().numpy()
    result = {}
    for name, fn in (("eager", apply), ("compiled", torch.compile(apply, fullgraph=True))):
        try:
            first, values = wall(lambda: fn(v))
        except Exception as error:
            result[name] = {"error": str(error)[:2000]}
            continue
        np.testing.assert_allclose(values.cpu().numpy(), expected, atol=1e-12, rtol=1e-12)
        result[name] = {"first_ms": first, **event_trials(lambda: fn(v))}
    return result


def compile_experiment(h, csr, k):
    d = h.index.dimension
    x = torch.randn((d, k), dtype=h.dtype, device="cuda")
    probes = {
        "torch_csr_spmm": (lambda sparse, v: torch.sparse.mm(sparse, v), (csr, x)),
        "public_connections": (h.connections, (next(h.index.iter_chunks(16, "cuda")),)),
    }
    result = {}
    for name, (fn, args) in probes.items():
        try:
            cold, actual = wall(lambda: torch.compile(fn, fullgraph=True)(*args))
            torch.testing.assert_close(actual, fn(*args), atol=1e-12, rtol=1e-12)
            result[name] = {"status": "compiled", "first_ms": cold}
        except Exception as error:
            result[name] = {"status": "unsupported", "error": str(error)[:2000]}

    original = _block._ritz_residual
    compiled = torch.compile(original, fullgraph=True, dynamic=True)

    def solve():
        return h.diagonalize(k=k, representation="matrix_free", device="cuda", tol=1e-9)

    first_eager, oracle = wall(solve)
    trial = {"first_eager_ms": first_eager}
    try:
        _block._ritz_residual = compiled
        first_compiled, e = wall(solve)
        torch.testing.assert_close(e.eigenvalues, oracle.eigenvalues, atol=1e-10, rtol=0)
        trial["first_compiled_ms"] = first_compiled
        series = {"eager_ms": [], "compiled_ms": []}
        for i in range(5):
            order = [("eager_ms", original), ("compiled_ms", compiled)]
            if i % 2:
                order.reverse()
            for name, fn in order:
                _block._ritz_residual = fn
                elapsed, e = wall(solve)
                torch.testing.assert_close(e.eigenvalues, oracle.eigenvalues, atol=1e-10, rtol=0)
                series[name].append(elapsed)
        trial.update(series)
        trial.update(
            eager_median_ms=median(series["eager_ms"]),
            compiled_median_ms=median(series["compiled_ms"]),
            max_residual=float(e.residuals.max()),
        )
    except Exception as error:
        trial["error"] = str(error)[:2000]
    finally:
        _block._ritz_residual = original
    result["ritz_residual_in_matrix_free_ed"] = trial
    return result


def main():
    from torch.profiler import ProfilerActivity, profile, record_function

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--solver-alternatives", action="store_true")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    torch.manual_seed(308)
    cases = json.loads(CATALOG.read_text())
    out = Path("logs/accelerator-paths") / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True, exist_ok=True)
    publish(out / "environment.json", {**environment(), "gpu": torch.cuda.get_device_name()})
    for name in args.case or ("heisenberg-20-k4", "heisenberg-12-complex"):
        case = cases[name]
        h = make_model(case)
        a = h.to_scipy_csr()
        upload, csr = wall(
            lambda: torch.sparse_csr_tensor(
                torch.from_numpy(a.indptr).cuda(),
                torch.from_numpy(a.indices).cuda(),
                torch.from_numpy(a.data).cuda(),
                size=a.shape,
                check_invariants=False,
            )
        )
        result = {"csr_upload_ms": upload, "spmm": {}}
        for k in (1, 4):
            result["spmm"][str(k)] = spmm(h, csr, a, k)
        publish(out / f"{name}.json", result)
        print(name, "spmm", json.dumps(result), flush=True)
        if args.solver_alternatives:
            result["solver_alternatives"] = compare_solvers(h, case["k"])
            publish(out / f"{name}.json", result)
            result["compile_packed_exchange"] = compile_packed(h, a)
            publish(out / f"{name}.json", result)
            print(name, json.dumps(result["solver_alternatives"]), flush=True)
            continue
        result["compile"] = compile_experiment(h, csr, case["k"])
        publish(out / f"{name}.json", result)
        print(name, "compile", json.dumps(result["compile"]), flush=True)
        if name == "heisenberg-20-k4":
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                with record_function("resident_cuda_csr_ed"):
                    h.diagonalize(k=4, representation="csr", device="cuda", tol=1e-9)
                    torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=24))
            trace = Path(os.environ["TMPDIR"]) / "cuda-ed.json"
            prof.export_chrome_trace(str(trace))
            shutil.copyfile(trace, out / trace.name)


if __name__ == "__main__":
    main()
