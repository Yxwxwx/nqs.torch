"""Measure independent assembly, upload, and resident CSR and matrix-free SpMM."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from candidate_models import make_model
from science import CATALOG, environment, publish

from nqs_torch.exact._operator import _matrix_free


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", action="append")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    cases = json.loads(CATALOG.read_text())
    out = Path("logs/ed-spmm") / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True, exist_ok=True)
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None

    def measure(fn):
        sync()
        t = perf_counter()
        value = fn()
        sync()
        return (perf_counter() - t) * 1000, value

    def event(fn):
        if not cuda:
            return measure(fn)[0]
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end)

    for name in args.case or ["heisenberg-12-complex", "heisenberg-20-k4"]:
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        plan_ms, h = measure(lambda: make_model(cases[name]))
        index_ms, d = measure(lambda: h.index.dimension)
        assembly_ms, a = measure(h.to_scipy_csr)
        functions = {}
        stats = dict(plan_ms=plan_ms, index_ms=index_ms, assembly_ms=assembly_ms, d=d, nnz=a.nnz)
        if cuda:
            upload, matrix = measure(
                lambda: torch.sparse_csr_tensor(
                    torch.from_numpy(a.indptr).cuda(),
                    torch.from_numpy(a.indices).cuda(),
                    torch.from_numpy(a.data).cuda(),
                    size=a.shape,
                    check_invariants=False,
                )
            )
            stats["upload_ms"] = upload
            functions["csr"] = lambda v: torch.sparse.mm(matrix, v)
        else:
            functions["csr"] = lambda v: torch.from_numpy(a @ v.numpy())
        prepare, apply = measure(
            lambda: _matrix_free(h, 4096, device=args.device, index_budget=64 << 20)
        )
        stats["matrix_free_prepare_ms"] = prepare
        functions["matrix_free"] = apply
        for k in (1, 4):
            gen = torch.Generator(device=args.device).manual_seed(308)
            v = torch.randn((d, k), device=args.device, dtype=h.dtype, generator=gen)
            oracle = a @ v.cpu().numpy()
            for method, fn in functions.items():
                cold, av = measure(lambda: fn(v))
                np.testing.assert_allclose(av.cpu().numpy(), oracle, rtol=1e-12, atol=1e-12)
                for _ in range(3):
                    fn(v)
                sync()
                events = [event(lambda: fn(v)) for _ in range(11)]
                wall = [measure(lambda: fn(v))[0] for _ in range(11)]
                stats[f"{method}_k{k}"] = dict(
                    first_ms=cold,
                    median_resident_ms=median(events),
                    wall_ms=wall,
                    event_ms=events,
                    max_error=float(np.max(np.abs(oracle - av.cpu().numpy()))),
                )
        if cuda:
            stats["peak_torch_cuda_bytes"] = torch.cuda.max_memory_allocated()
        stats["environment"] = environment()
        stats["status"] = "pass"
        publish(out / f"{name}.json", stats)
        print(name, json.dumps(stats))


if __name__ == "__main__":
    main()
