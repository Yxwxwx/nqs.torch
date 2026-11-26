"""Capture row generation, sector rank, and matrix-free apply in separate Torch traces."""

import argparse
import cProfile
import json
import os
import pstats
import shutil
from pathlib import Path

import torch
from candidate_models import make_model
from science import CATALOG
from torch.profiler import ProfilerActivity, profile, record_function


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="heisenberg-16-k4")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--end-to-end", action="store_true")
    args = p.parse_args()
    case = json.loads(CATALOG.read_text())[args.case]
    if args.end_to_end:
        from ed import _candidate

        for _ in range(3):
            _candidate(case, args.device, "csr")
        with cProfile.Profile() as prof:
            for _ in range(20):
                _candidate(case, args.device, "csr")
        pstats.Stats(prof).strip_dirs().sort_stats("cumulative").print_stats(35)
        return
    h = make_model(case)
    x = next(h.index.iter_chunks(4096, args.device))
    # Measure production kernels with the device/index caches already populated.
    rows = h._plan.rows(x)
    h.index._rank(rows.states)
    is_cuda = args.device == "cuda"
    activity = [ProfilerActivity.CPU]
    if is_cuda:
        activity.append(ProfilerActivity.CUDA)

    def sync():
        if is_cuda:
            torch.cuda.synchronize()

    sync()
    with profile(activities=activity, record_shapes=True, profile_memory=True) as prof:
        with record_function("sector_unrank"):
            x = next(h.index.iter_chunks(4096, args.device))
        with record_function("compiled_connections"):
            rows = h._plan.rows(x)
        with record_function("sector_rank"):
            h.index._rank(rows.states)
        sync()
    print(
        prof.key_averages().table(
            sort_by="self_cuda_time_total" if is_cuda else "self_cpu_time_total", row_limit=24
        )
    )
    trace = Path(os.environ["TMPDIR"]) / "ed.json"
    prof.export_chrome_trace(str(trace))
    out = Path("logs/ed-performance") / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(trace, out / "ed-trace.json")


if __name__ == "__main__":
    main()
