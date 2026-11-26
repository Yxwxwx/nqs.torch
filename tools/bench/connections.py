"""Pair the 4x4 Hubbard row workloads on one GPU and verify every padded row."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from candidate_models import make_model
from science import CATALOG, environment, publish

LEGACY = Path("/home/Yxwxwx/code/nqs.cpp")


def dense_adapter(h, occupations, slots):
    x = occupations[:, ::2] + 2 * occupations[:, 1::2]
    rows = h._plan.rows(h.space.check(x))
    out = occupations[:, None, :].expand(-1, slots, -1).clone()
    values = rows.diagonal.new_zeros((len(x), slots))
    values[:, 0] = rows.diagonal
    counts = rows.row_offsets.diff()
    ids = torch.repeat_interleave(
        torch.arange(len(x), device=x.device), counts, output_size=len(rows.values)
    )
    packed_pos = torch.arange(len(rows.values), device=x.device) - rows.row_offsets[ids] + 1
    out[ids, packed_pos, ::2] = (rows.states & 1).to(out.dtype)
    out[ids, packed_pos, 1::2] = (rows.states >> 1).to(out.dtype)
    values[ids, packed_pos] = rows.values
    offsets = torch.arange(len(x) + 1, device=x.device) * slots
    return out.flatten(0, 1), values.flatten(), offsets


def sample(case):
    rng = np.random.default_rng(case["seed"])
    n = case["sites"]
    x = np.zeros((case["samples"], 2 * n), dtype=np.uint8)
    for i in range(len(x)):
        for spin in (0, 1):
            slots = rng.choice(n, size=n // 2, replace=False)
            x[i, 2 * slots + spin] = 1
    return x


def verify(a, b, width, slots):
    def canonical(output):
        x, values, offsets = (arr.cpu().numpy() for arr in output)
        assert x.dtype == np.uint8 and values.dtype == np.float64
        x, values = x.reshape(-1, slots, width), values.reshape(-1, slots)
        np.testing.assert_array_equal(offsets, np.arange(len(x) + 1) * slots)
        codes = (x.astype(np.int64) @ (1 << np.arange(width))).astype(np.int64)
        codes[values == 0] = -1
        order = np.argsort(codes[:, 1:], axis=1) + 1
        return (
            codes[:, 0],
            values[:, 0],
            np.take_along_axis(codes, order, 1),
            np.take_along_axis(values, order, 1),
        )

    for x, y in zip(canonical(a), canonical(b)):
        np.testing.assert_array_equal(x, y)


def statistics(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ratio = a / b
    indices = np.random.default_rng(94).integers(0, len(a), (10000, len(a)))
    ci = np.quantile(np.median(ratio[indices], axis=1), [0.025, 0.975])
    return dict(
        candidate_median_ms=float(np.median(a)),
        reference_median_ms=float(np.median(b)),
        ratio=float(np.median(ratio)),
        ratio_95ci=ci.tolist(),
        candidate_iqr_ms=np.quantile(a, [0.25, 0.75]).tolist(),
        reference_iqr_ms=np.quantile(b, [0.25, 0.75]).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, default=LEGACY)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=12)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--generic", action="store_true", help="benchmark the PyTorch baseline")
    parser.add_argument("--legacy-libstdcxx", type=Path)
    args = parser.parse_args()
    if args.legacy_libstdcxx is not None:
        option = sys.argv.index("--legacy-libstdcxx")
        preload = str(args.legacy_libstdcxx.resolve(strict=True))
        if os.environ.get("LD_PRELOAD"):
            preload += ":" + os.environ["LD_PRELOAD"]
        argv = [arg for i, arg in enumerate(sys.argv) if i not in (option, option + 1)]
        os.execve(sys.executable, [sys.executable, *argv], {**os.environ, "LD_PRELOAD": preload})
    sys.path[:0] = [str(args.legacy), str(args.legacy / "build")]
    import nqscpp

    case = json.loads(CATALOG.read_text())["hubbard-connections"]
    out = Path("logs/hubbard-connections") / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(sample(case)).cuda()
    h = make_model(case)
    legacy = nqscpp.HubbardHamiltonian.two_dimensional(
        *case["shape"],
        case["particles"] // 2,
        case["particles"] // 2,
        hopping=case["t"],
        interaction=case["U"],
        boundary=nqscpp.LatticeBoundary.PERIODIC,
    )
    np.testing.assert_array_equal(legacy.bonds.tolist(), case["bonds"])
    plan = nqscpp.FermionConnectionPlan(legacy, "cuda:0")
    slots = case["slots"]
    assert plan.max_connections == slots

    def candidate():
        if args.generic:
            return dense_adapter(h, x, slots)
        return h.padded_fermion_connections(x, validate=False)

    def original():
        return plan.connections_dense(x)

    local = x[:, ::2] + 2 * x[:, 1::2]

    def compact():
        if args.generic:
            return h._plan.rows(h.space.check(local))
        return h.connections(local)

    def measure(fn, count):
        torch.cuda.synchronize()
        event_start, event_end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        begin = perf_counter()
        event_start.record()
        for _ in range(count):
            result = fn()
        event_end.record()
        event_end.synchronize()
        return (
            (perf_counter() - begin) * 1000 / count,
            event_start.elapsed_time(event_end) / count,
            result,
        )

    cold_candidate, _, result = measure(candidate, 1)
    cold_legacy, _, original_result = measure(original, 1)
    verify(result, original_result, x.shape[1], slots)
    del result, original_result
    compact_result = compact()
    generic = h._plan.rows(h.space.check(local))
    assert torch.equal(compact_result.row_offsets, generic.row_offsets)
    assert torch.equal(compact_result.diagonal, generic.diagonal)

    def ordered(rows):
        ids = torch.repeat_interleave(
            torch.arange(len(x), device=x.device),
            rows.row_offsets.diff(),
            output_size=len(rows.values),
        )
        code = (rows.states << (2 * torch.arange(rows.states.shape[1], device=x.device))).sum(1)
        order = torch.argsort((ids << x.shape[1]) + code)
        return code[order], rows.values[order]

    for a, b in zip(ordered(compact_result), ordered(generic)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    del compact_result, generic
    if args.profile:
        from torch.profiler import ProfilerActivity, profile, record_function

        activity = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with profile(activities=activity, record_shapes=True, profile_memory=True) as prof:
            with record_function("nqs_torch_connections_and_dense_adapter"):
                candidate()
                torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
        trace = Path(os.environ["TMPDIR"]) / "connections.json"
        prof.export_chrome_trace(str(trace))
        import shutil

        shutil.copyfile(trace, out / "connections-trace.json")
        return
    measure(candidate, 3)
    measure(original, 3)
    measure(compact, 3)
    series, events = (
        {k: [] for k in ("candidate", "legacy", "compact")},
        {k: [] for k in ("candidate", "legacy", "compact")},
    )
    peaks = {k: [] for k in series}
    for i in range(args.rounds):
        order = [("candidate", candidate), ("legacy", original)]
        if i % 2:
            order.reverse()
        for key, fn in [*order, ("compact", compact)]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            wall, event, value = measure(fn, args.calls)
            peaks[key].append(torch.cuda.max_memory_allocated() - pre)
            series[key].append(wall)
            events[key].append(event)
            del value
    stats = statistics(series["candidate"], series["legacy"])
    result = {
        "status": "pass" if stats["ratio_95ci"][1] <= 1.00 else "performance_target_unmet",
        "implementation": "pytorch" if args.generic else "triton",
        "legacy_revision": subprocess.check_output(
            ["git", "-C", str(args.legacy), "rev-parse", "HEAD"], text=True
        ).strip(),
        "legacy_version": nqscpp.__version__,
        "legacy_extension_sha256": hashlib.file_digest(
            Path(sys.modules["_nqscpp"].__file__).open("rb"), "sha256"
        ).hexdigest(),
        "rows_checked": len(x),
        "slots": slots,
        "case": case,
        "environment": environment(),
        "cold_wall_ms": {"candidate": cold_candidate, "legacy": cold_legacy},
        "wall_ms": series,
        "cuda_event_ms": events,
        "peak_increment_allocator_bytes": peaks,
        **stats,
    }
    publish(out / "timings.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
