"""Compare synchronized VMC update windows from matched benchmark pairs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def load(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"invalid benchmark in {path}")
    for key in ("workload", "driver", "device_name"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"missing {key} in {path}")
    for key in ("warmup", "steps_per_window", "ranks", "threads", "parameters"):
        if type(record.get(key)) is not int or record[key] < 1:
            raise ValueError(f"invalid {key} in {path}")
    for key in ("start_iteration", "end_iteration", "retries", "precision_fallback_steps"):
        if type(record.get(key)) is not int or record[key] < 0:
            raise ValueError(f"invalid {key} in {path}")
    dtypes = record["dtypes"]
    if (
        not isinstance(dtypes, list)
        or not dtypes
        or not all(isinstance(t, str) and t for t in dtypes)
    ):
        raise ValueError(f"invalid dtypes in {path}")
    samples = record["samples"]
    if samples is not None and (type(samples) is not int or samples <= 0):
        raise ValueError(f"invalid sample count in {path}")
    runtime = record["runtime"]
    if not isinstance(runtime, dict) or not isinstance(runtime.get("device"), str):
        raise ValueError(f"invalid runtime in {path}")
    for key in ("peak_cpu_bytes", "peak_gpu_bytes", "peak_gpu_reserved_bytes"):
        if key != "peak_cpu_bytes" and record["runtime"]["device"] == "cpu" and record[key] is None:
            continue
        if type(record[key]) is not int or record[key] < 0:
            raise ValueError(f"invalid {key} in {path}")
    if runtime["device"] == "cpu":
        if record["peak_gpu_bytes"] is not None or record["peak_gpu_reserved_bytes"] is not None:
            raise ValueError(f"unexpected GPU peaks for CPU run in {path}")
    times = record["window_seconds"]
    if not isinstance(times, list) or not times:
        raise ValueError(f"missing measured windows in {path}")
    for value in (record["first_seconds"], record["warmup_seconds"], *times):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"expected positive finite times in {path}")
    count = record["warmup"] + record["steps_per_window"] * len(times)
    if (
        record["first_seconds"] > record["warmup_seconds"]
        or record["precision_fallback_steps"] > count
    ):
        raise ValueError(f"inconsistent warmup or fallback counts in {path}")
    if record["end_iteration"] - record["start_iteration"] != count:
        raise ValueError(f"incomplete updates in {path}")
    if not math.isfinite(record["warmup_seconds"] + sum(times)):
        raise ValueError(f"nonfinite total time in {path}")
    return record


def check_match(old, new):
    for key in (
        "workload",
        "driver",
        "device_name",
        "ranks",
        "threads",
        "parameters",
        "dtypes",
        "samples",
        "start_iteration",
        "end_iteration",
        "warmup",
        "steps_per_window",
        "retries",
        "precision_fallback_steps",
    ):
        if old[key] != new[key]:
            raise ValueError(f"mismatched {key}")
    a, b = old["runtime"], new["runtime"]
    if a["device"].partition(":")[0] != b["device"].partition(":")[0]:
        raise ValueError("mismatched runtime device")
    for key in (
        "torch",
        "cuda",
        "capability",
        "native_family",
        "native_status",
        "triton_available",
    ):
        if a[key] != b[key]:
            raise ValueError(f"mismatched runtime {key}")
    if a.get("triton") != b.get("triton"):
        raise ValueError("mismatched runtime triton")


def timing(label, record):
    hot = median(record["window_seconds"])
    total = record["warmup_seconds"] + sum(record["window_seconds"])
    ms = 1e3 * hot / record["steps_per_window"]
    print(
        f"{label} {ms:.4f} ms/update  first={record['first_seconds']:.4f} s  total={total:.4f} s  "
        f"peak_cpu_bytes={record['peak_cpu_bytes']}  peak_gpu_bytes={record['peak_gpu_bytes']}  "
        f"reserved={record['peak_gpu_reserved_bytes']}"
    )
    return hot, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--min-speedup", type=float, required=True, help="baseline / candidate")
    parser.add_argument("--min-total-speedup", type=float, help="include first step and warmup")
    parser.add_argument(
        "--repeat",
        metavar=("BASELINE", "CANDIDATE"),
        type=Path,
        nargs=2,
        action="append",
        default=[],
        help="additional pair for the same workload",
    )
    args = parser.parse_args()
    for threshold in (args.min_speedup, args.min_total_speedup):
        if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
            parser.error("speed thresholds must be finite and positive")
    hot, total = [], []
    reference = None
    try:
        for i, (a, b) in enumerate([(args.baseline, args.candidate), *args.repeat], 1):
            old, new = load(a), load(b)
            if reference is not None:
                check_match(reference, old)
            else:
                reference = old
            check_match(old, new)
            print(f"pair={i}")
            ah, at = timing("baseline", old)
            bh, bt = timing("candidate", new)
            hot.append(ah / bh)
            total.append(at / bt)
            print(f"hot={hot[-1]:.6g}  total={total[-1]:.6g}")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    speedup, overall = median(hot), median(total)
    print(f"speedup={speedup:.6g}  required={args.min_speedup:g}  total_speedup={overall:.6g}")
    if args.min_total_speedup is not None and overall < args.min_total_speedup:
        print(f"total speedup below {args.min_total_speedup:g}")
        return 1
    return 0 if speedup >= args.min_speedup else 1


if __name__ == "__main__":
    raise SystemExit(main())
