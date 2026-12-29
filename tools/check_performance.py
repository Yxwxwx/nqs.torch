"""Compare synchronized VMC update windows from two matched benchmark records."""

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
    for key in ("peak_cpu_bytes", "peak_gpu_bytes", "peak_gpu_reserved_bytes"):
        if key != "peak_cpu_bytes" and record["runtime"]["device"] == "cpu" and record[key] is None:
            continue
        if type(record[key]) is not int or record[key] < 0:
            raise ValueError(f"invalid {key} in {path}")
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
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--min-speedup", type=float, required=True, help="baseline / candidate")
    args = parser.parse_args()
    if not math.isfinite(args.min_speedup) or args.min_speedup <= 0:
        parser.error("--min-speedup must be finite and positive")
    try:
        old, new = map(load, (args.baseline, args.candidate))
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
                parser.error(f"mismatched {key}")
        for key in (
            "torch",
            "cuda",
            "capability",
            "native_family",
            "native_status",
            "triton_available",
        ):
            if old["runtime"][key] != new["runtime"][key]:
                parser.error(f"mismatched runtime {key}")
        for label, record in (("baseline", old), ("candidate", new)):
            ms = 1e3 * median(record["window_seconds"]) / record["steps_per_window"]
            print(
                f"{label} {ms:.4f} ms/update  first={record['first_seconds']:.4f} s  "
                f"total={record['warmup_seconds'] + sum(record['window_seconds']):.4f} s  "
                f"peak_cpu_bytes={record['peak_cpu_bytes']}  peak_gpu_bytes={record['peak_gpu_bytes']}  reserved={record['peak_gpu_reserved_bytes']}"
            )
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    speedup = median(old["window_seconds"]) / median(new["window_seconds"])
    print(f"speedup={speedup:.6g}  required={args.min_speedup:g}")
    return 0 if speedup >= args.min_speedup else 1


if __name__ == "__main__":
    raise SystemExit(main())
