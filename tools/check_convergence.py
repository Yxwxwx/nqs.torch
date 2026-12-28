"""Check for a plateau in a single nqs.torch training log."""

import argparse
import json
import math
from collections import deque
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--metric", default="energy_real", help="scalar JSONL field")
    parser.add_argument(
        "--window", type=int, default=20, help="number of recent logged observations"
    )
    parser.add_argument("--atol", type=float, required=True, help="maximum peak-to-peak variation")
    args = parser.parse_args()
    if args.window < 2 or not math.isfinite(args.atol) or args.atol < 0:
        parser.error("require window >= 2 and finite atol >= 0")

    previous = -1
    try:
        recent = deque(maxlen=args.window)
        with args.log.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("type") not in ("provenance", "step"):
                    parser.error(f"line {number} is not a training log record")
                if row["type"] == "provenance":
                    continue
                step = row.get("step")
                value = row.get(args.metric)
                if type(step) is not int or step <= previous:
                    parser.error(f"line {number} requires a strictly increasing step")
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    parser.error(f"line {number} requires a finite scalar {args.metric}")
                recent.append(value)
                previous = step
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))

    if len(recent) < args.window:
        print(f"insufficient data ({len(recent)}/{args.window})")
        return 1
    span = max(recent) - min(recent)
    stable = span <= args.atol
    status = "plateau" if stable else "not stable"
    print(f"{status}  step={previous}  {args.metric} range={span:.8g}  atol={args.atol:g}")
    return 0 if stable else 1


if __name__ == "__main__":
    raise SystemExit(main())
