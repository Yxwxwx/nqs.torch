"""Apply the predeclared B3 ordering using development endpoints only."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rank(summaries, methods):
    def quality(name):
        by_suite = {}
        identities = 0
        times = []
        for entry in summaries:
            case = entry["case"]
            if case["method"] != name:
                continue
            stage = case["suite"].replace("DB", "D")
            last = entry["last"]
            final = last["coordinate"] == 1
            identities += int(final and last.get("weakest", 0) >= 0.999 and last["valid_path"])
            ratio = last.get("ratio") if final else None
            by_suite.setdefault(stage, []).append(
                (case["seed"], int(last["passed"]), math.inf if ratio is None else ratio)
            )
            times.append(entry["seconds"] if final else math.inf)
        single = name.startswith("single")
        if set(by_suite) != ({"DI"} if single else {"D6", "D9"}):
            raise RuntimeError(f"incomplete development scores for {name}")
        for records in by_suite.values():
            if sorted(s for s, _, _ in records) != ["1801", "1802"]:
                raise RuntimeError(f"unpaired development seeds for {name}")
        passes = [sum(x for _, x, _ in values) for values in by_suite.values()]
        worst = max(median(x for _, _, x in values) for values in by_suite.values())
        return (-min(passes), -sum(passes), -identities, worst, sum(times))

    ordered = sorted(methods, key=quality)
    values = {}
    for name in ordered:
        low, total, reached, ratio, cost = quality(name)
        values[name] = dict(
            worst_count=-low,
            total=-total,
            identified=-reached,
            worst_median_ratio=ratio if math.isfinite(ratio) else "inf",
            arrival_cost=cost if math.isfinite(cost) else "inf",
            synchronized_seconds=sum(
                x["seconds"] for x in summaries if x["case"]["method"] == name
            ),
        )
    return ordered[0], values


def run(root, matrix, original):
    rows = [r for r in csv.DictReader(matrix.open()) if r["role"] == "dev"]
    if original:
        rows = rows[:20]
    assert len(rows) == (20 if original else 28)
    evidence = {}
    summaries = []
    for row in rows:
        name = row["run_id"]
        score = root / "scores" / name / "summary.json"
        seal = root / name / "sealed.json"
        entry = json.loads(score.read_text())
        record = json.loads(seal.read_text())
        if (
            entry["case"] != row
            or record["case"] != row
            or record["smoke"]
            or record["matrix_sha256"] != digest(matrix)
        ):
            raise ValueError(f"inconsistent input for {name}")
        if record["last"]["theta"] != entry["last"]["theta"]:
            raise ValueError("endpoint mismatch")
        summaries.append(entry)
        evidence[name] = dict(
            summary=digest(score),
            seal=digest(seal),
            method=row["method"],
            passed=entry["last"]["passed"],
            reason=entry["last"]["reason"],
            seconds=entry["seconds"],
            weakest=entry["last"].get("weakest"),
            ratio=entry["last"].get("ratio"),
            coordinate=entry["last"]["coordinate"],
        )
    old, results = rank(summaries, ("S", "L", "F", "I"))
    output: dict = dict(
        old=old,
        rankings=dict(original=results),
        evidence=evidence,
        matrix_sha256=digest(matrix),
        job=os.environ["SLURM_JOB_ID"],
    )
    if original:
        destination = root / "old_lock.json"
    else:
        prior = json.loads((root / "old_lock.json").read_text())
        if old != prior["old"] or any(evidence[k] != v for k, v in prior["evidence"].items()):
            raise ValueError("old lock changed")
        single, a = rank(summaries, ("single_base", "single_controlled"))
        block, b = rank(summaries, (old, "block_controlled"))
        output.update(single=single, block="ipi_locked" if block == old else block)
        output["rankings"].update(single=a, block=b)
        destination = root / "choice.json"
    with destination.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(destination, old, output.get("single"), output.get("block"), output["rankings"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--old", action="store_true")
    run(
        Path(os.environ["IPI_RUN"]),
        Path(os.environ["IPI_INPUT"]) / "matrix.csv",
        p.parse_args().old,
    )
