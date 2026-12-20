"""Summarize verified trajectories, then lock development choices or apply both gates."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rank(arms, cases):
    table = []
    for index, arm in enumerate(("ket_bounded", "ket_full", "predictor")):
        samples = [[r for r in arms if r["arm"] == arm and r["case"] == suite] for suite in cases]
        if any(len(g) != 2 for g in samples):
            raise ValueError("incomplete comparison")
        passes = [sum(x["qualified"] for x in batch) for batch in samples]
        medians = [
            median(
                x["ratio"] if x["coordinate"] == 1 and x["ratio"] is not None else float("inf")
                for x in batch
            )
            for batch in samples
        ]
        worst = max(medians)
        identified = sum(x["identified"] for g in samples for x in g)
        seconds = sum(x["seconds"] for g in samples for x in g)
        table.append(
            dict(
                arm=arm,
                passed=passes,
                worst_ratio=None if worst == float("inf") else worst,
                identified=identified,
                seconds=seconds,
                key=(-min(passes), -sum(passes), -identified, worst, seconds, index),
            )
        )
    selected = min(table, key=lambda x: x["key"])
    fallback = not any(any(x["passed"]) for x in table)
    for t in table:
        del t["key"]
    return dict(
        choice="ket_full" if fallback else selected["arm"], fallback=fallback, ranking=table
    )


def decision(rows, cases):
    result = {}
    for c in cases:
        group = [r for r in rows if r["case"] == c and r["arm"] == "primary"]
        if len(group) != 3:
            raise ValueError("unpaired holdout")
        result[c] = dict(
            qualified=sum(r["qualified"] for r in group),
            online=sum(r["online"] for r in group),
            physical=sum(r["passed"] for r in group),
            false_positive=sum(r["false_positive"] for r in group),
        )
    return dict(
        scientific_gate=all(
            x["qualified"] == 3 and not x["false_positive"] for x in result.values()
        ),
        cases=result,
    )


def collect(root, row):
    name = row["run_id"]
    folder = root / name
    s = root / "scores" / name / "summary.json"
    result = json.loads(s.read_text())
    last = result["last"]
    seal = json.loads((folder / "sealed.json").read_text())
    header = json.loads((folder / "header.json").read_text())
    if (
        result["case"] != row
        or seal["case"] != row
        or header["case"] != row
        or header["job"] != result["job"]
        or seal["last"]["theta"] != last["theta"]
        or not last["committed"]
    ):
        raise ValueError("nonmatching archive")
    total = result["costs"]
    counts = defaultdict(int)
    vectors = defaultdict(list)
    with (folder / "events.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            counts[e["event"]] += 1
            if e["event"] != "step":
                continue
            for k in (
                "unique_kets",
                "guard_kets",
                "guard_cache_bytes",
                "guard_iterations",
                "guard_extra_rows",
                "guard_calls",
                "guard_constraint",
                "guard_kkt_relative",
                "effective_rank",
                "skew",
                "primal_defect",
            ):
                if k in e.get("solve", {}):
                    vectors[k].append(e["solve"][k])
            for k in ("kets", "edges", "observations"):
                if k in e.get("design", {}):
                    vectors[k].append(e["design"][k])
            for k in ("seconds", "support", "tuples", "distinct", "tuple_fraction"):
                if k in e and e[k] is not None:
                    vectors[k].append(e[k])
            if e.get("outcome", "").startswith("confirmation_"):
                counts["veto"] += 1
    summary = {
        k: result[k]
        for k in (
            "job",
            "initial",
            "seconds",
            "build_seconds",
            "score_seconds",
            "judge_job",
            "card",
            "peak",
            "reserved",
            "reference_seconds",
            "path_seconds",
            "reason",
            "attempts",
            "accepted",
            "online",
            "qualified",
            "false_positive",
            "maintained",
        )
    }
    summary.update(
        run_id=name,
        parameters=header["parameters"],
        frozen=header["frozen"],
        dimension=header["dim"],
        uuid=header["uuid"],
        excess=seal["excess"],
        case=row["case"],
        arm=row["arm"],
        recipe=row["recipe"],
        pair=row["pair"],
        heads=row["heads"],
        first=result["first"],
        seal=digest(folder / "sealed.json"),
        judge=digest(s),
        coordinate=last["coordinate"],
        passed=last["passed"],
        failure=last["reason"],
        F=last.get("weakest"),
        ratio=last.get("ratio"),
        error_mEh=last.get("maximum_error_mEh"),
        residual=last.get("maximum_residual"),
        spin=last.get("maximum_spin"),
        identified=bool(
            last["coordinate"] == 1 and last.get("weakest", 0) >= 0.999 and last["valid_path"]
        ),
        rollbacks=counts["rollback"],
        veto=counts["veto"],
        segments=counts["segment_end"],
    )
    summary.update(
        {
            k: total.get(k)
            for k in (
                "centers",
                "h_actions",
                "hj_rows",
                "guard_jacobian_rows",
                "edges",
                "forward_rows",
                "discarded",
                "saving",
                "monitor",
                "prediction",
                "rollback_attempts_s",
                "rejected",
            )
        }
    )
    summary.update({f"stage_{k}": t for k, t in total.get("stages", {}).items()})
    for k, values in vectors.items():
        summary["median_" + k] = median(values)
        summary["max_" + k] = max(values)
    roots = [
        dict(run_id=name, coordinate=last["coordinate"], identity=summary["identified"], **r)
        for r in result["per_root"]
    ]
    return summary, roots


def write(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)


def analyze(root):
    lock = json.loads((root / "development_lock.json").read_text())
    matrix = root / "matrix_locked.csv"
    if digest(matrix) != lock["matrix_sha256"]:
        raise ValueError("invalid matrix")
    formal = bool(lock["choice"])
    role = "heldout" if formal else "dev"
    rows = []
    per_root = []
    starts = {}
    for row in csv.DictReader(matrix.open()):
        if row["role"] != role:
            continue
        info, energies = collect(root, row)
        rows.append(info)
        per_root.extend(energies)
        if (
            row["arm"] != "nes"
            and starts.setdefault(row["pair"], info["initial"]) != info["initial"]
        ):
            raise ValueError("unpaired initial weights")
    if len(rows) != (42 if formal else 30) or len(set(x["job"] for x in rows)) != len(rows):
        raise ValueError("incomplete or duplicate panel")
    write(root / "panel.csv", rows)
    write(root / "roots.csv", per_root)
    data: dict
    if formal:
        data = dict(single=decision(rows, ["HA", "HB"]), block=decision(rows, ["OA", "OB"]))
        where = root / "scientific_gate.json"
    else:
        data = dict(single=rank(rows, ["DI"]), block=rank(rows, ["D6", "D9"]))
        data["choice"] = {k: g["choice"] for k, g in data.items()}
        data["matrix_sha256"] = digest(matrix)
        data["panel_sha256"] = digest(root / "panel.csv")
        data["selector"] = digest(Path(__file__))
        data["runs"] = rows
        where = root.parent / "selection.json"
    where.write_text(json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n")
    print(where, data.get("choice", data))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
