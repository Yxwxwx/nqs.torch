"""Combine independent Phase VI audits without conflating unfinished paths with endpoints."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from .ledger import emit, read, require, rows
from .seal import digest, verify


def costs(base, job):
    bill = base / "sai" / f"{job}-billing.json"
    if not bill.exists():
        return {}
    items = read(bill)["items"]
    require(items and all(str(z["slurm_job_id"]) == job for z in items), job)
    return dict(
        billing_sha=digest(bill),
        gross_cny=str(sum(Decimal(z["amounts"]["gross_amount"]) for z in items)),
    )


def summarize(specs, results, costs_by_id):
    groups = defaultdict(list)
    for key, spec in specs.items():
        groups[spec["pair"], spec["method"]].append(key)
    for (pair, method), ids in groups.items():
        group = [results[k] for k in ids if k in results]
        charges = [costs_by_id[r["id"]].get("gross_cny") for r in group]
        passed = [r for r in group if r["status"] == "verified"]
        yield dict(
            pair=pair,
            method=method,
            ids=" ".join(ids),
            planned=len(ids),
            audited=len(group),
            verified=len(passed),
            paired_success=len(passed) == len(ids) and any(r["transition_ok"] for r in passed),
            min_tau=min((r["tau"] for r in group), default=None),
            train_seconds=sum(r["train_seconds"] for r in group),
            slurm_seconds=sum(int(costs_by_id[r["id"]]["slurm_seconds"]) for r in group),
            settled=sum(v is not None for v in charges),
            gross_cny=str(sum(Decimal(v) for v in charges if v is not None))
            if any(charges)
            else None,
        )


def assemble(root, matrix, *, strict):
    specs = {z["id"]: z for z in rows(matrix)}
    results = {}
    costs_by_id = {}
    seals = {}
    jobs = {}
    spectra = []
    for label in ("r01", "controls01"):
        base = root / label
        file = base / "results.jsonl"
        if not file.is_file() and not strict:
            continue
        saved = read(base / "seals.json")
        cost = {z["id"]: z for z in rows(base / "cost.csv")}
        for line in file.read_text().splitlines():
            entry = json.loads(line)
            key, job = entry["id"], entry["job"]
            require(
                key not in results and job not in jobs and specs[key].items() <= entry.items(), key
            )
            require((entry["tier"] == "baseline") == (label == "controls01"), key)
            trace = base / entry["trace"]
            rec = saved[key]
            require(
                rec["job"] == job == cost[key]["job"] and entry["input_hash"] == rec["input"], key
            )
            require(
                trace.name == "segments.jsonl" and trace.parent == base / "sai" / job / "out", key
            )
            require(verify(trace.parent) == rec["training"] == entry["train_hash"], key)
            entry["trace"] = str(trace.relative_to(root))
            if "judge_file" in entry:
                path = base / entry["judge_file"]
                require(digest(path) == rec["judge"] == entry["judge_hash"], key)
                entry["judge_file"] = str(path.relative_to(root))
            if entry["status"] == "verified":
                require(
                    entry["independent_judge"] and entry["tau"] == 1.0 and entry["judge_file"], key
                )
            costs_by_id[key] = dict(cost[key], **costs(base, job))
            seals[key] = dict(rec, source=label)
            results[key] = entry
            jobs[job] = key
        spectra.extend(rows(base / "spectra.csv"))
    if strict:
        require(set(results) == set(specs), sorted(set(specs) - set(results)))
    ordered = [results[z] for z in sorted(results)]
    emit(root / "requests.csv", ordered)
    emit(root / "cost.csv", [costs_by_id[z] for z in sorted(results)])
    emit(root / "spectra.csv", spectra)
    emit(root / "seals.json", seals)
    emit(root / "groups.csv", list(summarize(specs, results, costs_by_id)))
    with (root / "jobs.tsv").open("w", newline="") as f:
        table = csv.writer(f, delimiter="\t")
        table.writerow(["job", "id", "submitted", "source", "bundle", "input_hash"])
        for key, item in sorted(seals.items()):
            table.writerow(
                [item["job"], key, item["submitted"], item["source"], item["bundle"], item["input"]]
            )
    emit(root / "results.jsonl", ordered)
    print(len(ordered), Counter((r["method"], r["status"]) for r in ordered))
    print(
        "Settled",
        sum("gross_cny" in z for z in costs_by_id.values()),
        "CNY",
        sum(Decimal(z.get("gross_cny", "0")) for z in costs_by_id.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("matrix", type=Path)
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    assemble(args.root, args.matrix, strict=args.strict)
