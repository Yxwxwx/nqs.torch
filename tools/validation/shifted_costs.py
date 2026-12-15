"""Post-freeze cost tables. First passage is retrospective, never a stopping decision."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from _spectral import digest, load, save
from scipy.stats import beta


def interval(hits, n):
    if not n:
        return None
    return [
        float(beta.ppf(0.025, hits, n - hits + 1)) if hits else 0.0,
        float(beta.ppf(0.975, hits + 1, n - hits)) if hits < n else 1.0,
    ]


def quantiles(values):
    data = [x for x in values if x is not None]
    return np.percentile(data, [25, 50, 75]).tolist() if data else None


def gap_ok(target, ground):
    if not target.get("hit") or not ground.get("hit"):
        return False
    delta = target["delta_mEh"] - ground["delta_mEh"]
    if "mc_delta" in target:
        return (
            abs(delta) <= 1.6
            and abs(target["mc_delta"] - ground["delta_mEh"]) + target["radius"] <= 1.6
        )
    return abs(delta) <= 1.6


def record(row, ground, screening, table, limit):
    cold = row["setup_s"] + row["warmup_s"] + row["prepare_s"]
    joint = row["method"].startswith(("nes", "penalty"))
    needs_ground = table == "C" and not joint
    extra = ground["seconds"] if needs_ground else 0.0

    def success(point):
        if table in ("A", "G"):
            return point.get("hit", False)
        return gap_ok(point, point.get("own_ground", {}) if table == "C" and joint else ground)

    first = next((p for p in row["trajectory"] if success(p)), None)
    overhead = cold + extra
    active = row["seconds"] + extra
    # The full search replaces, rather than duplicates, the chosen prior.
    scan_extra = max(0.0, screening - row["prior_s"]) if row["prior_s"] else 0.0
    hit = success(row) and active + cold <= limit
    target = row.get("delta_mEh")
    base = row.get("own_ground", {}) if table == "C" and joint else ground
    g = base.get("delta_mEh") if table in ("B", "C") else None
    fields = (
        "case",
        "k",
        "method",
        "seed",
        "job",
        "params",
        "accepted_steps",
        "prior_s",
        "online_s",
        "cpu",
        "setup_s",
        "warmup_s",
        "prepare_s",
        "rejected",
        "probes",
        "probe_s",
        "inside",
        "margin_mEh",
        "nearest",
        "fidelity",
        "sigma_mEh",
        "resolved",
        "radius",
        "mc_delta",
        "error",
        "stop",
        "recovery_s",
        "failed_solve_s",
        "refinements",
    )
    return dict(
        **{key: row.get(key) for key in fields},
        table=table,
        hit=hit,
        delta_mEh=target,
        ground_delta_mEh=g,
        gap_delta_mEh=target - g if target is not None and g is not None else None,
        seconds=row["seconds"],
        ground_s=extra,
        warm_s=active,
        cold_s=active + cold,
        scan_s=active + cold + scan_extra,
        first_s=first["seconds"] + overhead if first else None,
        first_step=first["step"] if first else None,
    )


def summarize(rows, limit):
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    inside = [r for r in rows if r["inside"]]
    return dict(
        n=n,
        hits=hits,
        ci95=interval(hits, n),
        failures=sum(r["error"] is not None for r in rows),
        inside=len(inside),
        conditional_hits=sum(r["hit"] for r in inside),
        counts_by_deadline={
            str(t): sum(r["first_s"] is not None and r["first_s"] <= t for r in rows)
            for t in (1, 2, 5, 10, 30, 60, limit)
        },
        **{
            key: quantiles(r[key] for r in rows)
            for key in (
                "cold_s",
                "warm_s",
                "scan_s",
                "first_s",
                "delta_mEh",
                "gap_delta_mEh",
                "rejected",
                "probe_s",
            )
        },
    )


def paired(left, right, rng):
    # Pair by seed within one geometry and root, never pool different roots.
    right_by_seed = {r["seed"]: r for r in right}
    both = [(a, right_by_seed[a["seed"]]) for a in left if a["seed"] in right_by_seed]
    if not both:
        return None

    def bootstrap(values, stat):
        if not values:
            return None
        x = np.array(values)
        draws = rng.choice(x, (10000, len(x)))
        return dict(
            n=len(x),
            estimate=float(stat(x)),
            ci95=np.percentile(stat(draws, axis=1), [2.5, 97.5]).tolist(),
        )

    return dict(
        hit_difference=bootstrap([int(a["hit"]) - int(b["hit"]) for a, b in both], np.mean),
        cost_ratio_right_over_left=bootstrap(
            [b["cold_s"] / a["cold_s"] for a, b in both if a["hit"] and b["hit"]], np.median
        ),
        first_ratio_right_over_left=bootstrap(
            [b["first_s"] / a["first_s"] for a, b in both if a["hit"] and b["hit"]], np.median
        ),
    )


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def report(manifest, suite, output):
    config = json.loads(manifest.read_text())
    sha = digest(manifest)
    limit = config["budget_s"]
    output.mkdir(exist_ok=False, parents=True)
    groups = defaultdict(list)
    priors = []
    cases = {}
    costs = []
    for name in config["cases"]:
        folder = suite / name
        path = folder / "frozen.json"
        seal = json.loads(path.read_text())
        if seal["manifest"] != sha:
            raise ValueError("changed manifest")
        prop = load(manifest.parent / name / "proposed.json", seal["proposal"])
        rows = []
        for file in ("scored.json", "oracle-scored.json"):
            if file.startswith("oracle") and not (folder / file).exists():
                continue
            data = json.loads((folder / file).read_text())
            if data["seal"] != digest(path) or not data["complete"]:
                raise ValueError("wrong score provenance")
            rows.extend(data["scores"])
            if file == "scored.json":
                cases[name] = dict(
                    checks=data["checks"],
                    reference_s=data["ref_seconds"],
                    offline_s=data["offline_s"],
                    screen_s=prop["total_s"],
                    levels=data["levels"],
                )
                priors.extend(dict(case=name, **p) for p in data["priors"])
        ground = {(r["k"], r["seed"]): r for r in rows if r["method"] == "ground"}
        for r in rows:
            base = ground.get((r["k"], r["seed"]), {})
            tables = ("G",) if r["method"] == "ground" else ("A", "B", "C") if base else ("A",)
            for table in tables:
                data = record(r, base, prop["total_s"], table, limit)
                groups[name, r["k"], table, r["method"]].append(data)
                costs.append(data)
    write_csv(output / "trials.csv", costs)
    write_csv(output / "priors.csv", priors)
    rng = np.random.default_rng(519)
    results = {}
    comparisons = {}
    for key, rows in sorted(groups.items()):
        name, k, table, method = key
        label = f"{name}:{k}:{table}:{method}"
        results[label] = summarize(rows, limit)
        if method in ("rr", "bt", "extend_bt", "small_bt", "adaptive_bt"):
            for other in (
                "nes",
                "penalty",
                "nes_total",
                "penalty_total",
                "rr",
                "small",
                "extend_bt",
            ):
                group = groups.get((name, k, table, other))
                if group and other != method:
                    comparisons[f"{label}/{other}"] = paired(rows, group, rng)
    save(
        output / "summary.json", dict(manifest=sha, cases=cases, groups=results, paired=comparisons)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.manifest, args.suite, args.output)
