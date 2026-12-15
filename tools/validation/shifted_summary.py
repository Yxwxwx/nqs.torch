"""Build the single-target, cached-ground, joint and paired tables after scoring.

Run with paths to the score directories followed by a new output directory.
Only the primary root needs a standalone ground run per (case, seed).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def write(path, rows):
    with path.open("x") as f:
        cols = dict.fromkeys(k for r in rows for k in r)
        writer = csv.DictWriter(f, fieldnames=list(cols))
        writer.writeheader()
        writer.writerows(rows)


def gap_test(r, ground):
    """Compare actual energy differences. Shared Ritz measures require paired JK."""
    if not r.get("levels") or not ground.get("levels"):
        return None
    f, g = r["F"], ground["F"]
    if not f["healthy"] or not g["healthy"]:
        return None
    if ground is r:
        radius = f["gap_radii"][-1]
    else:
        if ground["integrals"] != r["integrals"] or ground["seed"] != r["seed"]:
            raise ValueError("incompatible independent endpoints")
        radius = math.hypot(f["radii"][-1], g["radii"][0])
    k = r["k"]
    delta = f["energies"][-1] - g["energies"][0] - (r["truth"][k] - r["truth"][0])
    physical = (
        r["exact"]["energy"] - ground["levels"][0]["energy"] - (r["truth"][k] - r["truth"][0])
    )
    hit = (
        r["hit"]
        and ground["levels"][0]["qualified"]
        and abs(physical) <= 0.0016
        and abs(delta) + radius <= 0.0016
    )
    return dict(
        hit=hit, error_mEh=delta * 1000, radius_mEh=radius * 1000, physical_mEh=physical * 1000
    )


def endpoint(r, ground, cap):
    timing = r["total_s"]
    ev = r.get("exact", {})
    target = r["k"]
    e = r["truth"]
    hit = r["hit"]
    stopped = r["status"] == "stopped_candidate"
    wrong = bool(ev and ev["nearest"] not in ev["cluster"])
    nominal = r.get("window", {}).get("inside")
    if hit:
        failure = ""
    elif "F" not in r:
        failure = "prior_or_initialization"
    elif not r["F"]["healthy"] or r["status"] in {
        "invalid_measure",
        "unresolved",
        "solver_failure",
    }:
        failure = "statistical_or_numeric"
    elif timing > cap:
        failure = "time"
    elif wrong:
        failure = "identity"
    else:
        failure = "residual_or_precision"
    cost_prior = r.get("prior_seconds", 0.0)
    cost_fit = r.get("fit_s", 0.0)
    cost_final = r.get("final_s", 0.0)
    line: dict = dict(
        case=r["case"],
        k=target,
        arm=r["arm"],
        seed=r["seed"],
        job=r["job"],
        node=r.get("node"),
        status=r["status"],
        failure=failure,
        hit=hit,
        wrong=wrong,
        stopped=stopped,
        false_success=stopped and not hit,
        wrong_stop=stopped and wrong,
        window=nominal,
        margin_mEh=r.get("window", {}).get("margin_mEh"),
        lower_gap_mEh=(e[target] - e[target - 1]) * 1000,
        upper_gap_mEh=(e[target + 1] - e[target]) * 1000,
        params=r.get("params"),
        attempts=r.get("attempts"),
        accepted=r.get("accepted"),
        trials=r.get("shifts"),
        relocations=r.get("recovered"),
        trusted=r.get("plan", {}).get("trusted"),
        nearest=ev.get("nearest"),
        energy=ev.get("energy"),
        delta_mEh=ev.get("delta_mEh"),
        sigma_mEh=ev.get("sigma_mEh"),
        spin=ev.get("spin"),
        fidelity=ev.get("fidelity"),
        actual_s=timing,
        charged_s=timing if hit else cap,
        setup_s=r["setup"],
        prior_s=cost_prior,
        fit_s=cost_fit,
        optim_s=r["seconds"] - r["setup"] - cost_prior - cost_fit,
        F_s=cost_final,
        cpu_train_s=r["cpu"],
        peak_train_kib=r.get("peak_kb"),
        all_roots=r.get("joint", False),
    )
    if "F" in r:
        f = r["F"]
        line.update(
            F_energy=f["energies"][-1],
            F_radius=f["radii"][-1] if f["radii"] else None,
            F_healthy=f["healthy"],
            F_gram=f.get("min_gram"),
            F_rank=f.get("rank"),
        )
    for tag, other in [
        ("B", ground),
        ("C", r if r["arm"] in {"nes", "nes_total", "nes_fit", "prior", "enhanced"} else ground),
    ]:
        if other is None:
            continue
        cost = timing + (other["total_s"] if tag == "C" and other is not r else 0.0)
        gap = gap_test(r, other)
        line[tag] = bool(gap and gap["hit"] and cost <= cap)
        line[tag + "_s"] = cost
        if gap:
            for k, value in gap.items():
                if k != "hit":
                    line[tag + "_" + k] = value
    return line


def statistics(lines, cap):
    groups = defaultdict(dict)
    for r in lines:
        d = groups[r["case"], r["k"], r["arm"]]
        if r["seed"] in d:
            raise ValueError("duplicate pair")
        d[r["seed"]] = r
    result = []
    pairs = []
    for (case, k, arm), data in sorted(groups.items()):
        values = list(data.values())
        successful = [r["actual_s"] for r in values if r["hit"]]
        n = len(data)
        hits = len(successful)
        ci = binomtest(hits, n).proportion_ci(method="exact")
        q = np.quantile(successful, [0.25, 0.5, 0.75]) if hits else (None, None, None)

        def count(label):
            return sum(bool(r.get(label)) for r in values)

        window = count("window")
        row: dict = dict(
            case=case,
            k=k,
            arm=arm,
            n=n,
            hits=hits,
            lower=ci.low,
            upper=ci.high,
            stopped=count("stopped"),
            wrong=count("wrong"),
            wrong_stop=count("wrong_stop"),
            false_success=count("false_success"),
            B=count("B") if any("B" in r for r in values) else None,
            C=count("C") if any("C" in r for r in values) else None,
            all_roots=count("all_roots"),
            conditioned=sum(r["hit"] and r["window"] is True for r in values) if window else None,
            inside=window,
            actual_median=np.median([r["actual_s"] for r in values]),
            capped_mean=np.mean([r["charged_s"] for r in values]),
            p25=q[0],
            median=q[1],
            p75=q[2],
        )
        for limit in (1, 5, 10, 20, 30, 60, cap):
            row[f"hits_by_{limit:g}s"] = sum(t <= limit for t in successful)
        for label in (
            "prior_or_initialization",
            "statistical_or_numeric",
            "time",
            "identity",
            "residual_or_precision",
        ):
            row[label] = sum(r["failure"] == label for r in values)
        result.append(row)
        for other in ("D1", "D0_fit"):
            b = groups.get((case, k, other))
            if b is None or arm == other:
                continue
            if data.keys() != b.keys():
                raise ValueError("unmatched pairs")
            pos = sum(b[i]["hit"] and not data[i]["hit"] for i in data)
            neg = sum(data[i]["hit"] and not b[i]["hit"] for i in data)
            pairs.append(
                dict(
                    case=case,
                    k=k,
                    first=other,
                    second=arm,
                    both=hits - neg,
                    first_only=pos,
                    second_only=neg,
                    neither=n - hits - pos,
                    p_two_sided=binomtest(pos, pos + neg).pvalue if pos + neg else 1.0,
                )
            )
    return result, pairs


def summarize(paths, out, cap=120):
    records = []
    for path in paths:
        scores = json.loads((path / "scores.json").read_text())
        if len(scores) != len(json.loads((path / "seal.json").read_text())["runs"]):
            raise ValueError("incomplete set")
        records.extend(scores)
    ground = {(r["case"], r["seed"]): r for r in records if r["arm"] == "ground"}
    rows = [
        endpoint(r, ground.get((r["case"], r["seed"])), cap)
        for r in records
        if r["arm"] != "ground"
    ]
    summary, pairs = statistics([r for r in rows if r["arm"] not in {"prior", "enhanced"}], cap)
    # Repeated deterministic projections provide timings, not independent trials.
    priors = []
    groups = defaultdict(list)
    for r in rows:
        if r["arm"] in {"prior", "enhanced"}:
            groups[r["case"], r["k"], r["arm"]].append(r)
    for (case, k, arm), same in sorted(groups.items()):
        row: dict = dict(
            case=case,
            k=k,
            arm=arm,
            replications=len(same),
            seconds=np.median([r["actual_s"] for r in same]),
        )
        for label in (
            "window",
            "hit",
            "C",
            "all_roots",
            "status",
            "nearest",
            "delta_mEh",
            "margin_mEh",
            "fidelity",
            "sigma_mEh",
        ):
            vals = {r.get(label) for r in same}
            row[label] = vals.pop() if len(vals) == 1 else "inconsistent"
        priors.append(row)
    out.mkdir()
    write(out / "endpoints.csv", rows)
    write(out / "prior_geometry.csv", priors)
    write(out / "summary.csv", summary)
    write(out / "paired.csv", pairs)
    write(
        out / "ground.csv",
        [
            dict(
                case=r["case"],
                seed=r["seed"],
                hit=r["hit"],
                seconds=r["total_s"],
                status=r["status"],
                error_mEh=r.get("exact", {}).get("delta_mEh"),
            )
            for r in ground.values()
        ],
    )
    for row in summary:
        print(
            row["case"],
            row["k"],
            row["arm"],
            row["hits"],
            row["wrong_stop"],
            row["B"],
            row["C"],
            round(row["actual_median"], 3),
        )


if __name__ == "__main__":
    summarize([Path(p) for p in sys.argv[1:-1]], Path(sys.argv[-1]))
