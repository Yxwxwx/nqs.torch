"""Confirm real Slurm execution, direct control costs and independent endpoint tests."""

import argparse
import csv
import json
import math
import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from .ledger import archive, emit, read, require, rows
from .seal import digest, verify


def direct(folder, manifest, spec, index, account):
    job = account[0]
    key = spec["id"]
    info = read(manifest)
    rec = read(folder / "receipt.json")
    cfg = read(folder / "config.json")
    summary = read(folder / "summary.json")
    require(info.items() >= spec.items() and info["config"] == cfg, key)
    require(info["source_hash"] == digest(manifest.parent / "source.tar.gz"), key)
    require(
        rec["input_hash"] == index[key] == digest(manifest) and rec["train_hash"] == verify(folder),
        key,
    )
    require(
        rec["id"] == key and rec["job"] == summary["job"] == job and rec["reference_guard"] is True,
        key,
    )
    require(all(rec[k] == info[k] for k in ("stack", "revision", "cards", "gpu")), key)
    require(
        account[1] == "ic-" + key
        and account[4:6] == ["COMPLETED", "0:0"]
        and "gres/gpu=1" in account[11].split(","),
        key,
    )
    steps = [json.loads(line) for line in (folder / "segments.jsonl").read_text().splitlines()]
    k = {"minus0to16": 17, "plus0to18": 19, "plus0to12": 13}.get(spec["target"], 1)
    require(summary["states"] == k and summary["parameters"] == k * cfg["capacity"], key)
    n = summary["steps"]
    stride = 2 if spec["family"] == "ppp" else 1
    require(
        len(steps) == n + int(summary["reason"] == "numerical_failure") and n <= cfg["steps"], key
    )
    if n != cfg["steps"]:
        require(summary["reason"] in ("time_limit", "numerical_failure"), key)
    elapsed = 0.0
    for i, event in enumerate(steps):
        require(
            event["step"] == i + 1
            and event["cursor"] == i * stride
            and event["accepted"] == (i < n),
            key,
        )
        if i == n:
            require(bool(event["error"]), key)
            continue
        require(
            event["next_cursor"] == (i + 1) * stride
            and elapsed < event["seconds"] <= summary["wall"],
            key,
        )
        require(
            0 <= event["sr_residual"] < 1.0e-8 and 0 < event["min_eig"] <= event["max_eig"], key
        )
        require(
            len(event["roots_before"]) == k and all(map(math.isfinite, event["roots_before"])), key
        )
        elapsed = event["seconds"]
    require(summary["tau"] == 1 and 0 < summary["wall"] <= rec["process_seconds"], key)
    ok = summary["wall"] <= float(spec["budget_seconds"])
    failed = summary["reason"] == "numerical_failure"
    row = dict(
        spec,
        status="failed" if failed else ("candidate" if ok else "timeout"),
        job=job,
        reason=summary["reason"],
        device=rec["gpu"],
        cards=rec["cards"],
        revision=rec["revision"],
        input_hash=rec["input_hash"],
        train_hash=rec["train_hash"],
        trace=f"sai/{job}/out/segments.jsonl",
        tau=1.0,
        train_seconds=summary["wall"],
        mode=info["mode"],
        enumerated=False,
        one_state=k == 1,
        states=k,
        steps=n,
        neural_realized=n > 0,
        sealed=True,
        within_budget=ok,
        independent_judge=False,
        identity=False,
        stats_ok=False,
        physical_ok=False,
        transition_ok=False,
    )
    if not ok:
        row["overrun_reason"] = "completed final SR unit and serialized final state"
    cost = dict(
        id=key,
        job=job,
        node=account[3],
        device=rec["gpu"],
        cards=1,
        uuid=rec["uuid"],
        train_seconds=summary["wall"],
        initial_seconds=summary["initial_seconds"],
        process_seconds=rec["process_seconds"],
        slurm_seconds=account[9],
        allocated=rec["max_allocated"],
        reserved=rec["max_reserved"],
        steps=n,
        parameters=summary["parameters"],
        states=k,
    )
    return row, cost


def physical(base, folder, results, group):
    file = folder / "judge.json"
    report = read(file)
    out = []
    ground = report["scores"][0]
    for key in group:
        row = results[key]
        target = row["target"]
        items = [z for z in report["scores"] if z["target"] == target]
        require([z["k"] for z in items] == list(range(row["states"])), key)
        good = []
        designated = {"plus0": [0], "minus0to16": [16], "plus0to18": [0, 6, 9, 18]}[target]
        for z in items:
            require(
                z["seal"] == row["train_hash"]
                and z["job"] == row["job"]
                and z["seed"] == int(row["seed"])
                and z["steps"] == row["steps"],
                key,
            )
            gap = z["E_eV"] - ground["E_eV"]
            delta = 1000.0 * (gap - (z["ED_eV"] - ground["ED_eV"]))
            require(
                math.isclose(delta, z["gap_error_meV"], abs_tol=1.0e-10)
                and math.isclose(gap, z["gap_eV"], abs_tol=1.0e-12),
                key,
            )
            identity = z["F"] >= 0.999 and z["dominant"] == z["k"]
            physical_ok = identity and z["rho_meV"] <= (0.05 if row["family"] == "bedt" else 0.10)
            if row["family"] == "pyra":
                physical_ok &= abs(z["S2"] - z["ref_S2"]) <= 1.0e-4
            transition = (
                abs(delta) <= 0.01 and abs(z["strength"] - z["reference_strength"]) <= 1.0e-4
            )
            good.append((identity, physical_ok, transition))
            out.append(
                dict(
                    id=key,
                    **z,
                    identity=identity,
                    physical_ok=physical_ok,
                    transition_ok=transition,
                )
            )
        row.update(
            judge_file=str(file.relative_to(base)),
            judge_hash=digest(file),
            independent_judge=True,
            judge_job=report["job"],
            evaluation="exact_sum",
            stats_ok=True,
            identity=all(good[i][0] for i in designated),
            physical_ok=all(good[i][1] for i in designated),
            additional_roots=sum(all(test) for j, test in enumerate(good) if j not in designated),
        )
        passed = all(all(good[i]) for i in designated)
        if target == "minus0to16":
            passed &= results[group[0]]["status"] == "verified"
        row["transition_ok"] = bool(passed and target != "plus0")
        if row["status"] == "candidate":
            row.update(
                status="verified" if passed else "unresolved",
                reason="exact_control_pass" if passed else "independent_endpoint_gate",
            )
    return out


def sampled(base, folder, row):
    evaluation = folder / "evaluation"
    key = row["id"]
    meta = read(evaluation / "measurement.json")
    design = read(evaluation / "design.json")
    raw = evaluation / "panels.jsonl"
    with tarfile.open(base / "sai" / ("result-" + row["job"] + ".tgz")) as tar:
        for f in (raw, evaluation / "measurement.json", evaluation / "design.json"):
            entry = tar.extractfile("out/evaluation/" + f.name)
            require(entry and entry.read() == f.read_bytes(), key)
    require(
        meta.items() >= design.items()
        and meta["id"] == key
        and meta["seal"] == row["train_hash"]
        and meta["job"] == row["job"]
        and not meta["pilot_only"],
        key,
    )
    data = [json.loads(s) for s in raw.read_text().splitlines()]
    require(len(data) == 68 and meta["seed"] == 710000000 + 100000 * int(key[2:]), key)
    size = 8192
    ess = mean(min(z["min_ess"]) for z in data[:4])
    while size < 131072 and ess * size / 8192 < 256:
        size *= 2
    require(meta["size"] == size, key)
    k = row["states"]
    stats = True
    scores = []
    crit = float(t.ppf(1 - 0.05 / (2 * 2 * max(2, k) * 12), 31))
    for offset, n, batch in [
        (16, 8192, data[:4]),
        (64, size, data[4:36]),
        (192, 2 * size, data[36:]),
    ]:
        require(
            all(
                z["seed"] == meta["seed"] + offset + 3 * i
                and z["count"] == n
                and len(z["energy"]) == k
                for i, z in enumerate(batch)
            ),
            key,
        )
        if offset == 16:
            continue
        for i in range(k):
            energies = [x["energy"][i] for x in batch]
            squares = [x["rho2"][i] for x in batch]
            es = min(z["min_ess"][i] for z in batch)
            peak = max(z["max_mass"][i] for z in batch)
            se = stdev(energies) / math.sqrt(len(batch))
            sr = stdev(squares) / math.sqrt(len(batch))
            reliable = es >= 32 and peak <= 0.1 and not any(z["zero_mass"][i] for z in batch)
            stats &= reliable
            scores.append(
                dict(
                    id=key,
                    job=row["job"],
                    seed=row["seed"],
                    target=row["target"],
                    k=i,
                    panel_count=n,
                    E_eV=mean(energies),
                    energy_se=se,
                    rho_meV=1000 * math.sqrt(mean(squares)),
                    rho_upper_meV=1000 * math.sqrt(mean(squares) + crit * sr),
                    rho2_se=sr,
                    min_ess=es,
                    max_mass=peak,
                    stable_panel=reliable,
                    node_rho2=mean(z["node_rho2"][i] for z in batch),
                )
            )
    for a, b in zip(scores[:k], scores[k:], strict=True):
        stats &= abs(a["E_eV"] - b["E_eV"]) <= crit * (a["energy_se"] + b["energy_se"])
        stats &= abs(a["rho_meV"] ** 2 - b["rho_meV"] ** 2) <= 1.0e6 * crit * (
            a["rho2_se"] + b["rho2_se"]
        )
    row.update(
        independent_judge=True,
        judge_job=meta["job"],
        judge_file=str(raw.relative_to(base)),
        judge_hash=digest(raw),
        evaluation="joint_physical",
        stats_ok=bool(stats),
        evaluation_seconds=meta["seconds"],
    )
    if row["status"] == "candidate":
        limit = 4 if row["family"] == "ppp" else 0.10
        if not stats:
            row.update(status="unresolved", reason="stat_unresolved")
        elif any(z["rho_upper_meV"] > limit for z in scores if z["k"] in (0, k - 1)):
            row.update(status="unresolved", reason="residual_unresolved")
        else:
            row.update(status="reference_limited", reason="no_independent_identity_bound")
    return scores


def audit(base, inputs, matrix):
    index = read(inputs / "index.json")
    specs = {z["id"]: z for z in rows(matrix)}
    sai = base / "sai"
    with (sai / "sacct.psv").open() as f:
        accounts = {a[0]: a for a in csv.reader(f, delimiter="|") if a}
    results = {}
    costs = []
    spectra = []
    seals = {}
    for job, key, stamp, bundle, h in csv.reader(
        (sai / "jobs.tsv").read_text().splitlines(), delimiter="\t"
    ):
        if key not in index or not (sai / f"{job}.sha").is_file():
            continue
        manifest = inputs / (key + ".json")
        require(
            key not in results
            and h == index[key]
            and read(manifest)["matrix_hash"] == digest(matrix),
            key,
        )
        folder = sai / job / "out"
        checks = archive(sai, job, folder)
        row, cost = direct(folder, manifest, specs[key], index, accounts[job])
        if int(row["size"]) >= 8:
            spectra.extend(sampled(base, folder, row))
        results[key] = row
        costs.append(cost)
        seals[key] = dict(
            job=job,
            submitted=stamp,
            training=row["train_hash"],
            input=h,
            bundle=bundle,
            files=checks,
        )
    for f in sorted((base / "judges").glob("VI*/judge.json")):
        pair = specs[f.parent.name]["pair"]
        group = sorted(k for k in index if specs[k]["pair"] == pair)
        if set(group) <= results.keys():
            spectra.extend(physical(base, f.parent, results, group))
    for key, row in results.items():
        if "judge_hash" in row:
            seals[key]["judge"] = row["judge_hash"]
    ordered = [results[z] for z in sorted(results)]
    emit(base / "cost.csv", costs)
    emit(base / "spectra.csv", spectra)
    emit(base / "requests.csv", ordered)
    emit(base / "results.jsonl", ordered)
    emit(base / "seals.json", seals)
    print(len(ordered), Counter(z["status"] for z in ordered))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("matrix", type=Path)
    args = p.parse_args()
    audit(args.base, args.inputs, args.matrix)
