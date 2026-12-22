"""Check sealed Slurm artifacts and independently reapply the Phase VI gates."""

import argparse
import csv
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

from .seal import digest, verify


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(file, **kw):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream, **kw))


def read(file):
    return json.loads(file.read_bytes())


def emit(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", newline="") as stream:
        if path.suffix == ".jsonl":
            for item in data:
                print(json.dumps(item, allow_nan=False), file=stream)
        elif path.suffix == ".csv":
            w = csv.DictWriter(
                stream, fieldnames=list(dict.fromkeys(k for row in data for k in row))
            )
            w.writeheader()
            w.writerows(data)
        else:
            json.dump(data, stream, indent=2, allow_nan=False)
    tmp.replace(path)


def archive(sai, job, folder):
    expected = {job + ".out", job + ".err", f"result-{job}.tgz"}
    checks = {
        name: h
        for h, name in (line.split() for line in (sai / f"{job}.sha").read_text().splitlines())
    }
    require(
        set(checks) == expected and all(digest(sai / name) == h for name, h in checks.items()), job
    )
    with tarfile.open(sai / f"result-{job}.tgz") as bundle:
        for f in ("receipt.json", "seal.json"):
            raw = bundle.extractfile("out/" + f)
            require(raw and raw.read() == (folder / f).read_bytes(), job)
    return checks


def trajectory(folder, config, summary):
    coord = 0.0
    step = 1 / 32
    cursor = None
    times = [0.0]
    segments = []
    directions = []
    tol = {"ppp": 0.004, "pyra": 0.0001, "bedt": 0.00005}[config["family"]]
    for i, line in enumerate((folder / "segments.jsonl").read_text().splitlines(), 1):
        item = json.loads(line)
        end = min(1.0, coord + step)
        require(
            i == item["attempt"]
            and coord == item["start"]
            and end == item["end"]
            and (cursor is None or item["cursor"] == cursor)
            and i <= 180,
            str(folder),
        )
        cursor = item["next_cursor"]
        stages = []
        for event in item["events"]:
            if event.get("it") == 0:
                stages.append([])
            stages[-1].append(event)
            require(
                len(stages[-1]) <= 12 and event["it"] == len(stages[-1]) - 1, "iteration mismatch"
            )
            record = {k: v for k, v in event.items() if not isinstance(v, (dict, list))}
            for label in ("screen", "approval"):
                record.update({label + "_" + k: v for k, v in event.get(label, {}).items()})
            record.update(attempt=i, stage=len(stages), m=len(event.get("directions", [])))
            directions.append(record)
        if item["accepted"]:
            mid = (coord + end) / 2
            require(
                item["distance"] <= 0.01 and item["overlap"] >= 0.9 and len(stages) == 3,
                "invalid step",
            )
            for seq, tau in zip(stages, (end, mid, end), strict=True):
                require(all(x["tau"] == tau and x["fit"] <= 0.1 for x in seq), "invalid retraction")
                last = seq[-1]
                require(last["overlap"] >= 0.9, "invalid overlap")
                for key in ("screen", "approval"):
                    z = last[key]
                    require(
                        0 <= z["rho"] <= z["upper"] <= tol
                        and z["norm_ess"] >= 32
                        and (z["residual_ess"] >= 32 or z["upper"] < 1.0e-11),
                        "invalid approval",
                    )
            times.extend((mid, end))
            coord = end
            step = min(0.125, 2 * step)
        else:
            require("params" not in item and bool(item["reason"]), "rejected state")
            step /= 2
        segments.append({k: v for k, v in item.items() if not isinstance(v, list)})
    require(
        summary["tau"] == coord
        and len(segments) == summary["attempts"]
        and len(times) == 1 + 2 * summary["accepted"],
        "inconsistent trace",
    )
    return times, segments, directions


def record(base, inputs, spec, job, index, account):
    key = spec["id"]
    sai = base / "sai"
    folder = sai / job / "out"
    manifest = inputs / (key + ".json")
    info = read(manifest)
    rec = read(folder / "receipt.json")
    config = read(folder / "config.json")
    summary = read(folder / "summary.json")
    require(
        info.items() >= spec.items()
        and config == info["config"]
        and info["source_hash"] == digest(inputs / "source.tar.gz"),
        key,
    )
    require(
        rec["input_hash"] == index[key] == digest(manifest) and rec["train_hash"] == verify(folder),
        key,
    )
    require(
        rec["id"] == key and rec["job"] == job == summary["job"] and rec["reference_guard"] is True,
        key,
    )
    require(all(rec[k] == info[k] for k in ("stack", "revision", "gpu", "cards")), key)
    require(
        account[1] == "ir-" + key
        and account[4:6] == ["COMPLETED", "0:0"]
        and "gres/gpu=1" in account[11].split(","),
        key,
    )
    checks = archive(sai, job, folder)
    times, segments, directions = trajectory(folder, config, summary)
    seconds = summary["wall"]
    require(0 < seconds <= rec["process_seconds"] and math.isfinite(seconds), key)
    budget = seconds <= float(spec["budget_seconds"])
    tau = times[-1]
    status = "candidate" if tau == 1 else "failed"
    if not budget or summary["reason"] == "timeout":
        status = "timeout"
    row = dict(
        spec,
        status=status,
        reason=summary["reason"],
        job=job,
        device=rec["gpu"],
        cards=rec["cards"],
        revision=rec["revision"],
        input_hash=index[key],
        train_hash=rec["train_hash"],
        trace=str((folder / "segments.jsonl").relative_to(base)),
        tau=tau,
        train_seconds=seconds,
        mode=info["mode"],
        enumerated=False,
        one_state=True,
        neural_realized=len(times) > 1,
        sealed=True,
        within_budget=budget,
        independent_judge=False,
        identity=False,
        stats_ok=False,
        physical_ok=False,
        transition_ok=False,
    )
    if not budget:
        row["overrun_reason"] = "Controller returned after completing the current work unit"
    cost = dict(
        id=key,
        job=job,
        device=rec["gpu"],
        cards=rec["cards"],
        uuid=rec["uuid"],
        node=account[3],
        train_seconds=seconds,
        process_seconds=rec["process_seconds"],
        slurm_seconds=account[9],
        allocated=rec["max_allocated"],
        reserved=rec["max_reserved"],
        segments=len(segments),
        accepted=summary["accepted"],
        corrections=len(directions),
    )
    return row, cost, times, segments, directions, checks


def exact(base, file, group, results, times):
    report = read(file)
    scores = report["scores"]
    scores = scores if isinstance(scores, list) else list(scores.values())
    table = rows(file.parent / "path.csv")
    pending = {}
    for result in scores:
        key = group[result["target"]]
        row = results[key]
        require(
            result["seal"] == row["train_hash"]
            and result["job"] == row["job"]
            and int(row["seed"]) == result["seed"]
            and result["tau"] == row["tau"],
            key,
        )
        path = [z for z in table if z["target"] == row["target"]]
        require([float(z["tau"]) for z in path] == times[key], key)
        family = row["family"]
        k = (
            int(row["target"] == "opt1")
            if family == "ppp"
            else int(row["target"].replace("gs", "0"))
        )
        ident = all(int(z["dominant"]) == int(z["k"]) == k and float(z["F"]) > 0.5 for z in path)
        maximum = max(float(z["rho_meV"]) for z in path)
        if family == "ppp":
            ident &= all(
                float(z["separation_meV"]) > 1.0e-5
                and max(abs(float(z[a])) for a in ("S2", "inversion", "ph_error", "norm_error"))
                <= 1.0e-8
                for z in path
            )
        require(math.isclose(maximum, result["maxrho"], abs_tol=1.0e-12), key)
        physical = (
            ident
            and row["tau"] == 1
            and result["dominant"] == k
            and result["F"] >= 0.999
            and max(maximum, result["rho_meV"]) <= {"bedt": 0.05, "ppp": 4, "pyra": 0.1}[family]
        )
        if physical and family == "ppp":
            physical = abs(result["delta_meV"]) <= 0.05
        if physical and family == "pyra":
            physical = abs(result["S2"] - result["ref_S2"]) <= 1.0e-4
        if physical and family != "ppp":
            physical = "strength" in result
        if physical and family != "ppp":
            physical = abs(result["strength"] - result["reference_strength"]) <= 1.0e-4
        row.update(
            judge_file=str(file.relative_to(base)),
            judge_hash=digest(file),
            path_hash=digest(file.parent / "path.csv"),
            independent_judge=True,
            judge_job=report["job"],
            identity=bool(ident and row["tau"] == 1 and result["F"] >= 0.999),
            path_identity=bool(ident),
            physical_ok=bool(physical),
            stats_ok=True,
            evaluation="exact_sum",
        )
        pending[key] = result
    require(set(pending) == set(group.values()), "missing evaluated target")
    ground = group.get("gs", group.get("0"))
    for key, r in pending.items():
        row = results[key]
        if row["status"] != "candidate":
            continue
        ok = (
            row["physical_ok"]
            and results[ground]["physical_ok"]
            and results[ground]["within_budget"]
        )
        if ok and key != ground:
            g = pending[ground]
            gap = r["E_eV"] - g["E_eV"]
            require(math.isclose(gap, r["gap_eV"], abs_tol=1.0e-11), key)
            if row["family"] == "ppp":
                ok = abs(r["strength"] - r["reference_strength"]) <= 0.001 and (
                    row["target"] != "opt0" or round(gap, 4) == 4.6083
                )
            else:
                ok = abs(1.0e3 * (gap - (r["ED_eV"] - g["ED_eV"]))) <= 0.01
            row["transition_ok"] = ok
        row.update(
            status="verified" if ok else "unresolved",
            reason="exact_sum_pass" if ok else "physical_or_pair_check",
        )
    return [dict(id=k, **v) for k, v in pending.items()]


def pilot(base, file, row):
    report = read(file)
    key = row["id"]
    raw = file.parent / "panels.jsonl"
    panels = [json.loads(s) for s in raw.read_text().splitlines()]
    require(
        report["train_hash"] == row["train_hash"]
        and report["source_job"] == row["job"]
        and report["id"] == key
        and report["tau"] == row["tau"],
        key,
    )
    require(report["mode"] == "pilot" and len(panels) == 4, key)
    require(
        all(
            z["count"] == 8192 and z["seed"] == report["seed"] + i * 3 for i, z in enumerate(panels)
        ),
        key,
    )
    rho = 1.0e3 * math.sqrt(sum(z["rho2"] for z in panels) / 4)
    energy = sum(z["energy"] for z in panels) / 4
    require(
        math.isclose(rho, report["pilot_rho_meV"])
        and math.isclose(energy, report["pilot_mean_energy"]),
        key,
    )
    # No pilot can certify an endpoint. Keep the incomplete status even when
    # conditional residual estimates are below the requested endpoint tolerance.
    row.update(
        judge_file=str(file.relative_to(base)),
        judge_hash=digest(file),
        path_hash=digest(raw),
        independent_judge=True,
        judge_job=report["job"],
        evaluation="iid_pilot_only",
    )
    return dict(
        id=key,
        target=row["target"],
        seed=row["seed"],
        tau=row["tau"],
        job=row["job"],
        seal=row["train_hash"],
        pilot_rho_meV=rho,
        pilot_E_eV=energy,
        pilot_min_ess=min(min(z["norm_ess"], z["residual_ess"]) for z in panels),
        pilot_max_weight=max(max(z["max_norm"], z["max_residual"]) for z in panels),
    )


def audit(base, inputs, matrix):
    specs = {r["id"]: r for r in rows(matrix)}
    index = read(inputs / "index.json")
    sai = base / "sai"
    with (sai / "sacct.psv").open() as f:
        accounts = {a[0]: a for a in csv.reader(f, delimiter="|") if a}
    results = {}
    costs = []
    times = {}
    all_segments = []
    all_directions = []
    seals = {}
    scores = []
    with (sai / "jobs.tsv").open() as f:
        for job, key, stamp, bundle, h in csv.reader(f, delimiter="\t"):
            if key not in index or not (sai / f"{job}.sha").exists():
                continue
            require(key not in results and index[key] == h and job in accounts, key)
            require(read(inputs / (key + ".json"))["matrix_hash"] == digest(matrix), key)
            row, cost, path, segments, dirs, checks = record(
                base, inputs, specs[key], job, index, accounts[job]
            )
            results[key] = row
            times[key] = path
            costs.append(cost)
            seals[key] = dict(
                input=h,
                training=row["train_hash"],
                job=job,
                submitted=stamp,
                bundle=bundle,
                files=checks,
            )
            all_segments.extend(dict(id=key, **s) for s in segments)
            all_directions.extend(dict(id=key, **s) for s in dirs)
    for file in sorted((base / "judges").glob("VI*/judge.json")):
        spec = specs[file.parent.name]
        if spec["tier"] != "recovery":
            continue
        group = {
            key["target"]: key["id"]
            for key in specs.values()
            if key["method"] == "ipi" and key["pair"] == spec["pair"]
        }
        if set(group.values()) <= results.keys():
            scores.extend(exact(base, file, group, results, times))
    for file in sorted((base / "holdout").glob("VI*/measurement.json")):
        key = file.parent.name
        if key in results:
            scores.append(pilot(base, file, results[key]))
    for r in results.values():
        if "judge_hash" in r:
            seals[r["id"]].update(judge=r["judge_hash"], path=r["path_hash"])
    ordered = [results[k] for k in sorted(results)]
    emit(base / "seals.json", seals)
    emit(base / "cost.csv", costs)
    emit(base / "segments.csv", all_segments)
    emit(base / "directions.csv", all_directions)
    emit(base / "spectra.csv", scores)
    emit(base / "requests.csv", ordered)
    emit(base / "results.jsonl", ordered)
    print(len(ordered), Counter(r["status"] for r in ordered))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("matrix", type=Path)
    args = p.parse_args()
    audit(args.base, args.inputs, args.matrix)
