"""Join all sealed Phase V records. Never silently drop a failed run."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from ..ipi_phase4.common import verify as verify_small
from ..ipi_phase4.judge import table
from .judge import verify
from .run import sha


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize_attempts(folder, idx):
    records = []
    stats = {}
    attempt = {}
    for line in (folder / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        tag = event["event"]
        if tag == "init":
            stats["n_active"] = event["n"]
            stats["init_s"] = event["wall"]
        if tag == "attempt":
            attempt = dict(
                id=idx,
                index=event["index"],
                start=event["tau"],
                end=event["dest"],
                risk=event["risk"],
                predictors=0,
                corrections=0,
                screens=0,
                refits=0,
                looks=0,
                nonmonotone_eligible=0,
                fit_s=0.0,
                jac_s=0.0,
                action_s=0.0,
                solve_s=0.0,
                draws=0,
            )
        if tag in ("correct", "predict"):
            attempt["corrections" if tag == "correct" else "predictors"] += 1
            for col, key in [
                ("jac_s", "j_seconds"),
                ("action_s", "h_seconds"),
                ("solve_s", "solve_seconds"),
            ]:
                attempt[col] += event[key]
            attempt["last_slope"] = event["slope_half"]
            attempt["last_rank"] = event["rank"]
        if tag == "draw":
            attempt["draws"] += event["draws"]
            for key in ("distinct", "centers", "union", "evaluated", "max_weight"):
                stats["max_" + key] = max(stats.get("max_" + key, 0), event[key])
            stats["min_ess"] = min(stats.get("min_ess", float("inf")), event["ess"])
        if tag == "screen":
            attempt["screens"] += 1
            attempt["refits"] += event["fit"].get("steps", 0)
            attempt["fit_s"] += event["fit"].get("seconds", 0.0)
            if (
                not event["ok"]
                and not event["predict"]
                and event["fit"]["ratio"] <= 0.1
                and event["overlap"] >= 0.9
                and event["before"] <= event["after"] <= event["before"] * 1.05
            ):
                attempt["nonmonotone_eligible"] += 1
        if tag == "confirm":
            attempt["looks"] += 1
            attempt["last_confirmation"] = " ".join(event["reasons"]) or "accepted"
        if tag in ("rollback", "commit"):
            records.append(
                dict(
                    **attempt,
                    decision=tag,
                    tau=event["tau"],
                    wall=event["wall"],
                    duration=event["seconds"],
                    rho_meV=1000 * event["rho"],
                    reason=str(event.get("reason", "")),
                    **event["cost"],
                )
            )
    for key in (
        "corrections",
        "predictors",
        "screens",
        "refits",
        "looks",
        "fit_s",
        "jac_s",
        "action_s",
        "solve_s",
        "draws",
    ):
        stats[key] = sum(r[key] for r in records)
    stats["retries"] = sum(r["decision"] == "rollback" for r in records)
    stats["rejected_s"] = sum(r["duration"] for r in records if r["decision"] == "rollback")
    return stats, records


def collect(root, out):
    registered = read(root / "registry/matrix.csv")
    scores = {}
    seals = {}
    costs = {}
    paths = []
    for folder in sorted((root / "score").glob("*")):
        cost = json.loads((folder / "cost.json").read_text())
        for score in read(folder / "scores.csv"):
            idx = score["id"]
            if idx in scores:
                raise ValueError(f"repeated endpoint {idx}")
            scores[idx] = score
            seals[idx] = cost["seals"][idx]
            costs[idx] = cost["job"]
        if (folder / "path.csv").exists():
            paths.extend(read(folder / "path.csv"))
    rows = []
    attempts = []
    trials = registered.copy()
    for idx in ("D022", "D023", "D024"):
        (folder,) = root.glob(f"sai/*/out/{idx}")
        trials.append(verify(folder))
    for row in trials:
        idx = row["id"]
        metrics = scores[idx].copy()
        stats = {}
        if row["system"] == "ppp":
            (folder,) = root.glob(f"sai/*/out/{idx}")
            if verify(folder) != row:
                raise ValueError(idx)
            stats, events = summarize_attempts(folder, idx)
            attempts += events
            if len(events) != int(metrics["attempts"]):
                raise ValueError("attempt history incomplete")
            stats.update(json.loads((folder / "result.json").read_text())["cost"])
            metrics.pop("cost")
        else:
            (file,) = (root / "small" / idx).glob("*/*/*/*/seal.json")
            folder = file.parent
            info = verify_small(folder)
            if str(info["seed"]) != row["seed"] or info["target"] != row["target"]:
                raise ValueError(idx)
            events = json.loads((folder / "steps.json").read_text())
            for i, a in enumerate(events):
                if a.get("event") == "micro":
                    continue
                attempts.append(
                    dict(
                        id=idx,
                        index=a.get("attempt", i),
                        wall=a["seconds"],
                        decision="commit" if a.get("accepted", a.get("ok", False)) else "rollback",
                        raw=str((folder / "steps.json").relative_to(root)),
                        event_index=i,
                    )
                )
            stats.update(
                {
                    k: v
                    for k, v in info.items()
                    if k.endswith(("actions", "panels", "matmuls", "KiB"))
                }
            )
        if sha(folder / "seal.json") != seals[idx]:
            raise ValueError(f"changed after scoring {idx}")
        rows.append(
            dict(
                row | metrics | stats,
                seal=seals[idx],
                judge_job=costs[idx],
                source=str(folder.relative_to(root)),
                evaluation="endpoint" if float(metrics["tau"]) == 1 else "H1_diagnostic",
            )
        )
    if len(rows) != 99 or len(set(r["id"] for r in rows)) != 99:
        raise ValueError("registration incomplete")
    out.mkdir(parents=True, exist_ok=False)
    table(out / "ledger.csv", rows)
    table(out / "trajectory.csv", paths)
    table(out / "attempts.csv", attempts)
    groups = []
    for start in (*range(0, 36, 3), *range(42, 78, 3), 96):
        group = rows[start : start + 3]
        groups.append(
            dict(
                first=group[0]["id"],
                seed=group[0]["seed"],
                model=group[0]["model"],
                integration=group[0]["integration"],
                controller=group[0]["controller"],
                passed=all(r["passed"] == "True" for r in group),
                states=sum(r["passed"] == "True" for r in group),
                identity=sum(r["identity"] == "True" for r in group),
                over_limit=sum(int(r["over_limit"]) for r in group),
                time=sum(float(r["wall"]) for r in group),
                worst=max(float(r["rho_meV"]) for r in group),
                **{r["target"]: r["tau"] for r in group},
            )
        )
    table(out / "groups.csv", groups)
    for lower in (43, 52, 61, 70, 79, 91):
        cases = rows[lower - 1 : {79: 90, 91: 96}.get(lower, lower + 8)]
        print(
            cases[0]["id"],
            len(cases),
            sum(r["passed"] == "True" for r in cases),
            median(float(r["tau"]) for r in cases),
            max(float(r["rho_meV"]) for r in cases),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    collect(a.root, a.out)
