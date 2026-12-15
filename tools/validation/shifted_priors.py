"""Retrospective sparse window ablations with a separate post-seal oracle."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from _spectral import digest, prepared, save
from _st_prior import PriorBudget, TargetRequest, resolve, seeds, tensor


def benchmark(manifest, out, index):
    cfg = json.loads(manifest.read_text())
    base, name = cfg["inputs"][index]
    root = Path(base) / name
    data, h, info = prepared(root, digest(root.parent / "manifest.json"), 1000)
    tic = perf_counter()
    n = len(data["mo"])
    active = 6 if int(data["ne"]) == 2 else n - 1
    initial = seeds(h, data["mo"], active=active)
    seed_s = perf_counter() - tic
    out.mkdir()
    runs = []
    arrays = {}
    roots = cfg["roots"][index]
    for k in roots:

        def run(method, mode, rounds, cap, seconds, early):
            budget = PriorBudget(columns=cap, rounds=rounds, seconds=seconds)
            p = resolve(h, TargetRequest(root=k), initial, budget, method=method, early=early)
            tag = str(len(runs))
            if p.vectors is not None:
                arrays[tag + "x"] = tensor(p.configurations).numpy()
                arrays[tag + "y"] = p.vectors[:, k - 1 : k + 2]
            runs.append(
                dict(
                    k=k,
                    method=method,
                    mode=mode,
                    seconds=seconds,
                    cap=cap,
                    omega=p.omega,
                    status=p.status,
                    costs=p.costs,
                    history=p.history,
                    tag=tag,
                )
            )
            return p

        pilot = run("pair", "rr", 1, 64, 18.0, False)
        start = pilot.history[0]["columns"]
        run("pair", "extend", 5, start + 10, 18.0, False)
        for method in cfg["methods"]:
            run(method, "columns", 10, start + cfg["additional"], 18.0, False)
            for seconds in cfg["seconds"]:
                run(method, "time", 5, 128, seconds, True)
    np.savez_compressed(out / "prior.npz", **arrays)
    save(
        out / "frozen.json",
        dict(
            manifest=digest(manifest),
            integrals=info["integrals"],
            case=name,
            seed_s=seed_s,
            runs=runs,
            payload=digest(out / "prior.npz"),
        ),
    )


def score(manifest, folder, out):
    import csv
    from collections import defaultdict

    from _molecular_score import level_metrics, reference, window

    cfg = json.loads(manifest.read_text())
    rows = []
    groups = defaultdict(list)
    for i, (base, name) in enumerate(cfg["inputs"]):
        path = folder / str(i)
        frozen = json.loads((path / "frozen.json").read_text())
        assert frozen["manifest"] == digest(manifest) and frozen["payload"] == digest(
            path / "prior.npz"
        )
        data, h, info = prepared(Path(base) / name, digest(Path(base) / "manifest.json"), 1000)
        assert info["integrals"] == frozen["integrals"]
        ref = reference(data, h)
        e = ref[0]
        with np.load(path / "prior.npz") as archive:
            for row in frozen["runs"]:
                k = row["k"]
                tag = row["tag"]
                x = archive[tag + "x"]
                y = np.zeros((h.index.dimension, 3))
                import torch

                y[h.index.rank(torch.from_numpy(x)).numpy()] = archive[tag + "y"]
                last = row["history"][-1]
                before = level_metrics(ref, y[:, 0], k - 1)
                target = level_metrics(ref, y[:, 1], k)
                np.testing.assert_allclose(last["levels"][k], target["energy"], atol=1e-9, rtol=0)
                passed = row["omega"] is not None
                arm = f"{row['mode']}-{row['method']}-{row['seconds']}"
                line: dict = dict(
                    case=i,
                    k=k,
                    arm=arm,
                    status=row["status"],
                    ready=passed,
                    columns=last["columns"],
                    seconds=frozen["seed_s"] + row["costs"]["seconds"],
                    edges=row["costs"]["edges"],
                    support=len(x),
                    gap_mEh=(e[k] - e[k - 1]) * 1000,
                    below_error=before["delta_mEh"],
                    target_error=target["delta_mEh"],
                    prior_hit=target["hit"],
                    nearest=target["nearest"],
                    fidelity=target["fidelity"],
                    drift=last["drift"],
                    overlap=last["overlap"],
                    anchor=last["anchor"]["status"],
                    conflict=last["distance_conflict"],
                )
                for label in ("mid", "quarter", "guarded", "empirical"):
                    w = (
                        last[label]
                        if label != "empirical"
                        else np.mean(last["interval"])
                        if last["interval"]
                        else None
                    )
                    line[label] = window(e, k, w)["margin_mEh"] if w is not None else None
                groups[arm].append(line)
                rows.append(line)
    with (out / "priors.csv").open("x") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for arm, ls in groups.items():
        if not arm.endswith("18.0") and not arm.endswith("18"):
            continue
        dev = [line for line in ls if line["case"] not in cfg.get("exclude_from_aggregate", [])]
        print(
            arm,
            len(dev),
            sum(a["ready"] for a in dev),
            sum(a["ready"] and a["mid"] > 0 for a in dev),
            sum(a["prior_hit"] for a in dev),
            sum(a["columns"] for a in dev),
            round(sum(a["seconds"] for a in dev), 3),
        )


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(*map(Path, sys.argv[2:]))
    else:
        benchmark(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
