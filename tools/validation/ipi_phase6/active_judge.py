"""Only read sealed trajectories. Restore every accepted neural state before ED."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch.models.vibronic import Identity, ProductVibronicNQS

from ..ipi_phase4.common import reference
from ..ipi_phase4.judge import compare, pyra
from ..ipi_phase5.small_judge import roots
from .active_path import Bank, Trial, orient
from .ledger import emit, require
from .seal import digest
from .systems import pyrazine


@torch.no_grad()
def check(folder, x):
    receipt = json.loads((folder / "seal.json").read_text())
    require(set(receipt) == {"path.npz", "trial.jsonl"}, "missing paths")
    for name, h in receipt.items():
        require(digest(folder / name) == h, "changed after sealing")
    records = [json.loads(line) for line in (folder / "trial.jsonl").read_text().splitlines()]
    data = np.load(folder / "path.npz")
    target = records[0]["target"]
    seed = records[0].get("seed", 104109)
    linear = records[0].get("linear", False)
    trial = Trial(
        pyrazine(4, 17, shifted=True),
        target,
        records[0].get("budget", 2048),
        8192,
        seed,
        linear=linear,
        selected=torch.from_numpy(data["x"]),
    )
    require(np.array_equal(data["x"], trial.core.x.numpy()), "wrong response keys")
    index = {tuple(z): i for i, z in enumerate(x)}
    pos = [index[tuple(z)] for z in data["x"]]
    ts = [0.0]
    qs = [trial.start]
    cursor = trial.panels.cursor
    for i, r in enumerate(records):
        require(
            r["target"] == target
            and r.get("budget", 2048) == len(data["x"])
            and r.get("seed", 104109) == seed
            and r.get("linear", False) is linear
            and r["attempt"] == i + 1
            and r["start"] == ts[-1]
            and r["cursor"] > cursor
            and r["job"] == records[0]["job"],
            "bad trajectory",
        )
        cursor = r["cursor"]
        if not r["accepted"]:
            continue
        require(len(r["events"]) == 3 and r["distance"] <= 0.01 and r["ov"] >= 0.9, "bad endpoint")
        mid = 0.5 * (r["start"] + r["end"])
        for j, (t, e) in enumerate(zip([r["end"], mid, r["end"]], r["events"], strict=True)):
            require(
                e["tau"] == t and e["overlap"] >= 0.9 and all(s["fit"] <= 0.1 for s in e["steps"]),
                "bad transport",
            )
            checks = e["steps"][-1]["checks"]
            require(len(checks) == 2, "missing approval")
            for a in checks:
                require(
                    a["rank"] == trial.rank - 1
                    and a["sign"] == trial.sign
                    and a["upper"] <= min(0.0001, 0.2 * a["gap"])
                    and min(a["ess"], a["norm_ess"]) >= 32,
                    "failed approval",
                )
            frame = trial.core.frame(e["center"])
            bank = Bank(trial.core, orient(frame, np.asarray(e["anchor"])), trial.features)
            model = ProductVibronicNQS(
                Identity(trial.rank - 1), bank, 0, trial.rank, anchor_tangent=True, linear=linear
            )
            model.theta.copy_(torch.tensor(e["theta"], dtype=torch.float64))
            y = model.amplitude(trial.core.x).numpy()
            y /= np.linalg.norm(y)
            if j:
                require(np.linalg.norm(data["q"][len(qs)] - y) < 1e-9, "readout mismatch")
                qs.append(y)
                ts.append(t)
    require(
        ts == list(data["t"]) and len(qs) == len(data["q"]) and np.array_equal(qs[0], data["q"][0]),
        "incorrect accepted history",
    )
    meta = dict(
        target=target,
        budget=len(data["x"]),
        seed=seed,
        linear=linear,
        job=records[0]["job"],
        seal=receipt["path.npz"],
        elapsed=records[-1]["elapsed"],
        attempts=len(records),
        cursor=cursor,
    )
    series = []
    q = np.zeros(len(x))
    for t, y in zip(ts, qs, strict=True):
        q[pos] = y
        h, e, u = roots(t)
        series.append(dict(tau=t, target=target, **compare(q, h @ q, e, u, target)))
    return meta, series, q


def main(out, paths):
    start = perf_counter()
    out.mkdir(exist_ok=False)
    judge = pyra()
    x = reference("pyra4").operators(16)[0]
    scores = []
    all_points = []
    for folder in paths:
        meta, series, q = check(folder, x)
        k = meta["target"]
        ts = series[-1]["tau"]
        identity = all(z["dominant"] == k and z["F"] > 0.5 for z in series)
        row = dict(
            **meta,
            tau=ts,
            identity=identity,
            path_max=max(z["rho_meV"] for z in series),
            min_F=min(z["F"] for z in series),
            points=len(series),
            shifted_rho=series[-1]["rho_meV"],
        )
        ok = False
        if ts == 1:
            end, _ = judge(dict(k=k), dict(q=[q]), None)
            row.update(end)
            row["strength_error"] = abs(end["strength"] - end["reference_strength"])
            row["s2_error"] = abs(end["S2"] - end["ref_S2"])
            ok = bool(
                identity
                and row["path_max"] <= 0.1
                and end["dominant"] == k
                and end["F"] >= 0.999
                and end["rho_meV"] <= 0.1
                and max(row["strength_error"], row["s2_error"]) <= 1e-4
            )
        row["state_ok"] = ok
        scores.append(row)
        all_points.extend(series)
    gs = next(r for r in scores if r["target"] == 0)
    for row in scores:
        require(
            (gs["budget"], gs["seed"], gs["linear"]) == (row["budget"], row["seed"], row["linear"]),
            "mismatched ground state",
        )
        row["passed"] = False
        if gs["tau"] == row["tau"] == 1:
            row["gap_error_meV"] = row["delta_meV"] - gs["delta_meV"]
            row["passed"] = bool(
                gs["state_ok"] and row["state_ok"] and abs(row["gap_error_meV"]) <= 0.01
            )
        print(row, flush=True)
    emit(out / "scores.csv", scores)
    emit(out / "trajectory.csv", all_points)
    (out / "judge.json").write_text(
        json.dumps(
            dict(job=os.environ["SLURM_JOB_ID"], elapsed=perf_counter() - start, scores=scores),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
