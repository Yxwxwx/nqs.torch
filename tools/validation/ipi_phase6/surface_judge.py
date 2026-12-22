"""Reconstruct committed trajectories and apply the independent r01 surface checks."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..ipi_phase4 import judge
from ..ipi_phase4.common import reference
from ..ipi_phase5.small_judge import roots
from .banks import prepare
from .seal import verify
from .systems import operator


@torch.no_grad()
def replay(folder):
    seal = verify(folder)
    config = json.loads((folder / "config.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    frozen = torch.load(folder / "branch.pt", map_location="cpu", weights_only=True)
    name, n, levels, target = (config[k] for k in ("family", "n", "levels", "target"))
    op = operator(name, n, levels, target, "cpu")
    model, _, _ = prepare(
        op,
        target,
        config.get("capacity") or config["m"],
        config["seed"],
        linear=config.get("linear", False),
        response=config.get("response", False),
        conditioned=config.get("conditioned", False),
    )
    model.load_state_dict(frozen["model"])
    last = torch.zeros_like(model.theta)
    times = [0.0]
    states = [last]
    events = [json.loads(line) for line in (folder / "segments.jsonl").read_text().splitlines()]
    cursor = None
    for i, event in enumerate(events, 1):
        if (
            i != event["attempt"]
            or event["start"] != times[-1]
            or (cursor is not None and event["cursor"] != cursor)
        ):
            raise ValueError("broken segment sequence")
        cursor = event["next_cursor"]
        if not event["accepted"]:
            continue
        if not (
            times[-1] < event["end"] <= 1 and event["distance"] <= 0.01 and event["overlap"] >= 0.90
        ):
            raise ValueError("invalid accepted interval")
        times.extend(((event["start"] + event["end"]) / 2, event["end"]))
        for key in ("midpoint", "params"):
            last = torch.tensor(event[key], dtype=torch.float64)
            states.append(last)
    if (
        times[-1] != summary["tau"]
        or len(events) != summary["attempts"]
        or not torch.equal(last, model.theta)
        or (cursor is not None and frozen["cursor"] != cursor)
        or len(states) != 1 + 2 * summary["accepted"]
        or tuple(frozen["progress"][2:4]) != (summary["attempts"], summary["accepted"])
    ):
        raise ValueError("inconsistent final checkpoint")
    return config, summary, seal, model, np.asarray(times), states


@torch.no_grad()
def reconstruct(folder):
    config, summary, seal, model, times, params = replay(folder)
    name, n, levels = (config[k] for k in ("family", "n", "levels"))
    if (name, n, levels) not in (("bedt", 2, 24), ("pyra", 4, 17)):
        raise ValueError("r01 judge is defined only for small two-surface fixtures")
    x = (
        np.indices((levels, levels)).reshape(2, -1).T
        if name == "bedt"
        else reference("pyra4").operators(16)[0]
    )
    points = torch.as_tensor(x, dtype=torch.long)

    def evaluate(theta):
        q = model.amplitude(points, theta).numpy()
        return q / np.linalg.norm(q)

    states = [evaluate(t) for t in params]
    return (
        config,
        summary,
        seal,
        dict(q=np.stack(states), tau=np.array(times), hop=0.37 - 0.07 * np.array(times)),
    )


def score(output, folders):
    tic = perf_counter()
    data = [reconstruct(f) for f in folders]
    protocols = {
        json.dumps({k: v for k, v in a.items() if k not in ("target", "seconds")}, sort_keys=True)
        for a, _, _, _ in data
    }
    targets = {a["target"] for a, _, _, _ in data}
    if len(protocols) != 1 or len(data) != len(targets):
        raise ValueError("unmatched protocol or duplicate target")
    name = data[0][0]["family"]
    baseline = "gs" if name == "bedt" else "0"
    ground = next(
        (w["q"][-1] for a, s, _, w in data if a["target"] == baseline and s["tau"] == 1), None
    )
    ref = (judge.bedt if name == "bedt" else judge.pyra)()
    points = []
    scores = []
    for a, s, seal, w in data:
        k = 0 if a["target"] == "gs" else int(a["target"])
        meta = dict(k=k, mode="39", sign=1 if k == 0 else -1, start=0, t0=0.37)
        row, series = ref(meta, w, ground if ground is not None else np.zeros_like(w["q"][0]))
        if name == "pyra":
            for tau, q in zip(w["tau"], w["q"], strict=True):
                h, e, u = roots(tau)
                series.append(dict(tau=tau, **judge.compare(q, h @ q, e, u, k)))
        identity = all(z["dominant"] == k and z["F"] > 0.5 for z in series)
        # The Phase IV endpoint oracle always measures the physical operator.
        # A partial run has no such state. Keep only the last measured point.
        endpoint = s["tau"] == 1
        if not endpoint:
            row = dict(series[-1])
        elif name == "pyra" or ground is not None or a["target"] == baseline:
            row["strength_error"] = abs(row["strength"] - row["reference_strength"])
        else:
            row.pop("strength")
        row.update(
            target=a["target"],
            seed=a["seed"],
            tau=s["tau"],
            train_seconds=s["wall"],
            job=s["job"],
            seal=seal,
            minF=min(z["F"] for z in series),
            maxrho=max(z["rho_meV"] for z in series),
            identity=identity,
        )
        limit = 0.05 if name == "bedt" else 0.10
        row["state_ok"] = bool(
            s["tau"] == 1
            and identity
            and row["dominant"] == k
            and row["F"] >= 0.999
            and row["maxrho"] <= limit
            and row["rho_meV"] <= limit
            and row.get("strength_error", float("inf")) <= 1.0e-4
            and (name != "pyra" or abs(row["S2"] - row["ref_S2"]) <= 1.0e-4)
        )
        scores.append(row)
        points.extend(dict(target=a["target"], **z) for z in series)
    for row in scores:
        row["passed"] = False
        if ground is not None and row["tau"] == 1:
            gs = next(r for r in scores if r["target"] == baseline)
            err = row["delta_meV"] - gs["delta_meV"]
            row.update(
                gap_eV=row["E_eV"] - gs["E_eV"],
                gap_error_meV=err,
                passed=bool(gs["state_ok"] and row["state_ok"] and abs(err) <= 0.01),
            )
        print(json.dumps(row, allow_nan=False))
    output.mkdir(exist_ok=False, parents=True)
    judge.table(output / "path.csv", points)
    judge.table(output / "scores.csv", scores)
    (output / "judge.json").write_text(
        json.dumps(
            dict(job=os.getenv("SLURM_JOB_ID"), seconds=perf_counter() - tic, scores=scores),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    score(Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]])
