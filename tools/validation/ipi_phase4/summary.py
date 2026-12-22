"""Check the post-seal ledger, reconstruct common time budgets and audit row coverage."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .common import HERE, SPEC, digest, reference, verify
from .dimer import Anchored, Panel, draw
from .judge import table


def holdout(path, meta):
    """Full-space diagnostics on the pre-step state, with the actual fit mask."""
    dims = (SPEC["bedt"]["levels"],) * 2
    params = np.array([reference("bedt").MODES[m] for m in meta["mode"]]).T
    model = Anchored(dims, 10, meta["seed"], [0, 0], 0.37)
    with np.load(path / "state.npz") as saved:
        for i, tau in enumerate(saved["step_tau"]):
            panel = Panel(
                dims, params, meta["sign"], tau, 0.37 - 0.07 * tau, *draw(dims, 0, 0, None)
            )
            q = model.evaluate(panel.x, saved["step_p"][i])
            q /= np.linalg.norm(q)
            hq = panel.h @ q
            r = hq - (hq @ q) * q
            j, b, _ = panel.state(model, saved["step_p"][i], True)
            d = saved["step_d"][i]
            omitted = np.ones(len(q), dtype=bool)
            omitted[saved["panels"][i, 0]] = False

            def missing(a):
                total = a @ a
                return (a[omitted] @ a[omitted]) / total if total else None

            y = b @ d
            yield dict(
                step=i,
                tau=tau,
                omitted_q2=missing(q),
                omitted_hq2=missing(hq),
                omitted_r2=missing(r),
                omitted_move2=missing(j @ d),
                omitted_y2=missing(y),
                physical_derivative=2 * r @ y,
                full_defect=np.linalg.norm(j.T @ (r + y)),
            )


def summarize(folder, out):
    grouped = defaultdict(list)
    budgets, ledger, masks = [], [], []
    for system in ("bedt", "pyra", "ppp"):
        with (folder / "judge" / system / "states.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            arm, seed, target = row["arm"], row["seed"], row["target"]
            path = folder / "train" / system / seed / arm / target
            meta = verify(path)
            key = dict(system=system, seed=seed, arm=arm, target=target)
            if any(str(meta[k]) != v for k, v in key.items()) or meta["protocol"] != digest(
                HERE / "protocol.json"
            ):
                raise ValueError(path)
            grouped[system, arm, target].append(row)
            events = json.loads((path / "steps.json").read_text())
            ranks = [
                step["rank"]
                for event in events
                for step in event.get("steps", [])
                if "rank" in step
            ]
            if ranks:
                row["avg_rank"] = str(sum(ranks) / len(ranks))
            ledger.append(
                dict(
                    row,
                    event_count=len(events),
                    solver_calls=meta.get("solver_calls", sum("defect" in z for z in events)),
                    **{
                        k: meta.get(k)
                        for k in ("peak_bytes", "reserved_bytes", "offline_actions", "hj_columns")
                    },
                )
            )
            if arm in ("39_stratified", "39_small"):
                masks.extend(dict(**key, **z) for z in holdout(path, meta))
            if system != "ppp" or arm not in ("trained", "frozen"):
                continue
            for cap in (2, 5, 120):
                done = [z for z in events if z["accepted"] and z["seconds"] <= cap]
                last = done[-1] if done else {}
                final = meta["endpoint"] and meta["seconds"] <= cap
                budgets.append(
                    dict(
                        **key,
                        cap_s=cap,
                        tau=last.get("tau", 0),
                        last_s=last.get("seconds"),
                        rho_H1_meV=last.get("physical", {}).get("rho_meV"),
                        complete=final,
                        state_ok=final and row["state_ok"] == "True",
                        passed=final and row["passed"] == "True",
                    )
                )
    # An excitation gap or strength cannot be certified without its matched ground state.
    ready = {
        (z["seed"], z["arm"], z["cap_s"]) for z in budgets if z["target"] == "gs" and z["passed"]
    }
    for z in budgets:
        z["passed"] = z["passed"] and (z["seed"], z["arm"], z["cap_s"]) in ready
    summary = []
    for (system, arm, target), rows in grouped.items():
        if sorted(int(z["seed"]) for z in rows) != SPEC["sampling_seeds"]:
            raise ValueError("missing or duplicate seed")

        def values(name):
            return [float(z[name]) for z in rows if z.get(name)]

        summary.append(
            dict(
                system=system,
                arm=arm,
                target=target,
                passed=sum(z["passed"] == "True" for z in rows),
                endpoints=sum(z["endpoint"] == "True" for z in rows),
                min_tau=min(values("tau")),
                max_tau=max(values("tau")),
                min_F=min(values("F")),
                max_rho=max(values("rho_meV")),
                max_abs_delta=max(map(abs, values("delta_meV"))),
                max_gap_error=max(map(abs, values("gap_error_meV")), default=None),
                max_strength_error=max(values("strength_error")),
                median_s=median(values("seconds")),
            )
        )
    table(out / "ledger.csv", ledger)
    table(out / "equal_time.csv", budgets)
    table(out / "coverage.csv", masks)
    table(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.folder, args.out)
