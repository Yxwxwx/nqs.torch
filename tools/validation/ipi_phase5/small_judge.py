"""Post-seal checks, using original oscillator coordinates at the pyrazine endpoint."""

import argparse
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import torch
from scipy.sparse.linalg import eigsh

from ..ipi_phase4 import dimer, judge
from ..ipi_phase4.common import digest, reference, verify
from .run import write


@lru_cache(128)
def roots(tau):
    _, h, v = reference("pyra4").operators(16)
    H = h + tau * v
    solve: Callable = eigsh
    e, u = solve(
        H, k=23, which="SA", tol=1e-11, v0=np.random.default_rng(351).normal(size=H.shape[0])
    )
    if np.max(np.linalg.norm(H @ u - u * e, axis=0)) > 1e-8:
        raise ArithmeticError("unresolved path spectrum")
    return H, e, u


def physical(folder, meta):
    states = dict(np.load(folder / "state.npz"))
    if meta["system"] == "bedt" and "q" not in states:
        model = dimer.Anchored((24, 24), 10, meta["seed"], [0, 0], 0.37)
        points = torch.from_numpy(np.indices((24, 24)).reshape(2, -1).T)
        x = np.array([model.evaluate(points, p) for p in states["parameters"]])
        states["q"] = x / np.linalg.norm(x, axis=1)[:, None]
    return states


def main(out, folders):
    tic = perf_counter()
    inputs = {f: verify(f) for f in folders}
    out.mkdir(exist_ok=False, parents=True)
    data = {f: physical(f, r) for f, r in inputs.items()}
    scores = []
    paths = []
    scorers = {}
    for f, r in inputs.items():
        idx = f.parents[3].name
        system = r["system"]
        if system not in scorers:
            scorers[system] = (judge.pyra if system == "pyra" else judge.bedt)()
        base = next(
            (
                g
                for g, z in inputs.items()
                if z["system"] == system
                and z["seed"] == r["seed"]
                and z["arm"] == r["arm"]
                and z["target"] in ("0", "gs")
            ),
            None,
        )
        state = data[f]
        baseline = data[base]["q"][-1] if base else None
        result, series = scorers[system](r, state, baseline)
        if system == "pyra":
            for tau, q in zip(state["tau"], state["q"], strict=True):
                H, e, u = roots(tau)
                series.append(dict(tau=tau, **judge.compare(q, H @ q, e, u, r["k"])))
        paths.extend(dict(id=idx, **point) for point in series)
        result.update(
            id=idx,
            job=r["job"],
            wall=r["seconds"],
            tau=r["tau"],
            identity=all(z["dominant"] == z["k"] and z["F"] > 0.5 for z in series),
            base=base.parents[3].name if base else None,
        )
        state_ok = (
            r["endpoint"]
            and r.get("converged", True)
            and result["F"] >= 0.999
            and result["rho_meV"] <= (0.1 if system == "pyra" else 0.05)
            and abs(result["strength"] - result["reference_strength"]) <= 0.0001
            and result["identity"]
        )
        if system == "pyra":
            state_ok = state_ok and abs(result["S2"] - result["ref_S2"]) <= 0.0001
        result["state_ok"] = bool(state_ok)
        scores.append(result)
        print(idx, result["tau"], result["dominant"], result["F"], result["rho_meV"], flush=True)
    for s in scores:
        base = next((g for g in scores if g["id"] == s["base"]), None)
        if base:
            s["gap_error_meV"] = s["delta_meV"] - base["delta_meV"]
            s["gap"] = s["E_eV"] - base["E_eV"]
        s["passed"] = bool(
            s["state_ok"] and base and base["state_ok"] and abs(s["gap_error_meV"]) <= 0.01
        )
    judge.table(out / "scores.csv", scores)
    judge.table(out / "path.csv", paths)
    write(
        out / "cost.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            seconds=perf_counter() - tic,
            seals={f.parents[3].name: digest(f / "seal.json") for f in inputs},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()
    main(
        args.out,
        [next((args.directory / idx).glob("*/*/*/*/seal.json")).parent for idx in args.ids],
    )
