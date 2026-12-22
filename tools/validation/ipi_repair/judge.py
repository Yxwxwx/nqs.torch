"""Post-seal, independent ED in the original physical bases."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.linalg import norm

from ..ipi_phase4 import judge
from ..ipi_phase4.common import digest
from ..ipi_phase5.judge import Reference
from ..ipi_phase5.small_judge import roots
from .factors import FACTORIES
from .network import Channels


def read(folder):
    seal = json.loads((folder / "seal.json").read_text())
    if (
        "trial.json" not in seal
        or not ({"point-00.npz", "point-000.npz"} & set(seal))
        or seal != {f.name: digest(f) for f in folder.iterdir() if f.name != "seal.json"}
    ):
        raise ValueError(folder)
    meta = json.loads((folder / "trial.json").read_text())
    tag = meta["target"]
    system = meta["system"]
    model = FACTORIES[system](tag)
    net = Channels(
        model, meta["seed"], width=2 if meta["arm"] == "thin" else 4, linear=meta["arm"] == "linear"
    )
    if model.path is not None:
        assert norm(np.load(folder / "basis.npz")["Z"] - model.path.Z) < 1e-10
    frame = np.load(folder / "frame.npy") if (folder / "frame.npy").exists() else None
    states = []
    times = []
    files = sorted(folder.glob("point-*.npz"), key=lambda z: int(z.stem.split("-")[-1]))
    for index, file in enumerate(files):
        if int(file.stem.split("-")[-1]) != index:
            raise ValueError("missing or duplicated trajectory point")
        with np.load(file) as data:
            V = data["V"] if frame is None else frame[:, : int(data["columns"])]
            v = V @ data["coefficients"]
            assert norm(v - data["v"]) < 1e-8
            x = net.decode(list(data["params"]), data["signs"], v)
            assert norm(x.u - data["u"]) < 1e-9
            states.append(model.physical(x.u, x.v))
            times.append(float(data["tau"]))
    if times[0] != 0 or times[-1] != meta["t"] or not np.all(np.diff(times) > 0):
        raise ValueError("invalid accepted time sequence")
    if len(times) != 1 + sum(
        1 + int("distance" in seg) for seg in meta["logs"] if seg.get("commit")
    ):
        raise ValueError("trajectory does not match the segment log")
    return (
        meta,
        model,
        dict(q=np.stack(states), tau=np.array(times), hop=0.37 - 0.07 * np.array(times)),
    )


def main(base, system, output):
    tick = perf_counter()
    inputs = {
        folder: read(folder)
        for folder in sorted(base.glob(system + "-*"))
        if (folder / "seal.json").exists()
    }
    if not inputs:
        raise ValueError("no sealed trajectories")
    protocols = {
        (m["system"], m["seed"], m["arm"], m.get("draws"), m.get("depth"))
        for m, _, _ in inputs.values()
    }
    if (
        len(protocols) != 1
        or next(iter(protocols))[0] != system
        or len({m["target"] for m, _, _ in inputs.values()}) != len(inputs)
    ):
        raise ValueError("unmatched or duplicate trajectories")
    output.mkdir(parents=True, exist_ok=False)
    scores = []
    points = []
    ref = {"bedt": judge.bedt, "pyra": judge.pyra, "ppp": Reference}[system]()
    ground = next(
        (data["q"][-1] for m, _, data in inputs.values() if m["target"] in ("gs", "0")), None
    )
    for folder, (m, model, data) in inputs.items():
        target = m["target"]
        t = m["t"]
        x = data["q"][-1]
        if system == "ppp":
            row = ref.physical(x, model.path)
            series = [
                dict(tau=tau, **ref.inspect(q, model.path, True, tau))
                for tau, q in zip(data["tau"], data["q"], strict=True)
            ]
            ok = (
                max(row[k] for k in ("norm_error", "ph_error", "S2", "inversion")) <= 1e-8
                and abs(row["delta_meV"]) <= 0.05
                and row["rho_meV"] <= 5
            )
            if target != "gs" and ground is not None:
                strength = np.sum(ground * ref.dx[:, None] * x) ** 2
                row.update(
                    strength=strength,
                    strength_error=abs(strength - ref.lines[model.index]["x_charge_sq_A2"]),
                )
                ok = ok and row["strength_error"] <= 0.001
        else:
            meta = dict(
                k=model.index, mode="39", sign=1 if target == "gs" else -1, start=0, t0=0.37
            )
            row, series = ref(meta, data, ground if ground is not None else np.zeros_like(x))
            if system == "pyra":
                for tau, q in zip(data["tau"], data["q"], strict=True):
                    H, e, u = roots(tau)
                    series.append(dict(tau=tau, **judge.compare(q, H @ q, e, u, model.index)))
            if system == "bedt" and ground is None:
                row.pop("strength")
                ok = False
            else:
                row["strength_error"] = abs(row["strength"] - row["reference_strength"])
                ok = row["strength_error"] <= 1e-4 and (
                    system != "pyra" or abs(row["S2"] - row["ref_S2"]) <= 1e-4
                )
            ok = ok and row["rho_meV"] <= model.tolerance * 1e3
        points.extend(dict(target=target, **z) for z in series)
        identity = all(z["dominant"] == model.index and z["F"] > 0.5 for z in series)
        maxrho = max(z["rho_meV"] for z in series)
        passed = bool(
            t == 1.0
            and identity
            and ok
            and maxrho <= 1e3 * model.tolerance
            and row["F"] >= 0.999
            and row["dominant"] == model.index
        )
        row.update(
            system=system,
            target=target,
            t=t,
            identity=identity,
            minF=min(z["F"] for z in series),
            maxrho=maxrho,
            state_ok=passed,
            wall=m["wall"],
            job=m["job"],
            seal=digest(folder / "seal.json"),
            **m["cost"],
        )
        scores.append(row)
        print(target, t, row["rho_meV"], row["F"], identity, passed, flush=True)
    gs = next((row for row in scores if row["target"] in ("gs", "0")), None)
    for row in scores:
        row["passed"] = False
        if gs is not None:
            gap = row["E_eV"] - gs["E_eV"]
            err = row["delta_meV"] - gs["delta_meV"]
            gap_ok = (
                (row["target"] != "opt0" or round(gap, 4) == 4.6083)
                if system == "ppp"
                else abs(err) <= 0.01
            )
            row.update(
                gap=gap,
                gap_error_meV=err,
                passed=bool(row["state_ok"] and gs["state_ok"] and gap_ok),
            )
    judge.table(output / "scores.csv", scores)
    judge.table(output / "path.csv", points)
    (output / "judge.json").write_text(
        json.dumps(dict(job=os.environ.get("SLURM_JOB_ID"), wall=perf_counter() - tick))
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
