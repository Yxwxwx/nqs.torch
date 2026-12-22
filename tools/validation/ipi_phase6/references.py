"""Collect independent numerical references and their truncation histories."""

import argparse
import json
import math
from pathlib import Path

from .ledger import emit
from .seal import digest


def molecular_references(development):
    for command in (development / "jobs/submit").read_text().splitlines():
        job = command.split()[0]
        log = development / "jobs" / f"{job}.out"
        if not log.exists():
            continue
        if "polyene_mpo.py " in command:
            folder = Path(command.split("polyene_mpo.py ")[1].split()[0])
            if not folder.name.startswith("fused-"):
                continue
            for f in sorted(folder.glob("*.json"), key=lambda p: int(p.stem)):
                record = json.loads(f.read_bytes())
                states = record["sectors"]
                e0, e1 = [z["E"] for z in states]
                if abs(e1 - e0 - record["gap"]) > 1.0e-9:
                    raise ValueError(f)
                yield dict(
                    family="ppp",
                    n=record["n"],
                    levels=record["cut"] + 1,
                    method="MPO",
                    job=job,
                    seed=record["seed"],
                    bond=record["bond"],
                    tau=1.0,
                    E0=e0,
                    E1=e1,
                    gap=e1 - e0,
                    strength=record["strength"],
                    charge2=max(abs(z["charge2"]) for z in states),
                    rho0_meV=1e3 * math.sqrt(max(0.0, states[0]["penalized_variance"])),
                    rho1_meV=1e3 * math.sqrt(max(0.0, states[1]["penalized_variance"])),
                    reference="sector_candidate",
                    artifact=str(f),
                    sha=digest(f),
                )
        elif "bath_ci.py " in command:
            folder = Path(command.split("bath_ci.py ")[1].split()[0])
            for line in log.read_text().splitlines():
                if not line.startswith('{"n":'):
                    continue
                data = json.loads(line)
                f = folder / f"{data['degree']}-{data['tau']}.npz"
                if not f.exists():
                    continue
                k = data["indices"][-1]
                e0, e1 = data["roots"][0], data["roots"][k]
                residual = [
                    math.hypot(a * 1000, b)
                    for a, b in zip(data["inner"], data["exterior_meV"], strict=True)
                ]
                yield dict(
                    family="pyra",
                    n=data["n"],
                    levels=data["levels"],
                    method="VCI",
                    job=job,
                    degree=data["degree"],
                    dimension=data["dim"],
                    tau=data["tau"],
                    branch=k,
                    E0=e0,
                    E1=e1,
                    gap=e1 - e0,
                    strength=data["condon"][-1],
                    S2=data["S2"][-1],
                    rho0_meV=residual[0],
                    rho1_meV=residual[-1],
                    reference="truncated_CI",
                    artifact=str(f),
                    sha=digest(f),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("development", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records = list(molecular_references(args.development))
    emit(args.out, records)
    print(len(records))
