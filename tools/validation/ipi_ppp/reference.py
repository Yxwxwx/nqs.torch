"""Audit archived ED roots and independent MPO estimates outside the training process."""

import csv
import json
from pathlib import Path

import numpy as np

from tools.validation.ipi_phase6.ppp_judge import Oracle
from tools.validation.ipi_phase6.seal import digest


def run(root, out):
    rows = []
    for seed in (701, 709):
        for path in sorted((root / f"fused-30-2-{seed}").glob("*.json")):
            obj = json.loads(path.read_bytes())
            assert (obj["n"], obj["cut"], obj["seed"]) == (30, 2, seed)
            gs, opt = obj["sectors"]
            rows.append(
                dict(
                    seed=seed,
                    bond=obj["bond"],
                    ground=gs["E"],
                    optical=opt["E"],
                    gap=obj["gap"],
                    strength=obj["strength"],
                    variance_ground=gs["penalized_variance"],
                    variance_optical=opt["penalized_variance"],
                    sha=digest(path),
                )
            )
    with (out / "reference.csv").open("w") as fp:
        table = csv.DictWriter(fp, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    ground = None
    gs_energy = None
    audit = []
    for sign in (1, -1):
        ref = Oracle(sign)
        for k in range(1 if sign == 1 else 7):
            path = root / "ed-ppp" / f"2-{sign}-{k}.npz"
            with np.load(path) as f:
                q = f["q"]
                e = float(f["e"])
            norm = np.linalg.norm
            assert abs(norm(q) - 1) < 1e-8
            defects = dict(
                spin=norm(ref.spin @ q),
                inversion=norm(q[ref.rev][:, ref.rp] * ref.phase - sign * q),
                charge=norm(q[ref.ph] - sign * q),
                residual=norm(ref.action(q, 1.0) - e * q),
            )
            if sign == 1:
                ground = q
                gs_energy = e
            assert ground is not None and gs_energy is not None
            strength = float(np.sum(ground * ref.dx[:, None] * q) ** 2)
            row = dict(
                sign=sign,
                k=k,
                energy=e,
                gap=e - gs_energy,
                strength=strength,
                **defects,
                hash=digest(path),
            )
            audit.append(row)
            print(k, e, strength, max(defects.values()))
    (out / "ed6.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    run(Path("logs/ipi_phase6/dev01"), Path("logs/ipi_ppp_repair"))
