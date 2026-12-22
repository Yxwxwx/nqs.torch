"""Post-seal physical Ritz extraction for small NES controls, all roots retained."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import eigh

from ..ipi_phase4 import judge
from ..ipi_phase4.common import dump, reference
from .physical import SurfaceHeads, build
from .seal import verify


def restore(folder, device="cpu"):
    seal = verify(folder)
    cfg = json.loads((folder / "config.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    saved = torch.load(folder / "branch.pt", map_location=device, weights_only=True)
    op, model, _ = build(dict(cfg, device=device))
    model.load_state_dict(saved["model"])
    if not (
        saved["cursor"] == summary["cursor"]
        and torch.equal(model.theta, saved["checkpoints"][summary["steps"]])
        and saved["labels"] == getattr(model, "labels", None)
    ):
        raise ValueError("control checkpoint does not match its manifest")
    return cfg, summary, seal, op, model, saved["checkpoints"]


def fixture(cfg):
    if cfg["family"] == "pyra" and cfg["n"] == 4:
        x, h, v = reference("pyra4").operators(16)
        return x, h + v
    if cfg["family"] == "bedt":
        x = np.indices((24, 24)).reshape(2, -1).T
        d, p, v = reference("bedt").basis("39", 24)
        sign = 1 if cfg["target"] == "plus0" else -1
        return x, np.diag(d - sign * 0.30 * p) + v
    raise ValueError("small-space scoring only")


def rotate(phi, h):
    s = phi.T @ phi
    a = phi.T @ (h @ phi)
    eig = np.linalg.eigvalsh(s)
    if eig[0] <= 1.0e-12 * eig[-1]:
        raise ValueError("rank-deficient physical states")
    energies, c = eigh((a + a.T) * 0.5, s)
    q = phi @ c
    if not np.allclose(q.T @ q, np.eye(len(eig)), rtol=0, atol=1.0e-9):
        raise ArithmeticError("Ritz normalization")
    return energies, c, q


@torch.no_grad()
def evaluate(out, folders):
    tic = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    data = [restore(f) for f in folders]
    family = data[0][0]["family"]
    keys = {cfg["target"] for cfg, *_ in data}
    required = {"plus0", "minus0to16"} if family == "bedt" else {"plus0to18"}
    if (
        keys != required
        or len(data) != len(required)
        or len({(z["family"], z["n"], z["levels"], z["seed"]) for z, *_ in data}) != 1
    ):
        raise ValueError("inconsistent physical pair")
    pyra = judge.pyra() if family == "pyra" else None
    ground = None
    ground_ed = None
    scores = []
    trace = []
    for cfg, summary, seal, op, model, states in sorted(
        data, key=lambda z: z[0]["target"] != "plus0"
    ):
        assert isinstance(model, SurfaceHeads)
        x, h = fixture(cfg)
        sign = 1 if cfg["target"] == "plus0" else -1
        k = len(model.theta)
        e, c, q = None, None, None
        for it in sorted(states):
            model.theta.copy_(states[it])
            phi = torch.cat(
                [model.values(b) for b in torch.as_tensor(x, dtype=torch.long).split(256)]
            ).numpy()
            e, c, q = rotate(phi, h)
            rho = np.linalg.norm(h @ q - q * e, axis=0) * 1000
            trace.extend(
                dict(target=cfg["target"], step=it, k=j, E_eV=e[j], rho_meV=rho[j])
                for j in range(k)
            )
        assert e is not None and c is not None and q is not None
        eref, uref = None, None
        np.savez(out / (cfg["target"] + ".npz"), coefficients=c, energies=e, q=q)
        if pyra is None:
            eref, uref = np.linalg.eigh(h)
            if sign == 1:
                ground = q[:, 0]
                ground_ed = uref[:, 0]
        for j in range(k):
            if pyra is None:
                assert eref is not None and uref is not None
                assert ground is not None and ground_ed is not None
                row = judge.compare(q[:, j], h @ q[:, j], eref, uref, j)
                row.update(
                    strength=(ground @ q[:, j]) ** 2 if sign < 0 else 0.0,
                    reference_strength=(ground_ed @ uref[:, j]) ** 2 if sign < 0 else 0.0,
                )
            else:
                row, _ = pyra(dict(k=j), dict(q=[q[:, j]]), None)
            row.update(
                job=summary["job"],
                seal=seal,
                target=cfg["target"],
                seed=cfg["seed"],
                steps=summary["steps"],
                train_seconds=summary["wall"],
                tau=1.0,
            )
            base = scores[0] if scores else row
            row["gap_eV"] = row["E_eV"] - base["E_eV"]
            row["gap_error_meV"] = row["delta_meV"] - base["delta_meV"]
            scores.append(row)
            print(row["target"], j, row["F"], row["rho_meV"], row["gap_error_meV"], flush=True)
    judge.table(out / "progress.csv", trace)
    judge.table(out / "scores.csv", scores)
    dump(
        out / "judge.json",
        dict(job=os.environ["SLURM_JOB_ID"], scores=scores, seconds=perf_counter() - tic),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    evaluate(args.out, args.folders)
