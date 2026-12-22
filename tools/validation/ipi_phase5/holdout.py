"""Post-seal validation on raw rows outside a frozen training panel."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from ..ipi_phase4.judge import table
from .model import Vibronic
from .path import Panel
from .path import Path as MolecularPath
from .run import sha


@torch.no_grad()
def compare(folder):
    seal = json.loads((folder / "seal.json").read_text())
    if not all(sha(folder / k) == v for k, v in seal.items()):
        raise RuntimeError("calibration data changed")
    path = MolecularPath(folder.name)
    model = Vibronic(path, 12031)
    model.load_state_dict(torch.load(folder / "init.pt", map_location="cpu", weights_only=True))
    p = model.parameters_flat()
    # Use the first frozen direction only. No per-sample tuning.
    with torch.serialization.safe_globals(
        [import_module("numpy._core.multiarray").scalar, np.dtype, np.dtypes.Float64DType]
    ):
        record = torch.load(folder / "trial-0.125-00.pt", map_location="cpu", weights_only=True)
    ids, _ = path.draw(8192, np.random.default_rng([record["stream"], 0, 0]))
    drawn = np.unique(ids)
    neighbors = path.rows(drawn, 0.125).indices
    pool = np.union1d(drawn, neighbors)
    full = Panel.exact(path, "cpu").connect(0.125)
    reps, phase = path.canonical(np.arange(path.width))
    sampled, _ = path.canonical(pool)
    index = np.searchsorted(full.ids, reps)
    index[phase == 0] = 0
    labels = np.select(
        [
            np.isin(np.arange(path.width), drawn),
            np.isin(np.arange(path.width), neighbors),
            np.isin(reps, sampled),
        ],
        ["center", "neighbor", "symmetry"],
        default="unseen",
    )
    x, j, basis = model.evaluate(full.ids, True)
    assert j is not None and basis is not None
    d = record["d"]
    u = j @ torch.cat((basis.T @ d[: len(basis)], d[len(basis) :]))
    del j
    w = full.weight
    q = x / (w @ x.square()).sqrt()
    v = (u - q * ((w * q) @ u)) / (w @ x.square()).sqrt()

    def diff(sign):
        model.install(p + sign * 1e-5 * d)
        y = model.evaluate(full.ids)[0]
        return y / (w @ y.square()).sqrt()

    fd = (diff(1) - diff(-1)) / 2e-5

    def unpack(a):
        return (a.numpy()[index] * phase).reshape(400, -1)

    def act(a):
        return path.sector.Z @ path.sector.action((path.sector.Z.T @ a).ravel(), 0.125).reshape(
            path.sector.shape
        )

    dq = unpack(v)
    hq, hv = unpack(full.action(q)), unpack(full.action(v))
    z = unpack(q)
    energy = np.vdot(z, hq)
    defect = hq - energy * z + hv - energy * dq
    checks = {"Hq": (hq, act(z)), "Jd": (dq, unpack(fd)), "HJd": (hv, act(unpack(fd)))}
    for key in ("center", "neighbor", "symmetry", "unseen"):
        mask = (labels == key).reshape(400, -1)
        fields: dict = dict(
            target=folder.name,
            subset=key,
            count=int(mask.sum()),
            correction_norm=np.linalg.norm(dq[mask]),
            defect_fraction=(np.linalg.norm(defect[mask]) / np.linalg.norm(defect)) ** 2,
        )
        for name, (a, b) in checks.items():
            num = np.linalg.norm((a - b)[mask])
            den = np.linalg.norm(b[mask])
            fields[name + "_absolute"] = num
            fields[name + "_relative"] = num / den if den > 0 else None
        yield fields


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("folders", type=Path, nargs="+")
    args = ap.parse_args()
    table(args.out, [r for f in args.folders for r in compare(f)])
