"""Input identity, development fixtures and recording. No eigenvector access."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from nqs_torch.driver import IPIBranch, IPICluster, MolecularPath
from nqs_torch.gradient._amplitude import RealParameterLayout

# The workload changes with space. No model or solver branches on a molecule.
PANELS = {6: (32, 16, 6, 24), 9: (192, 96, 46, 288), "single": (64, 32, 15, 64)}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_problem(directory, suite, *, single_column=False):
    file = Path(directory) / (suite + ".npz")
    manifest = json.loads(file.with_suffix(".json").read_text())
    if manifest["sha256"] != fingerprint(file):
        raise ValueError("integral digest mismatch")
    with np.load(file) as f:
        path = MolecularPath(
            eps=f["eps"], ne=f["ne"], c0=f["c0"], h1e=f["h"], g2e=f["g"], ecore=f["ecore"]
        )
    if suite in ("DI", "TIa", "TIb"):
        target = IPIBranch((1, 3, 3, 0, 1, 0), 8)
        return path, target, PANELS["single"]
    return (
        path,
        IPICluster(path.first_shell(), (3,) if single_column else (1, 2, 3)),
        PANELS[len(path.eps)],
    )


def tensor_identity(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def native(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def json_line(record):
    return json.dumps(record, default=native, allow_nan=False, sort_keys=True)


def save(file, value):
    temp = file.with_suffix(".tmp")
    temp.write_text(json_line(value) + "\n")
    temp.replace(file)


def write_theta(file, model):
    theta = RealParameterLayout(model).pack_parameters()
    with file.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, theta.cpu().numpy(), allow_pickle=False)
    file.with_suffix(".tmp").replace(file)
    return tensor_identity(theta)


@torch.no_grad()
def restore_theta(model, file):
    layout = RealParameterLayout(model)
    value = torch.from_numpy(np.load(file, allow_pickle=False))
    if not torch.isfinite(value).all() or value.numel() != layout.n_parameters:
        raise ValueError("invalid frozen parameters")
    for p, x in zip(layout.parameters, layout.unflatten(value), strict=True):
        p.copy_(x)


def dev_case(suite, seed, *, second=True):
    if suite not in {"DI", "D6", "D9"} or seed not in (1801, 1802):
        raise ValueError("development only")
    path, target, settings = read_problem(Path(os.environ["IPI_INPUT"]) / "integrals", suite)
    support = path.prepare(target, second_order=second)
    n, k, _, m = settings
    sampler = support.sampling(n, first=k, capacity=m)
    driver = support.driver(
        sampler, seed=seed, floor=0.02, rcond=1e-6 if isinstance(target, IPIBranch) else 1e-3
    )
    return support, settings, driver
