"""Single-column validation helpers. The frozen development pack is never an output path."""

import hashlib
import importlib
import json
import os
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch.gradient._ipi import IPILinearSystem
from nqs_torch.optimizer import IPISolver

HERE = Path(__file__).resolve().parent
PACK = HERE.parents[2] / "plan/ipi-phase4"
SPEC = json.loads((HERE / "protocol.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(name):
    # The standalone baseline uses sibling imports. Refuse a shadowed or modified module.
    if str(PACK) not in sys.path:
        sums = (PACK / "SHA256SUMS").read_text().splitlines()
        for entry in sums:
            sha, filename = entry.split(maxsplit=1)
            if filename.endswith(".py") and sha != digest(PACK / filename):
                raise ValueError(filename)
        sys.path.insert(0, str(PACK))
    mod = importlib.import_module(name)
    if not mod.__file__ or Path(mod.__file__).resolve().parent != PACK:
        raise ImportError(name)
    return mod


def dump(path, data):
    def scalar(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x.item()

    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, default=scalar, indent=1)


def measure(q, hq):
    energy = q @ hq
    return dict(E_eV=energy, rho_meV=1e3 * np.linalg.norm(hq - energy * q))


def solve(t, b, r, cutoff, exact=True) -> tuple[np.ndarray, dict]:
    system = IPILinearSystem(*(torch.as_tensor(x) for x in (t, b, r)), exact=exact)
    result = IPISolver(rcond=cutoff).solve(system)
    info = result.diagnostics
    vals = info.get("spectrum", torch.empty(0))
    return -result.direction.numpy(), dict(
        rank=info["effective_rank"],
        defect=result.residual,
        near_zero=int((vals.abs() <= info.get("cutoff", 0)).sum()),
        negative=int(info["negative_curvatures"]) if "negative_curvatures" in info else None,
        displacement=float(info["linear_displacement"]),
    )


class Record:
    """Persist complete, immutable per-trajectory evidence before invoking an eigensolver."""

    def __init__(self, folder, system, seed, arm, target):
        self.start = perf_counter()
        self.path = Path(folder) / system / str(seed) / arm / target
        self.path.mkdir(parents=True, exist_ok=False)
        self.meta: dict = dict(
            system=system,
            seed=seed,
            arm=arm,
            target=target,
            job=os.environ["SLURM_JOB_ID"],
            host=platform.node(),
            cpu=Path("/proc/cpuinfo").read_text().split("model name")[1].splitlines()[0],
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            protocol=digest(HERE / "protocol.json"),
            pack=digest(PACK / "SHA256SUMS"),
            scripts={p.name: digest(p) for p in HERE.glob("*.py")},
        )
        self.events = []
        self.arrays = {}

    def log(self, **fields):
        self.events.append(dict(seconds=perf_counter() - self.start, **fields))

    def snapshot(self, **values):
        for k, x in values.items():
            self.arrays.setdefault(k, []).append(np.array(x, copy=True))

    def finish(self, tau, **info):
        seconds = perf_counter() - self.start
        np.savez(self.path / "state.npz", **self.arrays)
        dump(self.path / "steps.json", self.events)
        self.meta.update(
            tau=tau,
            endpoint=tau == 1,
            seconds=seconds,
            peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            **info,
        )
        dump(self.path / "run.json", self.meta)
        dump(
            self.path / "seal.json", {p.name: digest(p) for p in self.path.iterdir() if p.is_file()}
        )
        print(self.path, tau, round(seconds, 3), flush=True)


def verify(path):
    seal = json.loads((path / "seal.json").read_text())
    if not {"state.npz", "steps.json", "run.json"} <= seal.keys() or any(
        digest(path / f) != sha for f, sha in seal.items()
    ):
        raise ValueError(f"invalid seal: {path}")
    return json.loads((path / "run.json").read_text())
