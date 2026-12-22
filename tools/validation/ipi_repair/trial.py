"""Run and seal. Run the independent judge only on closed trials."""

import json
import os
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from ..ipi_phase4.common import digest
from .factors import FACTORIES
from .iterate import Controller


def run(base, system, target, arm, seed):
    if arm not in ("static", "dynamic", "linear", "thin"):
        raise ValueError("unknown electronic or frame control")
    tic = perf_counter()
    out = Path(base) / f"{arm}-{seed}" / f"{system}-{target}"
    out.mkdir(exist_ok=False, parents=True)
    problem = FACTORIES[system](target)
    calc = Controller(
        problem, int(seed), arm != "static", width=2 if arm == "thin" else 4, linear=arm == "linear"
    )
    record(calc, out, system, target, arm, seed, tic)


def record(calc, out, system, target, arm, seed, tic, **settings):
    """Save accepted factors once, and retain the cost of every rejected attempt."""
    problem = calc.sys
    t = calc.run()
    np.save(out / "frame.npy", calc.last_frame)
    for i, (tau, x, count) in enumerate(calc.history):
        V = calc.last_frame[:, :count]
        assert np.linalg.norm(x.v - V @ (V.T @ x.v)) < 1e-9
        np.savez(
            out / f"point-{i:03d}.npz",
            tau=tau,
            params=np.stack(x.params),
            u=x.u,
            v=x.v,
            signs=x.signs,
            columns=count,
            coefficients=V.T @ x.v,
            spectrum=np.linalg.svd(x.u, compute_uv=False),
        )
    if problem.path is not None:
        np.savez(out / "basis.npz", Z=problem.path.Z)
    meta = dict(
        **settings,
        t=t,
        system=system,
        target=target,
        arm=arm,
        seed=int(seed),
        cost=calc.cost,
        logs=calc.logs,
        wall=perf_counter() - tic,
        job=os.environ.get("SLURM_JOB_ID"),
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            node=platform.node(),
        ),
        active_coefficients=sum(
            (np.linalg.norm(problem.parity(calc.last_frame, p), axis=0) > 0.5).sum()
            for p in calc.history[-1][1].signs
        ),
        code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        params=sum(len(a.init) for a in calc.net.heads),
    )
    (out / "trial.json").write_text(json.dumps(meta, default=lambda x: x.item(), allow_nan=False))
    (out / "seal.json").write_text(json.dumps({f.name: digest(f) for f in out.iterdir()}))
    print(out, t, calc.cost, calc.logs[-1]["rho"], meta["wall"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
