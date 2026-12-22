"""Offline Phase IV oracles. No training process imports this module."""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

from ..ipi_phase4.common import reference

solve_sparse: Callable = eigsh


def run(name, out):
    out.mkdir(parents=True, exist_ok=False)
    if name == "bedt":
        op = reference("bedt")
        data = op.basis("39", 24)
        for sign in (1, -1):
            for t in (0.0, 0.5, 1.0):
                e, u = op.levels(data, 0.37 - 0.07 * t, t, sign, 20)
                np.savez(out / f"{sign}-{t}.npz", e=e, u=u)
                print(sign, t, e[0 if sign == 1 else 16])
    elif name == "ppp":
        op = reference("polyene")

        def emit(cut, sign, k, e, q, *_):
            np.savez(out / f"{cut}-{sign}-{k}.npz", e=e, q=q)

        for cut in (1, 2):
            lines, meta = op.calc(cut, emit)
            print(json.dumps(dict(lines=lines, meta=meta)))
    elif name == "pyra":
        op = reference("pyrazine")
        for cut in (16, 24, 28):
            h, v, side = op.setup(cut)
            for t in (0.33536, 0.34078, 1.0):
                a = h + t * v
                e, u = solve_sparse(
                    a,
                    k=22,
                    which="SA",
                    tol=1e-12,
                    v0=np.random.default_rng(637).normal(size=len(side)),
                )
                residual = np.linalg.norm(a @ u - u * e, axis=0)
                assert residual.max() < 1e-9
                print(cut, t, e[[0, 6, 9, 18]], residual.max())
                np.savez(out / f"{cut}-{t}.npz", e=e, u=u, residual=residual, side=side)
    else:
        raise ValueError(name)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
