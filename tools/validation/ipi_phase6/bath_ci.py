"""Offline finite-oscillator CI. Keep the entire one-hop exterior for residuals."""

import argparse
import importlib.util
import json
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

solve_sparse: Callable = eigsh


def data():
    path = Path(__file__).resolve().parents[3] / "plan/ipi-phase6/probes/pyra/pyra_response.py"
    spec = importlib.util.spec_from_file_location("linear_bath", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FREQ, module.KAPPA


def local(n, levels):
    freq, kappa = data()
    q = np.diag(np.sqrt(np.arange(1, levels) / 2), 1)
    q += q.T
    h = np.array(freq[:n])[:, None, None] * np.diag(0.5 + np.arange(levels))
    h = h[None] + np.array(kappa)[:, :n, None, None] * q
    _, rotation = np.linalg.eigh(h[0])
    rot = rotation.transpose(0, 2, 1)
    return rot @ h @ rotation, 0.1825 * rot[0] @ q @ rotation[0], rotation


def fibers(rows, degree):
    # All strings differing in just one occupation form a prefix of that local basis.
    for j in range(rows.shape[1]):
        others = np.delete(rows, j, axis=1)
        _, inv, count = np.unique(others, axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(inv * (degree + 1) + rows[:, j])
        start = count.cumsum() - count
        for width in np.unique(count):
            ids = order[start[count == width, None] + np.arange(width)]
            assert (rows[ids, j] == np.arange(width)).all()
            for s in (0, 1):
                subset = ids[1 - rows[ids[:, 0], 0] % 2 == s]
                if len(subset):
                    yield j, s, subset


def vci(n, levels, degree, tau, k):
    if degree >= levels:
        raise ValueError("total excitation cutoff must be below local dimension")
    h, v, u = local(n, levels)
    rows = (
        np.diff(np.array(list(combinations(range(n + degree), n))), axis=1, prepend=-1).astype(
            np.int64
        )
        - 1
    )
    side = 1 - rows[:, 0] % 2
    blocks = list(fibers(rows, degree))
    a, b, c = [], [], []
    for j, s, idx in blocks:
        size = idx.shape[1]
        op = h[s, j] + (tau * v if j == 0 else 0.0)
        i, j_col = np.nonzero(op[:size, :size])
        a.append(idx[:, i].ravel())
        b.append(idx[:, j_col].ravel())
        c.append(np.tile(op[i, j_col], len(idx)))
    mat = sp.coo_matrix(
        (np.concatenate(c), (np.concatenate(a), np.concatenate(b))), shape=(len(rows),) * 2
    ).tocsr()
    mat += sp.diags(0.46165 * (2 * side - 1))
    e, y = solve_sparse(
        mat, k=k + 2, which="SA", tol=1.0e-12, v0=np.random.default_rng(9124).normal(size=len(rows))
    )
    keep = sorted({0, k})
    q = y[:, keep]
    inner = np.linalg.norm(mat @ q - q * e[keep], axis=0)
    outside = np.zeros(len(keep))
    # Different modes can scatter to the same omitted state. Sum before squaring.
    for increment in range(1, levels):
        shell = {}
        for j, s, idx in blocks:
            dst = idx.shape[1] + increment - 1
            if dst >= levels:
                continue
            op = h[s, j] + (tau * v if j == 0 else 0.0)
            value = op[dst, : idx.shape[1]] @ q[idx]
            if dst > degree:
                outside += (value**2).sum(0)
                continue
            key = rows[idx[:, 0]].astype("uint8")
            key[:, j] = dst
            for x, z in zip(key, value, strict=True):
                key_bytes = x.tobytes()
                shell[key_bytes] = shell.get(key_bytes, 0.0) + z
        if shell:
            outside += (np.array(list(shell.values())) ** 2).sum(0)
    condon = np.prod(u[np.arange(n), 0, rows], axis=1) * (side == 1)
    summary = dict(
        n=n,
        levels=levels,
        degree=degree,
        tau=tau,
        dim=len(rows),
        indices=keep,
        roots=e.tolist(),
        inner=inner.tolist(),
        exterior_meV=(1000 * np.sqrt(outside)).tolist(),
        S2=(q[side == 1] ** 2).sum(0).tolist(),
        condon=((condon @ q) ** 2).tolist(),
    )
    return summary, dict(rows=rows, rotation=u, amplitudes=q, e=e)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("levels", type=int)
    p.add_argument("k", type=int)
    p.add_argument("degrees", type=int, nargs="+")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for degree in args.degrees:
        for tau in (0.0, 0.5, 1.0):
            result, arrays = vci(args.n, args.levels, degree, tau, args.k)
            print(json.dumps(result), flush=True)
            np.savez_compressed(
                args.out / f"{degree}-{tau}.npz",
                rows=arrays["rows"],
                rotation=arrays["rotation"],
                amplitudes=arrays["amplitudes"],
                e=arrays["e"],
            )
