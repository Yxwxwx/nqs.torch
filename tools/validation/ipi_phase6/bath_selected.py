"""Offline selected vibrational CI for a single flipping mode and two surfaces.

This reference uses no trained amplitudes. Retain low free products from the
first surface even if their oscillator degree exceeds the initial CI cutoff.
Accumulate all contributions to a discarded configuration before measuring
the exterior residual. Charge omitted local matrix elements to an explicit
operator-norm bound.
"""

import argparse
import json
import os
import time
from heapq import heappop, heappush
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse

from .bath_ci import local, solve_sparse


def keys(x):
    """Fixed-width string keys. Trailing zeros are restored at the original width."""
    return np.ascontiguousarray(x).view(f"S{x.shape[1]}").ravel().tolist()


def seed_rows(h, degree, protected):
    n, levels = h.shape[1:3]
    if not 0 <= degree < levels <= 256 or protected < 0:
        raise ValueError("invalid local or seed cutoff")
    x = (
        np.diff(np.array(list(combinations(range(n + degree), n))), axis=1, prepend=-1).astype(
            np.int64
        )
        - 1
    )
    # On S1 the active occupation is odd. All other modes are sorted in
    # ascending local energy. The frontier only stores the next few products.
    energies = np.diagonal(h[0], axis1=1, axis2=2)
    start = (1,) + (0,) * (n - 1)
    order = np.arange(n)
    heap = [(float(energies[order, start].sum()), start)]
    seen = {start}
    rows = []
    while heap and len(rows) < protected:
        _, row = heappop(heap)
        rows.append(row)
        for j, k in enumerate(row):
            u = k + (2 if j == 0 else 1)
            y = (*row[:j], u, *row[j + 1 :])
            if u < levels and y not in seen:
                seen.add(y)
                heappush(heap, (float(energies[order, y].sum()), y))
    if rows:
        x = np.concatenate([x, np.asarray(rows)])
    return np.unique(x.astype(np.uint8), axis=0)


def assemble(rows, h, v, tau, *, threshold=1e-10):
    """Return projected H, exterior rows and couplings, plus omitted norm in eV."""
    if not (0 <= tau <= 1 and 0 < threshold < 1 and rows.dtype == np.uint8 and len(rows)):
        raise ValueError("invalid cutoff, coupling or occupation table")
    n = rows.shape[1]
    if n != h.shape[1] or rows.max() >= h.shape[2]:
        raise ValueError("incompatible occupation encoding")
    side = 1 - rows[:, 0] % 2
    diag = (2.0 * side - 1) * 0.46165 + h[side[:, None], np.arange(n), rows, rows].sum(1)
    index = dict(zip(keys(rows), range(len(rows)), strict=True))
    if len(index) != len(rows):
        raise ValueError("duplicate configurations")
    ix = index.setdefault
    rr = []
    cc = []
    vv = []
    upper = np.flatnonzero(side)
    dropped = 0.0
    for j in range(n):
        # Only the active mode flips the surface. All remaining S1 terms
        # are diagonal up to local diagonalization roundoff.
        s = upper if j else np.arange(len(rows))
        op = h[1, j] if j else tau * v
        cut = (op + op.T) / 2
        np.fill_diagonal(cut, 0)
        cut[abs(cut) < threshold] = 0
        remainder = op - cut
        if j:
            np.fill_diagonal(remainder, 0)
        dropped += np.linalg.norm(remainder, 2)
        dropped += np.linalg.norm(h[0, j] - np.diag(h[0, j].diagonal()), 2)
        if not j:
            dropped += np.linalg.norm(h[1, j] - np.diag(h[1, j].diagonal()), 2)
        i, k = np.nonzero(cut)
        for a in np.unique(i):
            b = k[i == a]
            src = s[rows[s, j] == a]
            if not len(src):
                continue
            z = np.repeat(rows[src], len(b), axis=0)
            z[:, j] = np.tile(b, len(src))
            dst = np.fromiter((ix(key, len(index)) for key in keys(z)), np.int32, count=len(z))
            rr.append(dst)
            cc.append(np.repeat(src, len(b)))
            vv.append(np.tile(cut[a, b], len(src)))
    shape = (len(index), len(rows))
    if rr:
        panel = sparse.coo_matrix(
            (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=shape
        ).tocsr()
    else:
        panel = sparse.csr_matrix(shape)
    matrix = panel[: len(rows)] + sparse.diags(diag)
    shell = np.asarray(list(index)[len(rows) :], dtype=f"S{n}").view(np.uint8).reshape(-1, n)
    return matrix, shell, panel[len(rows) :], float(dropped)


def run(n, levels, k, tau, dest, iterations):
    if not (4 <= n <= 24 and 4 <= levels <= 256 and 0 < k < 128 and iterations > 0):
        raise ValueError("invalid selected CI problem")
    tic = time.perf_counter()
    h, v, rot = local(n, levels)
    x = seed_rows(h, 3, 4 * (k + 2))
    dest.mkdir(exist_ok=False)
    with (dest / "trace.jsonl").open("x") as out:
        for it in range(iterations):
            mat, shell, ext, bound = assemble(x, h, v, tau)
            e, y = solve_sparse(
                mat,
                k=k + 2,
                which="SA",
                tol=1e-11,
                v0=np.random.default_rng(12117).normal(size=len(x)),
            )
            order = np.argsort(e)
            e = e[order]
            y = y[:, order]
            take = [0, k]
            q = y[:, take]
            res = ext @ q
            err = (
                np.hypot(np.linalg.norm(mat @ q - q * e[take], axis=0), np.linalg.norm(res, axis=0))
                + bound
            )
            score = np.abs(res).max(1)
            neighbors = []
            for j in range(1, k + 2):
                tail = ext @ y[:, j]
                neighbors.append(
                    float(
                        1000
                        * (
                            np.hypot(
                                np.linalg.norm(mat @ y[:, j] - e[j] * y[:, j]), np.linalg.norm(tail)
                            )
                            + bound
                        )
                    )
                )
                if j != k:
                    score = np.maximum(score, (0.05 if it < 6 else 0.005) * abs(tail))
            info = dict(
                n=n,
                levels=levels,
                k=k,
                it=it,
                tau=tau,
                job=os.environ["SLURM_JOB_ID"],
                dim=len(x),
                external=len(shell),
                error_meV=(err * 1000).tolist(),
                other_meV=neighbors,
                drop_eV=bound,
                energies=e.tolist(),
                elapsed=time.perf_counter() - tic,
            )
            print(json.dumps(info, allow_nan=False), file=out, flush=True)
            print(it, len(x), len(shell), e[take], err * 1e3, bound, info["elapsed"], flush=True)
            if err.max() < 4e-5 or it == iterations - 1 or len(shell) == 0:
                np.savez_compressed(
                    dest / f"{it}-{tau}.npz", rows=x, amplitudes=q, rotation=rot, e=e
                )
                return
            m = min(len(shell), max(2000, len(x) // 2), 60000)
            take = np.argpartition(-score, m - 1)[:m]
            x = np.concatenate([x, shell[take]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("levels", type=int)
    p.add_argument("k", type=int)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=14)
    run(**vars(p.parse_args()))
