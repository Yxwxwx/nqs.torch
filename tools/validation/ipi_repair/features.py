"""Operator-generated, parity-resolved vibrational directions."""

from itertools import combinations_with_replacement
from typing import Callable

import numpy as np
import scipy.sparse as sp
from numpy.linalg import norm


def image(x, tol=1e-10):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > max(1e-12, tol * s.max(initial=0))]


def remove(a, x):
    for _ in range(2):
        x = x - a @ (a.T.conj() @ x)
    return x


def displacements(f, hp, modes, levels):
    diags: Callable = sp.diags
    op = diags([np.sqrt(np.arange(1, levels)) / 2] * 2, [-1, 1])
    ops = [
        sp.kron(sp.eye(levels**j), sp.kron(op, sp.eye(levels ** (modes - j - 1))), format="csr")
        for j in range(modes)
    ]
    hf = hp @ f
    e = f @ hf
    ds, ks = [f], []
    for degree in range(1, 5):
        for ids in combinations_with_replacement(range(modes), degree):
            if max(ids.count(i) for i in ids) >= levels:
                continue
            y, z = f, hf
            for j in ids:
                y, z = ops[j] @ y, ops[j] @ z
            ds.append(y)
            if degree <= 3:
                ks.append(hp @ y - z)
    return np.column_stack(ds), np.column_stack(ks), norm(hf - e * f)


def choose(pool, old, residual, count):
    """Greedy normalized residual overlap, twice reorthogonalized."""
    cur = remove(old, pool)
    chosen = []
    for _ in range(count):
        length = norm(cur, axis=0)
        if not np.any(length > 1e-10):
            break
        z = cur / np.where(length > 1e-10, length, np.inf)
        b = z[:, np.argmax(norm(residual @ z, axis=0))]
        chosen.append(b)
        cur = remove(b[:, None], cur)
    return np.column_stack(chosen) if chosen else pool[:, :0]


def split(s, x, p):
    return (x + p * s.phase[:, None] * x[s.rp]) / 2
