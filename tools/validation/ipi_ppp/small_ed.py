"""Standalone four-site symmetry oracle. This script has no training imports."""

import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


def basis(n, k):
    return [tuple(int(i in occ) for i in range(n)) for occ in combinations(range(n), k)]


def electronic(n):
    spin = basis(n, n // 2)
    d = [x + y for x, y in product(spin, repeat=2)]
    plus = [x + y for x, y in product(basis(n, n // 2 + 1), basis(n, n // 2 - 1))]
    raise_spin = np.zeros((len(plus), len(d)))
    hops = np.zeros((n - 1, len(d), len(d)))
    for j, row in enumerate(d):
        for i in range(n):
            if row[i + n] and not row[i]:
                y = list(row)
                y[i], y[i + n] = 1, 0
                raise_spin[plus.index(tuple(y)), j] = (-1) ** sum(row[i + 1 : i + n])
        for i in range(n - 1):
            for offset in (0, n):
                a = i + offset
                if row[a] != row[a + 1]:
                    z = list(row)
                    z[a], z[a + 1] = z[a + 1], z[a]
                    hops[i, d.index(tuple(z)), j] = 1
    inv = np.eye(len(d))[[d.index(x[n - 1 :: -1] + x[: n - 1 : -1]) for x in d]]
    ph = np.eye(len(d))[[d.index(tuple(1 - j for j in x)) for x in d]]
    return np.asarray(d), hops, raise_spin, inv, ph


def small():
    n = 4
    cut = 2
    d, T, S, inversion, C = electronic(n)
    t = 2.539
    U = 10.06
    spring = 0.2 * np.sqrt(2.0)
    tg = np.sqrt(0.115 * np.pi * spring * t / 2)
    freq = np.array([0.2, spring, spring, 0.2])
    length = np.array([1.35, 1.46, 1.35])
    r = np.cumsum(
        np.array(
            [[0.0, 0.0], *[[x * np.sqrt(0.75), x * (-1) ** i * 0.5] for i, x in enumerate(length)]]
        ),
        axis=0,
    )
    dist = la.norm(r[:, None] - r, axis=2)
    V = U / np.hypot(1, dist * U / 14.397)
    np.fill_diagonal(V, 0.0)
    q = d[:, :n] + d[:, n:] - 1
    diag = U * ((d[:, :n] - 0.5) * (d[:, n:] - 0.5)).sum(1) + 0.5 * ((q @ V) * q).sum(1)
    y = list(product(range(cut + 1), repeat=n))
    P = np.eye(len(y))[[y.index(z[::-1]) for z in y]] * (1 - 2 * (np.sum(y, 1) % 2))
    b = np.diag(np.sqrt(np.arange(1, cut + 1)), 1)
    B = [
        np.kron(np.eye((cut + 1) ** i), np.kron(0.5 * (b + b.T), np.eye((cut + 1) ** (n - i - 1))))
        for i in range(n)
    ]

    def kron(a, b):
        return sp.kron(sp.csr_array(a), b, format="csr")

    eye = np.eye(len(d))
    Id = np.eye(len(y))
    h0 = kron(-t * T.sum(0), Id) + kron(eye, np.diag((np.asarray(y) + 0.5) @ freq))
    W = kron(np.diag(diag), Id)
    for i in range(n - 1):
        W = (
            W
            - tg * kron(T[i] - 2 * 0.602 * eye, B[i + 1] - B[i])
            - spring * kron(eye, B[i] @ B[i + 1])
        )
    data = {}
    dip = q @ r
    transition = None
    for sign in (1, -1):
        basis_s = la.null_space(np.vstack((S, C - sign * eye)))
        R = basis_s.T @ inversion @ basis_s
        R = np.kron(R, P)
        X = np.kron(basis_s, Id) @ la.eigh(sign * R, subset_by_value=(0.5, 1.5))[1]
        Y = h0 @ X
        Z = W @ X
        A = X.T @ Y
        D = X.T @ Z
        defect = max(la.norm(X @ A - Y), la.norm(X @ D - Z))
        assert defect < 1e-9
        prev = e = v = None
        steps = []
        for s in np.linspace(0, 1, 33):
            e, v = la.eigh(A + s * D, subset_by_index=(0, 7))
            dot = 1.0 if prev is None else abs(prev @ v[:, 0])
            prev = v[:, 0]
            steps.append([float(s), float(e[0]), float(e[1] - e[0]), float(dot)])
        assert e is not None and v is not None and prev is not None
        stats = dict(rank=X.shape[1], steps=steps, defect=float(defect))
        if sign == 1:
            transition = np.repeat(dip, len(y), axis=0) * (X @ prev)[:, None]
        else:
            assert transition is not None
            stats.update(
                longitudinal=((v.T @ (X.T @ transition))[:, 0] ** 2).tolist(),
                energies=e.tolist(),
                strengths=((v.T @ (X.T @ transition)) ** 2).sum(1).tolist(),
            )
        data[str(sign)] = stats
        print(
            sign,
            X.shape[1],
            min(x[2] for x in steps),
            min(x[3] for x in steps),
            e[0],
            stats.get("strengths"),
        )
    return data


if __name__ == "__main__":
    Path("logs/ipi_ppp_repair/ed4-axis.json").write_text(json.dumps(small()))
