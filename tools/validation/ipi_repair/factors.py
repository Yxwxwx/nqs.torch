"""Separable operators in orthonormal electron and vibration coordinates. Energies in eV."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.linalg import norm

from ..ipi_phase4.common import reference
from ..ipi_phase5.path import Path


@dataclass
class Factors:
    occ: np.ndarray
    u: np.ndarray
    f: np.ndarray
    electronic: dict
    reverse: np.ndarray
    phase: np.ndarray
    h0: object
    terms: list
    witnesses: np.ndarray
    index: int
    tolerance: float
    path: Path | None = None

    def parity(self, x, p):
        return (x + p * self.phase[:, None] * x[self.reverse]) / 2

    def operators(self, t):
        for a, b, weight, rate in self.terms:
            yield a, b, weight + t * rate

    def physical(self, u, v):
        if self.path is not None:
            return self.path.Z @ u @ v.T
        return (u @ v.T).sum(0)

    def observe(self, u, v, t):
        a, b = [], []
        for left, right, m in self.operators(t):
            a.append(m * (left @ u))
            b.append(right @ v)
        a, b = np.column_stack(a), np.column_stack(b)
        e = ((u.T @ a) * (v.T @ b)).sum()
        A = np.column_stack([a, -e * u])
        B = np.column_stack([b, v])
        # QR after subtracting amplitudes, not a difference of second moments.
        ar, br = np.linalg.qr(A, mode="r"), np.linalg.qr(B, mode="r")
        return e, norm(ar @ br.T), A, B


def peierls(tag):
    path = Path(tag)
    s = path.sector
    eig, vec = np.linalg.eigh(s.J.toarray())
    blocks = {p: vec[:, eig * path.sign * p > 0] for p in (1, -1)}
    terms = [(s.h, sp.eye(path.n), 1.0, 0.0), (sp.eye(len(eig)), s.hp, 1.0, 0.0)]
    terms.extend((a, b, 0.0, 1.0) for a, b in zip(s.bonds, s.vib, strict=True))
    return Factors(
        path.occ,
        s.U[:, 0],
        path.f,
        blocks,
        s.rp,
        s.phase,
        s.hp,
        terms,
        path.witness,
        path.k,
        0.004,
        path,
    )


def surfaces(n, h, v, phase, start, k, tol):
    # Each allowed phonon occupation fixes its electronic surface.
    size = len(n)
    f = np.zeros(size)
    f[start] = 1
    eye = np.eye(2)
    phase = phase * phase[start]
    blocks = {1: eye[:, :1], -1: eye[:, 1:]}
    # Keep low uncoupled witness occupations for inertia. No interacting eigenvectors.
    ids = np.argsort(h.diagonal())[: max(32, k + 6)]
    if start not in ids:
        ids = np.r_[ids, start]
    witnesses = np.zeros((size, len(ids)))
    witnesses[ids, np.arange(len(ids))] = 1
    terms = []
    for op, weight, rate in [(h, 1.0, 0.0), (v, 0.0, 1.0)]:
        for parity, left in [(1, eye), (-1, eye[::-1])]:
            coo = op.tocoo()
            mask = phase[coo.row] * phase[coo.col] == parity
            if np.any(mask):
                b = sp.csr_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=h.shape)
                terms.append((left, b, weight, rate))
    return Factors(
        n,
        eye[:, 0],
        f,
        blocks,
        np.arange(size),
        phase,
        sp.diags(h.diagonal()),
        terms,
        witnesses,
        k,
        tol,
    )


def dimer(tag):
    n = np.indices((24, 24)).reshape(2, -1).T
    d, p, v = reference("bedt").basis("39", 24)
    sign = 1 if tag == "gs" else -1
    h = sp.diags(d - sign * 0.37 * p)
    k = int(sum(h.diagonal() < h.diagonal()[0]))
    assert k == (0 if sign == 1 else 16)
    return surfaces(n, h, sp.csr_matrix(v) + sp.diags(sign * 0.07 * p), p, 0, k, 5e-5)


def four_mode(tag):
    k = int(tag)
    n, h, v = reference("pyra4").operators(16)
    low = np.flatnonzero(n[:, 0] % 2)
    start = low[np.argsort(h.diagonal()[low])[k]]
    return surfaces(n, h, v, (-1) ** n[:, 0], start, k, 1e-4)


FACTORIES = {"ppp": peierls, "bedt": dimer, "pyra": four_mode}
