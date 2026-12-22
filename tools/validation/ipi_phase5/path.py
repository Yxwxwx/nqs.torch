"""PPP–Peierls factors and on-demand bra rows in alpha-then-beta order."""

from typing import Callable

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import eigsh

from ..ipi_phase4.common import reference

TARGETS = {"opt1": (-1, 1), "gs": (1, 0), "opt0": (-1, 0)}


class Path:
    def __init__(self, target, centered=True, nmax=2):
        self.sign, self.k = sign, k = TARGETS[target]
        sector = reference("ppp4").Sector(nmax, sign)
        h, hopping, self.ph, self.swap, self.dx = reference("polyene").electrons()
        self.n = sector.shape[1]
        self.occ = np.indices((nmax + 1,) * 6).reshape(6, -1).T.copy()
        self.rev, self.rp, self.parity = sector.rev, sector.rp.copy(), sector.phase
        self.u = sector.Z @ sector.U[:, 0]
        self.Z = sector.Z.toarray()
        self.beta = np.array([self.u @ (op @ self.u) for op in hopping])
        if not centered:
            self.beta.fill(0)
        if np.linalg.norm(self.beta - self.beta[::-1]) > 1e-10:
            raise ArithmeticError("inconsistent mean bond order")
        shift = sp.csr_matrix(sector.hp.shape)
        for b, v in zip(self.beta, sector.vib, strict=True):
            shift += b * v
        hp = sector.hp + shift
        if centered:
            sector.hp = hp
            sector.bonds = [
                op - b * sp.eye(op.shape[0]) for op, b in zip(sector.bonds, self.beta, strict=True)
            ]
            eigensolve: Callable = eigsh
            sector.ep, sector.V = eigensolve(
                hp, k=8, which="SA", tol=1e-13, v0=np.random.default_rng(239).normal(size=self.n)
            )
            sector.pp = sector.phase @ (sector.V * sector.V[sector.rp])
        self.sector = sector
        allowed = np.flatnonzero(sector.pp > 0.99999)
        if len(allowed) < k + 2 or np.min(np.abs(sector.pp)) < 0.99999:
            raise ArithmeticError("ambiguous phonon parity")
        energies = sector.ep[allowed]
        if (
            np.min(np.diff(energies[: k + 2])) < 1e-9
            or energies[k] - sector.ep[0] >= sector.ee[1] - sector.ee[0] - 1e-9
        ):
            raise ArithmeticError("uncoupled root not isolated")
        self.f = sector.V[:, allowed[k]].copy()
        self.witness = sector.V[:, allowed[: k + 2]]
        self.Y = np.column_stack([v @ self.f for v in sector.vib])
        self.Y /= np.linalg.norm(self.Y, axis=0)
        self.envelope = np.sqrt(0.99 * self.f**2 + 0.01 / self.n)
        self.e0 = float(sector.ee[0] + energies[k])
        # H(t) = He + Hp_raw + (1-t) shift + t sum(T_j V_j).
        # No cancellation in the physical endpoint and no second factor of t*g.
        self.h = h.tocsr()
        self.hp = (hp - shift).tocsr()
        self.shift = shift.tocsr()
        self.bonds = [op.tocsr() for op in hopping]
        self.source = np.column_stack(
            [op @ self.u - b * self.u for op, b in zip(self.bonds, self.beta, strict=True)]
        )
        self.width = self.n * 400

    def canonical(self, ids):
        """Signed orbit representative. Stabilizers with opposite characters force a node."""
        i, j = divmod(ids, self.n)
        a = np.minimum(i, self.swap[i])
        b = np.minimum(self.ph[i], self.swap[self.ph[i]])
        c = np.minimum(self.rev[i], self.swap[self.rev[i]])
        d = np.minimum(self.ph[self.rev[i]], self.swap[self.ph[self.rev[i]]])
        rows = np.stack(
            (a * self.n + j, b * self.n + j, c * self.n + self.rp[j], d * self.n + self.rp[j])
        )
        first = rows.min(0)
        p = self.parity[j]
        chars = np.stack((np.ones_like(p), np.full_like(p, self.sign), self.sign * p, p))
        stabilizer = rows == first
        return first, np.sign(np.sum(chars * stabilizer, axis=0))

    def rows(self, ids, tau):
        """Sparse H factors restricted only on the bra side, including diagonal and nodes."""
        i, j = divmod(ids, self.n)
        h = self.h[i].tocoo()
        v = (self.hp + (1 - tau) * self.shift)[j].tocoo()
        row = [h.row, v.row]
        col = [h.col * self.n + j[h.row], i[v.row] * self.n + v.col]
        value = [h.data, v.data]
        if tau:
            for t, b in zip(self.bonds, self.sector.vib, strict=True):
                e = t[i].tocoo()
                y = b[j[e.row]].tocoo()
                row.append(e.row[y.row])
                col.append(e.col[y.row] * self.n + y.col)
                value.append(tau * e.data[y.row] * y.data)
        mat = sp.csr_matrix(
            (np.concatenate(value), (np.concatenate(row), np.concatenate(col))),
            shape=(len(ids), self.width),
        )
        mat.eliminate_zeros()
        return mat

    def draw(self, n, rng, kind="factor"):
        """IID draws. Evaluate the full mixture density at each sampled pair only."""
        a = np.full(400, 1 / 400)
        b = np.full(self.n, 1 / self.n)
        pu, pf, py = self.u**2, self.f**2, self.Y.T**2
        ell = (self.Z**2).sum(1) / self.Z.shape[1]
        if kind == "factor":
            parts = [(0.1, a, b), (0.1, pu, pf), (0.2, ell, py.mean(0)), (0.1, ell, pf)]
            for source, y in zip(self.source.T, py, strict=True):
                norm = source @ source
                parts.append((0.1, source**2 / norm, y) if norm > 0 else (0.1, a, b))
        elif kind == "anchor":
            parts = [(0.9, pu, pf), (0.1, a, b)]
        elif kind == "floor":
            parts = [(0.4, pu, pf), (0.3, pu, py.mean(0)), (0.3, a, b)]
        else:
            raise ValueError(kind)
        g = rng.choice(len(parts), size=n, p=[w for w, _, _ in parts])
        i, j = np.empty_like(g), np.empty_like(g)
        for k, (_, p, v) in enumerate(parts):
            take = g == k
            i[take] = rng.choice(len(p), take.sum(), p=p)
            j[take] = rng.choice(len(v), take.sum(), p=v)
        prob = sum(w * p[i] * v[j] for w, p, v in parts)
        return i * self.n + j, 1 / (n * prob)


class Panel:
    """Compress signed replicas after drawing, with weights on centers only."""

    def __init__(self, path, ids, weights, device):
        self.path = path
        self.tau = None
        self.delta = 0.0
        self.draws = len(ids)
        self.distinct = len(np.unique(ids))
        canonical, sign = path.canonical(ids)
        # At a symmetry-enforced node both q and Hq vanish. Ordinary nodes stay.
        self.ids, inverse = np.unique(canonical[sign != 0], return_inverse=True)
        w = np.bincount(inverse, weights=weights[sign != 0])
        self.weight = torch.as_tensor(w, device=device)
        self.device = device
        self.stats = dict(
            draws=len(ids),
            distinct=self.distinct,
            centers=len(w),
            max_weight=float(w.max() / w.sum()),
            ess=float(w.sum() ** 2 / (w @ w)),
            forced_nodes=int((sign == 0).sum()),
        )

    @classmethod
    def exact(cls, path, device):
        return cls(path, np.arange(path.width), np.ones(path.width), device)

    def connect(self, tau):
        h = self.path.rows(self.ids, tau)
        self.stats.update(edges=h.nnz, union=len(np.union1d(h.indices, self.ids)))
        raw, inv = np.unique(h.indices, return_inverse=True)
        rep, phase = self.path.canonical(raw)
        self.union = np.union1d(self.ids, rep[phase != 0])
        self.index = torch.as_tensor(np.searchsorted(self.union, self.ids), device=self.device)
        col = np.searchsorted(self.union, rep)
        col[phase == 0] = 0
        restricted = sp.csr_matrix(
            (h.data * phase[inv], col[inv], h.indptr), shape=(len(self.ids), len(self.union))
        )
        restricted.sum_duplicates()
        restricted.eliminate_zeros()
        self.stats["evaluated"] = len(self.union)
        self.operator = torch.sparse_csr_tensor(
            torch.as_tensor(restricted.indptr, device=self.device),
            torch.as_tensor(restricted.indices, device=self.device),
            torch.as_tensor(restricted.data, device=self.device),
            size=restricted.shape,
            check_invariants=True,
        )
        return self

    def action(self, x):
        y = torch.sparse.mm(self.operator, x.reshape(len(self.union), -1))
        return y if x.ndim == 2 else y[:, 0]
