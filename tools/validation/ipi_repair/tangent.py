"""Horizontal product differential and sign-preserving solve on its reachable image."""

from typing import Callable, cast

import numpy as np
from numpy.linalg import norm
from scipy.sparse.linalg import LinearOperator, minres

from .features import image, remove


class Tangent:
    """In each symmetry block δV spans U⊗Vspace, leaving only perpendicular δU.

    Vectors assigned to dormant channels are fixed nonzero right factors with
    zero left amplitude. There is no left-space freedom from δV on these slots.
    """

    def __init__(self, system, net, state, V, signs, residual):
        if any(np.iscomplexobj(a) for a in (state.u, state.v, V, residual, *state.jac)):
            raise TypeError(
                "factored solver requires real inputs, use dense.projected_step for complex checks"
            )
        self.q = state.coeff(V)
        self.groups = []
        self.small = []
        self.rank = 0
        self.growth = 0
        self.fixed = 0
        self.full = True
        spare = net.cap - len(state.signs)
        candidates = []
        for p, B in system.electronic.items():
            indices = np.flatnonzero(np.array(state.signs) == p)
            U = image(state.u[:, indices], 1e-12)
            mask = np.flatnonzero(signs == p)
            W = V[:, mask].T @ state.v[:, indices]
            self.groups.append((U, mask))
            self.fixed += len(mask) * U.shape[1]
            # Orthogonal columns of W remove the remaining channel gauge.
            for j, i in enumerate(indices):
                self.add(U, state.jac[i], mask, W[:, j], B)
            if spare:
                z = remove(W, (B.T @ remove(U, residual[:, mask])).T)
                left, s, _ = np.linalg.svd(z, full_matrices=False)
                candidates.extend(
                    (a, p, j, w, U, mask)
                    for j, (a, w) in enumerate(zip(s, left.T, strict=True))
                    if a > 1e-11
                )
        self.active_rank = self.fixed - 1
        for offset, (_, p, _, w, U, mask) in enumerate(
            sorted(candidates, key=lambda x: -x[0])[:spare]
        ):
            B = system.electronic[p]
            i = len(state.signs) + offset
            _, J = net.heads[i].delta(state.params[i])
            self.add(U, B @ (B.T @ J), mask, w, B)
            self.growth += 1
        self.rank = self.fixed - 1

    def add(self, U, j, mask, w, B):
        # A channel may be rank deficient. Never fill its missing singular vectors.
        left = image(remove(U, j), 1e-9)
        self.full &= left.shape[1] + U.shape[1] == B.shape[1]
        self.small.append((left, mask, w))
        self.fixed += left.shape[1]

    def project(self, x):
        y = np.zeros_like(x)
        for U, mask in self.groups:
            y[:, mask] = U @ (U.T @ x[:, mask])
        for L, mask, w in self.small:
            y[:, mask] += np.outer(L @ (L.T @ (x[:, mask] @ w)), w)
        return y - self.q * np.vdot(self.q, y)


class Compressed:
    def __init__(self, sys, V, t):
        self.blocks = [(a, m * (V.T @ (b @ V))) for a, b, m in sys.operators(t)]
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return sum((a @ x) @ b.T for a, b in self.blocks)


def correction(P, op, residual, e, pre):
    shape = P.q.shape
    rhs = -P.project(residual)
    if norm(rhs) < 1e-13:
        return np.zeros_like(rhs), 0.0, 0

    def mapped(fn):
        def apply(x):
            v = x.reshape(shape)
            y = P.project(v)
            return (P.project(fn(y)) + v - y).ravel()

        make = cast(Callable, LinearOperator)
        return make((rhs.size, rhs.size), matvec=apply, dtype=float)

    mat = mapped(lambda x: op(x) - e * x)
    y, info = minres(mat, rhs.ravel(), M=mapped(pre), rtol=1e-11, maxiter=300)
    if info < 0:
        raise ArithmeticError("MINRES breakdown")
    d = P.project(y.reshape(shape))
    err = norm(P.project(op(d) - e * d) - rhs) / norm(rhs)
    return d, err, op.calls


def dense_step(P, op, signs, system):
    """Existing signed IPI in a small orthonormal coordinate chart, without parameter lift."""
    import torch

    from ..ipi_phase5.step import direction

    rows = np.stack([system.electronic[p][:, 0] for p in signs])
    h = sum((rows @ (a @ rows.T)) * b for a, b in op.blocks)
    q = (P.q * rows.T).sum(0)
    # If all active surfaces are present, the phonon readouts alone span
    # the legal frame. At low rank apply the true reachable projector.
    j = np.eye(len(q))
    if P.rank < len(q) - 1:
        j = np.stack([(P.project(rows.T * col) * rows.T).sum(0) for col in j], axis=1)

    class Chart:
        def parameters_flat(self):
            return torch.from_numpy(q)

        def evaluate(self, ids, jac):
            return (
                torch.from_numpy(q),
                torch.from_numpy(j.copy()),
                torch.empty((0, 0), dtype=torch.float64),
            )

    class Panel:
        union = index = slice(None)
        weight = torch.ones(len(q), dtype=torch.float64)
        stats = {}

        def action(self, x):
            return torch.from_numpy(h) @ x

    step = direction(Chart(), Panel(), cutoff=1e-7)
    return rows.T * step.v.numpy(), step.info["retained_defect"], step.info["hj"]
