"""Charge-only, restricted singlet backflow and the finite physical displacement fit."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.linalg import norm


def determinants(m):
    a, b, c = m.transpose(1, 0, 2)
    cof = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], 1)
    return (a * cof[:, 0]).sum(1), cof


class Head:
    def __init__(self, system, rng, width=4, linear=False):
        self.linear = linear
        dim = len(system.u)
        if system.path is None:
            self.init = np.zeros(dim)
            self.linear = True
            self.J = np.eye(dim)
            return
        self.z = system.path.Z.T
        occ = np.array(list(combinations(range(6), 3)))
        self.up, self.down = occ.repeat(20, 0), np.tile(occ, (20, 1))
        self.inputs = np.column_stack(
            [np.ones(400), (np.eye(6)[self.up] + np.eye(6)[self.down]).sum(1) - 1]
        )
        self.width = width
        w = rng.normal(size=(width, 6, 3)) * 0.55 / np.sqrt(width)
        w[0] = np.linalg.qr(rng.normal(size=(6, 3)))[0]
        self.init = np.r_[
            w.ravel(),
            (rng.normal(size=(7, width - 1)) * np.array([0.5] + [1.0] * 6)[:, None]).ravel(),
        ]
        self.ref, self.J = self.raw(self.init)

    def raw(self, theta):
        w = theta[: 18 * self.width].reshape(-1, 18)
        hidden = np.tanh(self.inputs @ theta[18 * self.width :].reshape(7, -1))
        h = np.column_stack([np.ones(len(hidden)), hidden])
        orb = (h @ w).reshape(-1, 6, 3)
        idx = np.arange(len(h))[:, None]
        a, da = determinants(orb[idx, self.up])
        b, db = determinants(orb[idx, self.down])
        adj = np.zeros_like(orb)
        adj[idx, self.up] += da * b[:, None, None]
        adj[idx, self.down] += db * a[:, None, None]
        grad = adj.reshape(len(h), -1)
        dh = (grad @ w[1:].T) * (1 - hidden**2)
        j = np.column_stack(
            [
                (x[:, :, None] * y[:, None, :]).reshape(len(h), -1)
                for x, y in [(h, grad), (self.inputs, dh)]
            ]
        )
        return self.z @ (a * b), self.z @ j

    def delta(self, p):
        if self.linear:
            return self.J @ (p - self.init), self.J
        val, j = self.raw(p)
        return val - self.ref, j

    def fit(self, p, base, B, target):
        goal = B.T @ (target - base)
        it = 0
        for it in range(16):
            val, j = self.delta(p)
            rhs = goal - B.T @ val
            if norm(rhs) < 1e-12:
                break
            # Solve on the reachable image, with singular-value scaling per column.
            step = np.linalg.lstsq(B.T @ j, rhs, rcond=1e-10)[0]
            for rate in 2.0 ** -np.arange(8):
                trial = p + rate * step
                if norm(goal - B.T @ self.delta(trial)[0]) < norm(rhs):
                    p = trial
                    break
            else:
                break
        return p, it + 1


@dataclass
class State:
    params: list
    signs: list
    u: np.ndarray
    v: np.ndarray
    jac: list

    def coeff(self, V):
        return self.u @ (V.T @ self.v).T


class Channels:
    def __init__(self, system, seed, cap=26, width=4, linear=False):
        self.sys = system
        rng = np.random.default_rng(seed)
        self.heads = [Head(system, rng, width, linear) for _ in range(min(cap, len(system.u)))]
        self.cap = len(self.heads)
        self.zero = np.zeros_like(system.u)
        self.initial = self.decode([h.init for h in self.heads], [1], system.f[:, None])
        self.fits = 0

    def decode(self, params, signs, v):
        u, jacs = [], []
        for i, p in enumerate(signs):
            B = self.sys.electronic[p]
            delta, j = self.heads[i].delta(params[i])
            u.append(B @ (B.T @ (delta + (self.sys.u if i == 0 else self.zero))))
            jacs.append(B @ (B.T @ j))
        U = np.column_stack(u)
        scale = norm(U)
        if not scale > 1e-14 or norm(v.T @ v - np.eye(len(signs))) > 1e-8:
            raise ArithmeticError("invalid product gauge")
        return State(params, signs, U / scale, v, [j / scale for j in jacs])

    def fit(self, old, target, V, signs):
        components = []
        for p, B in self.sys.electronic.items():
            mask = signs == p
            left, s, r = np.linalg.svd((B.T @ target)[:, mask], full_matrices=False)
            for a, value, b in zip((B @ left).T, s, r, strict=True):
                if value > 1e-12:
                    components.append((value, p, a, b))
        components.sort(key=lambda entry: -entry[0])
        params = old.params.copy()
        labels = []
        vib = []
        for i, (value, p, a, b) in enumerate(components[: self.cap]):
            base = self.sys.u if i == 0 else self.zero
            if (old.u[:, i] if i < len(old.signs) else self.sys.u) @ a < 0:
                a, b = -a, -b
            params[i], count = self.heads[i].fit(params[i], base, self.sys.electronic[p], a * value)
            self.fits += count
            labels.append(p)
            vib.append(V[:, signs == p] @ b)
        return self.decode(params, labels, np.column_stack(vib))
