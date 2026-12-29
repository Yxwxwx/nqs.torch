"""Sequential spin-1/2 coupling on singly occupied sites in spatial Fock order."""

from hashlib import sha256
from itertools import combinations
from math import comb

import numpy as np
import torch

from nqs_torch.hilbert import PrefixConstraint, Space
from nqs_torch.hilbert._configuration import spin_exchange_invariant

from ._cg_tree import clebsch


class SpatialOccupations:
    """Ternary prefix automaton. A single is provisionally beta until spin coupling."""

    def __init__(self, space: Space, two_m: int, singles: range, budget: int) -> None:
        if not spin_exchange_invariant(space):
            raise ValueError("selected charge sector must be invariant under spin exchange")
        self.physical = space
        self.dims = (3,) * len(space.dims)
        self.axes = (*space.axes, len(space.charges[0][0].values))
        self.target = (*space.target, 0)
        self.local = [
            ((*empty, 0), (*beta, 1), (*double, 0)) for empty, _, beta, double in space.local
        ]
        # Every alpha replaces a beta by the same charge difference, including modular axes.
        delta = space.add(space.local[0][1], space.local[0][2], sign=-1)
        correction = (0,) * len(space.axes)
        terminals = []
        for alpha in range((singles[-1] + two_m) // 2 + 1):
            n = 2 * alpha - two_m
            if n in singles:
                terminals.append((*correction, -n))
            correction = space.add(correction, delta)
        self.prefix_constraint = PrefixConstraint(
            self, memory_budget_bytes=budget, terminal_remainders=terminals
        )

    def add(self, left: tuple[int, ...], right: tuple[int, ...], sign: int = 1) -> tuple[int, ...]:
        charges = self.physical.add(left[:-1], right[:-1], sign)
        return (*charges, left[-1] + sign * right[-1])


def _paths(n, two_s):
    paths = [(0,)]
    for remaining in reversed(range(n)):
        paths = [
            (*path, j)
            for path in paths
            for j in (path[-1] + 1, path[-1] - 1)
            if j >= 0 and abs(j - two_s) <= remaining
        ]
    return tuple(path[1:] for path in paths)


def _fill_table(out, spins, columns):
    """Apply each spin-1/2 step in path order while retaining signed zeros."""
    out.fill(1)
    beta = np.zeros(len(spins), dtype=np.intp)
    for i, step in enumerate(spins.T):
        pairs = [(path[i - 1] if i else 0, path[i]) for path in columns]
        values = {
            (j, k): [
                clebsch(j, m, 1, s, k) if abs(m) <= j else 0.0
                for m in range(i, -i - 1, -2)
                for s in (1, -1)
            ]
            for j, k in set(pairs)
        }
        factors = np.array([values[pair] for pair in pairs]).T.copy()
        idx = 2 * beta + (step == 2)
        beta += step == 2
        for begin in range(0, len(out), 64):
            block = out[begin : begin + 64]
            np.multiply(block, factors[idx[begin : begin + 64]], out=block, where=block != 0)


def coupled_basis(singles, two_s, two_m, budget):
    """Pack fixed-M spin rows in alpha-first lexicographic order, padding only columns."""
    nmax = singles[-1]
    rows = [comb(n, (n + two_m) // 2) for n in singles]
    dims = []
    for n in singles:
        down = (n - two_s) // 2
        dims.append(comb(n, down) - (comb(n, down - 1) if down else 0))
    width = max(dims)
    storage = 8 * (sum(rows) * (width + max(nmax, 1)) + (nmax + 1) * (nmax + 4))
    if 2 * storage + 128 * sum(dims) * (nmax + 1) > budget:
        raise MemoryError("coupled spin basis exceeds memory_budget_bytes")
    table = np.zeros((sum(rows), width), dtype=np.float64)
    spins = np.zeros((sum(rows), max(1, nmax)), dtype=np.int64)
    blocks = np.zeros((nmax + 1, 3), dtype=np.int64)
    paths = {}
    start = 0
    for n, count, dim in zip(singles, rows, dims, strict=True):
        columns = paths[n] = _paths(n, two_s)
        blocks[n] = (start, count, dim)
        for i, alpha in enumerate(combinations(range(n), (n + two_m) // 2), start):
            spins[i, :n] = [1 if site in alpha else 2 for site in range(n)]
        block = slice(start, start + count)
        _fill_table(table[block, :dim], spins[block, :n], columns)
        start += count

    # A beta skips every completion that would put an alpha at this position.
    rank = np.zeros((nmax + 1, nmax + 1), dtype=np.int64)
    for n in range(nmax):
        for a in range(max(1, n + 1 - (nmax - two_m) // 2), min(n + 1, (nmax + two_m) // 2) + 1):
            rank[n, a] = comb(n, a - 1)
    digest = sha256()
    for array in (blocks, table, spins):
        digest.update(memoryview(array).cast("B"))
    return (
        tuple(torch.from_numpy(a) for a in (table, spins, blocks, rank)),
        paths,
        digest.hexdigest(),
    )
