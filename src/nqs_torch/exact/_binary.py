"""Packed CPU execution for finite binary sectors with two-site exchange transitions."""

from math import comb

import numpy as np

from nqs_torch.hamiltonian import _uses_compiled_rows
from nqs_torch.hamiltonian._exchange import exchange_tables


class BinaryExchange:
    """Map lexicographic occupation words to sector ranks and apply pair tables."""

    def __init__(self, n, population, diagonal, exchanges, constant, dtype):
        self.n = n
        self.capacity = 1 << n
        words = np.arange(self.capacity, dtype=np.uint32)
        # This table is the sector index only. Exchange connections are made per block.
        if hasattr(np, "bitwise_count"):
            counts = np.bitwise_count(words)
        else:
            # NumPy 1.x: setting the next high bit adds one occupied mode.
            counts = np.zeros(self.capacity, dtype=np.uint8)
            for i in range(n):
                half = 1 << i
                counts[half : 2 * half] = counts[:half] + 1
        self.codes = words[counts == population]
        self.rank = np.full(self.capacity, -1, dtype=np.int32)
        self.rank[self.codes] = np.arange(len(self.codes), dtype=np.int32)
        self.diagonal = diagonal
        self.exchanges = exchanges
        self.constant = constant
        self.dtype = dtype

    def _diagonal(self, words):
        diagonal = np.full(len(words), self.constant, dtype=self.dtype)
        for shifts, table in self.diagonal.items():
            if len(shifts) == 1:
                key = (words >> shifts[0]) & 1
            else:
                a, b = shifts
                key = ((words >> a) & 1) * 2 + ((words >> b) & 1)
            diagonal += table[key]
        return diagonal

    def _exchange(self, words, a, b, table):
        key = ((words >> a) & 1) * 2 + ((words >> b) & 1)
        value = table[key]
        flip = np.where(value != 0, np.uint32((1 << a) | (1 << b)), np.uint32(0))
        cols = self.rank[words ^ flip]
        return cols, value

    def blocks(self, chunk_size, start, stop):
        for first in range(start, stop, chunk_size):
            words = self.codes[first : min(stop, first + chunk_size)]
            diagonal = self._diagonal(words)
            columns = np.empty((len(words), len(self.exchanges)), dtype=np.int32)
            values = np.empty(columns.shape, dtype=self.dtype)
            for i, ((a, b), table) in enumerate(self.exchanges.items()):
                columns[:, i], values[:, i] = self._exchange(words, a, b, table)
            active = values != 0
            offsets = np.empty(len(words) + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(active.sum(axis=1), out=offsets[1:])
            yield diagonal, offsets, columns[active], values[active]

    def matmat(self, v, chunk_size):
        out = np.empty(v.shape, dtype=np.result_type(v.dtype, self.dtype))
        for start in range(0, len(self.codes), chunk_size):
            words = self.codes[start : start + chunk_size]
            stop = start + len(words)
            block = self._diagonal(words)[:, None] * v[start:stop]
            for (a, b), table in self.exchanges.items():
                cols, value = self._exchange(words, a, b, table)
                block += value[:, None] * v[cols]
            out[start:stop] = block
        return out


def lower_binary(h, dtype, remaining):
    """Match homogeneous two-state charges fixing a population and exchange-only rows."""
    space = h.space
    n = len(space.dims)
    if (
        not _uses_compiled_rows(h)
        or h._definition is None
        or not 2 <= n <= 24
        or space.dims != (2,) * n
        or not space.axes
    ):
        return None
    if remaining < 12 * (1 << n) or any(site != space.local[0] for site in space.local[1:]):
        return None
    zero, one = space.local[0]
    population = None
    for j, operation in enumerate(space.operations):
        difference = one[j] - zero[j]
        if operation == 0 and difference:
            population, rest = divmod(space.target[j] - n * zero[j], difference)
            if rest or not 0 <= population <= n:
                return None
            break
    if population is None or h.index.dimension != comb(n, population):
        return None
    tables = exchange_tables(h, dtype, reverse=True)
    if tables is None:
        return None
    return BinaryExchange(n, population, *tables, h._plan.constant, dtype)
