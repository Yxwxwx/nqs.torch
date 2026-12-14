"""Packed binary sectors with diagonal, single-flip and pair-flip transitions."""

from math import comb

import numpy as np


class BinaryExchange:
    """Map lexicographic occupation words to sector ranks and apply pair tables."""

    def __init__(self, n, population, diagonal, exchanges, constant, dtype):
        self.dimension = 1 << n
        self.codes = self.rank = None
        if population is not None:
            words = np.arange(self.dimension, dtype=np.uint32)
            self.codes = words[np.bitwise_count(words) == population]
            self.rank = np.full(self.dimension, -1, dtype=np.int32)
            self.dimension = len(self.codes)
            self.rank[self.codes] = np.arange(self.dimension, dtype=np.int32)
        self.diagonal = diagonal
        self.exchanges = exchanges
        self.constant = constant
        self.dtype = dtype

    def _words(self, start, stop):
        if self.codes is None:
            return np.arange(start, stop, dtype=np.uint32)
        return self.codes[start:stop]

    def _diagonal(self, words):
        diagonal = np.full(len(words), self.constant, dtype=self.dtype)
        for (a, b), table in self.diagonal.items():
            key = ((words >> a) & 1) * 2 + ((words >> b) & 1)
            diagonal += table[key]
        return diagonal

    def _exchange(self, words, a, b, table):
        key = ((words >> a) & 1) * 2 + ((words >> b) & 1)
        value = table[key]
        flip = np.where(value != 0, np.uint32((1 << a) | (1 << b)), np.uint32(0))
        target = words ^ flip
        cols = target if self.rank is None else self.rank[target]
        return cols, value

    def blocks(self, chunk_size, start, stop):
        for first in range(start, stop, chunk_size):
            words = self._words(first, min(stop, first + chunk_size))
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
        for start in range(0, self.dimension, chunk_size):
            words = self._words(start, min(start + chunk_size, self.dimension))
            stop = start + len(words)
            block = self._diagonal(words)[:, None] * v[start:stop]
            for (a, b), table in self.exchanges.items():
                cols, value = self._exchange(words, a, b, table)
                block += value[:, None] * v[cols]
            out[start:stop] = block
        return out


def lower_binary(h, dtype, remaining):
    """Use direct word indexing for full spaces or a rank table at fixed population."""
    space = h.space
    n = len(space.dims)
    if h.constant is None or not 1 <= n <= 30 or space.dims != (2,) * n:
        return None
    population = None
    if space.axes:
        if (
            n > 24
            or remaining < 12 * (1 << n)
            or not hasattr(np, "bitwise_count")
            or any(site != space.local[0] for site in space.local[1:])
        ):
            return None
        zero, one = space.local[0]
        for j, operation in enumerate(space.operations):
            difference = one[j] - zero[j]
            if operation == 0 and difference:
                population, rest = divmod(space.target[j] - n * zero[j], difference)
                if rest or not 0 <= population <= n:
                    return None
                break
        if population is None or h.index.dimension != comb(n, population):
            return None
    tables = h.binary_tables(dtype, allow_flips=population is None)
    if tables is None:
        return None
    diagonal, exchanges = tables
    return BinaryExchange(n, population, diagonal, exchanges, h.constant, dtype)
