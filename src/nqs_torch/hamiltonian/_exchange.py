"""Recognize and execute one-word two-state diagonal and exchange transitions."""

from collections import defaultdict
from itertools import product

import numpy as np
import torch

from ._packed import PaddedConnections, compact_cpu, compact_torch, pack_cpu


def exchange_tables(h, dtype, *, reverse=False):
    """Reuse the same compiled terms for local connections and full-sector ED."""
    n = len(h.space.dims)
    diagonals = defaultdict(lambda: np.zeros(4, dtype=dtype))
    exchanges = defaultdict(lambda: np.zeros(4, dtype=dtype))
    for sites, states, weights, coeffs, parities in h._plan._groups:
        if not 1 <= sites.shape[1] <= 2 or parities.shape[1]:
            return None
        for left, target, matrix, coeff in zip(sites, states, weights, coeffs):
            shifts = tuple(n - 1 - int(pos) if reverse else int(pos) for pos in left)
            positions = np.arange(len(left))
            for bra in product((0, 1), repeat=len(left)):
                amplitude = coeff * matrix[positions, bra].prod()
                if amplitude == 0:
                    continue
                changed = tuple(target[positions, bra])
                key = bra[0] if len(bra) == 1 else 2 * bra[0] + bra[1]
                if bra == changed:
                    diagonals[shifts][key] += amplitude
                elif len(bra) == 2 and sum(bra) == 1 and changed == bra[::-1]:
                    exchanges[shifts][key] += amplitude
                else:
                    return None
    return dict(diagonals), dict(exchanges)


class PackedExchangeRows:
    def __init__(self, diagonals, exchanges, constant):
        d_index, d_weight = [], []
        for sites, values in diagonals.items():
            if len(sites) == 1:
                sites = sites * 2
                values = values[[0, 0, 0, 1]]
            d_index.append(sites)
            d_weight.append(values)
        self._tables = (
            np.asarray(d_index, dtype=np.int32).reshape(-1, 2),
            np.asarray(d_weight, dtype=np.float64).reshape(-1, 4),
            np.asarray(list(exchanges), dtype=np.int32).reshape(-1, 2),
            np.asarray(list(exchanges.values()), dtype=np.float64).reshape(-1, 4),
            np.asarray(constant, dtype=np.float64),
        )
        self.constant = constant
        self._devices = {}

    def packed(self, x, triton, *, padded=False):
        if triton:
            from .._kernels.triton.hamiltonian.packed import exchange_rows, pack_words

            device = x.device
            if device not in self._devices:
                self._devices[device] = tuple(torch.from_numpy(v).to(device) for v in self._tables)
            words = pack_words(x, 1)
            diagonal, keys, values = exchange_rows(words, self._devices[device])
            if padded:
                return words, PaddedConnections(diagonal, keys.flatten(), values)
            return words, compact_torch(diagonal, keys, values)
        if x.device.type != "cpu":
            return None
        d_index, d_weight, x_index, x_weight, _ = self._tables
        words = pack_cpu(x, 1)

        def elements(indices, table):
            first, second = indices.T.astype(np.uint32)
            configs = (((words[:, None] >> first) & 1) << 1) | ((words[:, None] >> second) & 1)
            return table[np.arange(len(table)), configs]

        diagonal = elements(d_index, d_weight).sum(axis=1) + self.constant
        first, second = x_index.T.astype(np.uint32)
        flips = (np.uint32(1) << first) | (np.uint32(1) << second)
        return torch.from_numpy(words.view(np.int32)), compact_cpu(
            diagonal, words[:, None] ^ flips, elements(x_index, x_weight)
        )


def lower_exchange(h):
    if h._definition is None or h.dtype != torch.float64:
        return None
    n = len(h.space.dims)
    if n > 32 or h.space.dims != (2,) * n:
        return None
    tables = exchange_tables(h, np.float64)
    if tables is None:
        return None
    return PackedExchangeRows(*tables, h._plan.constant)
