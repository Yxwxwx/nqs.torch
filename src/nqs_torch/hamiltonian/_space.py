"""Ordered product bases and lazy Abelian sector indexing."""

from dataclasses import dataclass
from functools import cached_property
from numbers import Integral

import torch


@dataclass(frozen=True)
class Q:
    """Particle number, twice the spin projection, and XOR irrep."""

    n: int
    two_sz: int
    pg: int

    def __post_init__(self):
        if any(not isinstance(v, Integral) or isinstance(v, bool) for v in self.as_tuple()):
            raise TypeError("Q numbers must be integers")
        if self.pg < 0:
            raise ValueError("the XOR irrep must be nonnegative")

    def as_tuple(self):
        return int(self.n), int(self.two_sz), int(self.pg)

    def __sub__(self, other):
        return Q(self.n - other.n, self.two_sz - other.two_sz, self.pg ^ other.pg)


class Space:
    """Local charges in declared basis order and the selected global charges."""

    def __init__(self, charges, sector):
        self.charges = charges
        self.dims = tuple(map(len, charges))
        self.axes = tuple(i for i, name in enumerate(("n", "two_sz", "pg")) if name in sector)
        self.target = tuple(sector[name] for name in ("n", "two_sz", "pg") if name in sector)
        self.local = tuple(
            tuple(tuple(q.as_tuple()[axis] for axis in self.axes) for q in site) for site in charges
        )
        limit = torch.iinfo(torch.int64).max
        for j, (axis, target) in enumerate(zip(self.axes, self.target)):
            largest = [max(abs(q[j]) for q in site) for site in self.local]
            state_bound = max(largest) if axis == 2 else sum(largest)
            if max(abs(target), state_bound) > limit:
                raise ValueError(
                    "selected local/total charges exceed signed int64 tensor arithmetic"
                )
        self._tables = {}

    def add(self, x, y, sign=1):
        return tuple(a ^ b if axis == 2 else a + sign * b for a, b, axis in zip(x, y, self.axes))

    def check(self, x):
        """Validate local state IDs and conserved charges without building an index."""
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.shape[1] != len(self.dims)
            or x.dtype
            not in (
                torch.uint8,
                torch.uint16,
                torch.uint32,
                torch.uint64,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            )
        ):
            raise TypeError(f"configurations must be an integer torch tensor [B, {len(self.dims)}]")
        x = x.to(torch.int64)
        if x.device not in self._tables:
            # Padding is only used to vectorize diagnostics for heterogeneous sites.
            table = [
                list(site) + [(0,) * len(self.axes)] * (max(self.dims) - len(site))
                for site in self.local
            ]
            self._tables[x.device] = (
                torch.tensor(self.dims, device=x.device),
                torch.tensor(table, device=x.device, dtype=torch.int64),
                torch.arange(len(self.dims), device=x.device),
            )
        dims, table, sites = self._tables[x.device]
        in_bounds = (x >= 0) & (x < dims)
        if not bool(in_bounds.all()):
            raise ValueError("configuration contains an out-of-range local state ID")
        if self.axes:
            q = table[sites, x]
            valid = torch.ones(len(x), dtype=torch.bool, device=x.device)
            for j, (axis, target) in enumerate(zip(self.axes, self.target)):
                if axis == 2:
                    parity = q[:, :, j]
                    while parity.shape[1] > 1:
                        even = parity[:, ::2].clone()
                        odd = parity[:, 1::2]
                        even[:, : odd.shape[1]] ^= odd
                        parity = even
                    total = parity[:, 0]
                else:
                    total = q[:, :, j].sum(dim=1)
                valid &= total == target
            if not bool(valid.all()):
                raise ValueError("configuration is outside the selected charge sector")
        return x

    @cached_property
    def index(self):
        return SectorIndex(self)


class SectorIndex:
    """Lexicographic rank/unrank using Python-int suffix counts and tensor traversal."""

    def __init__(self, space):
        self.space = space
        suffix = [{(0,) * len(space.axes): 1}]
        for site in reversed(space.local):
            counts = {}
            for q in site:
                for tail, count in suffix[-1].items():
                    total = space.add(q, tail)
                    counts[total] = counts.get(total, 0) + count
            suffix.append(counts)
        self._suffix = suffix[::-1]
        self.dimension = suffix[-1].get(space.target, 0)
        self._tables = {}

    def require_int64(self):
        if self.dimension > torch.iinfo(torch.int64).max:
            raise MemoryError(f"sector D={self.dimension} exceeds signed int64 indexing")

    def _levels(self, device):
        if device not in self._tables:
            self.require_int64()
            levels = []
            remaining = [self.space.target]
            for site, suffix in zip(self.space.local, self._suffix[1:]):
                transitions = {}
                starts, ends, next_ids = [], [], []
                for rest in remaining:
                    offset = 0
                    for q in site:
                        tail = self.space.add(rest, q, sign=-1)
                        count = suffix.get(tail, 0)
                        starts.append(offset)
                        offset += count
                        ends.append(offset)
                        next_ids.append(
                            transitions.setdefault(tail, len(transitions)) if count else -1
                        )
                shape = len(remaining), len(site)
                levels.append(
                    tuple(
                        torch.tensor(values, dtype=torch.int64, device=device).reshape(shape)
                        for values in (starts, ends, next_ids)
                    )
                )
                remaining = list(transitions)
            self._tables[device] = levels
        return self._tables[device]

    def rank(self, states):
        """Return [B] int64 lexicographic indices for legal [B,L] local state IDs."""
        return self._rank(self.space.check(states))

    def _rank(self, states):
        ranks = torch.zeros(len(states), dtype=torch.int64, device=states.device)
        node = ranks
        for j, (starts, _, next_ids) in enumerate(self._levels(states.device)):
            s = states[:, j]
            ranks = ranks + starts[node, s]
            node = next_ids[node, s]
        return ranks

    def unrank(self, ranks):
        """Return [B,L] local IDs for a 1D int64 tensor of sector indices."""
        if not isinstance(ranks, torch.Tensor) or ranks.ndim != 1 or ranks.dtype != torch.int64:
            raise TypeError("ranks must be a 1D int64 torch tensor")
        if bool(((ranks < 0) | (ranks >= self.dimension)).any()):
            raise ValueError("rank outside sector")
        return self._unrank(ranks)

    def _unrank(self, ranks):
        node = torch.zeros_like(ranks)
        states = []
        for starts, ends, next_ids in self._levels(ranks.device):
            s = (ranks[:, None] >= ends[node]).sum(1)
            states.append(s)
            ranks = ranks - starts[node, s]
            node = next_ids[node, s]
        return torch.stack(states, dim=1)

    def _unrank_numpy(self):
        """Enumerate one bounded CPU chunk directly in rank order."""
        import numpy as np

        ranks = np.arange(self.dimension, dtype=np.int64)
        if not self.space.axes:
            columns = []
            for dim in reversed(self.space.dims):
                columns.append(ranks % dim)
                ranks //= dim
            return np.stack(columns[::-1], axis=1)

        node = np.zeros_like(ranks)
        states = []
        for starts, ends, next_ids in self._levels(torch.device("cpu")):
            starts, ends, next_ids = starts.numpy(), ends.numpy(), next_ids.numpy()
            s = (ranks[:, None] >= ends[node]).sum(1)
            states.append(s)
            ranks -= starts[node, s]
            node = next_ids[node, s]
        return np.stack(states, axis=1)

    def iter_chunks(self, chunk_size=4096, device="cpu"):
        """Yield contiguous chunks of the sector basis in ascending rank order."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.require_int64()
        for start in range(0, self.dimension, chunk_size):
            ranks = torch.arange(start, min(self.dimension, start + chunk_size), device=device)
            yield self._unrank(ranks)
