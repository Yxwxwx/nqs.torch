"""Ordered product bases and lazy Abelian sector indexing."""

import re
from dataclasses import dataclass, field
from functools import cached_property
from numbers import Integral

import torch

from nqs_torch._dispatch import use_triton_validation

_XOR = -1
_SUM = 0
_GROUPS = {
    "U1": (_SUM, False),
    "U1Fermi": (_SUM, True),
    "LZ": (_SUM, False),
    "AbelianPG": (_XOR, False),
}


@dataclass(frozen=True, slots=True)
class _Axis:
    group: str
    operation: int
    fermionic: bool

    def normalize(self, value):
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise TypeError(f"charge for {self.group} must be an integer")
        value = int(value)
        if self.operation == _XOR and value < 0:
            raise ValueError("the XOR irrep must be nonnegative")
        return value % self.operation if self.operation > 0 else value


def _charge_axes(groups):
    axes = []
    for group in groups:
        if not isinstance(group, str):
            raise TypeError("symmetry groups must be strings")
        if group in _GROUPS:
            operation, fermi = _GROUPS[group]
        elif cyclic := re.fullmatch(r"Z([1-9][0-9]*)(Fermi)?", group):
            operation, fermi = int(cyclic[1]), bool(cyclic[2])
        else:
            raise ValueError(f"unsupported Abelian symmetry group {group!r}")
        axes.append(_Axis(group, operation, fermi))
    return tuple(axes)


_LEGACY_AXES = _charge_axes(("U1Fermi", "U1", "AbelianPG"))
_LEGACY_CHARGES = ("n", "two_sz", "pg")


def _combine(x, y, operations, sign):
    return tuple(
        a ^ b if op == _XOR else (a + sign * b) % op if op else a + sign * b
        for a, b, op in zip(x, y, operations)
    )


@dataclass(frozen=True, slots=True, init=False)
class Q:
    """Immutable labels for an ordered product of Abelian symmetry groups."""

    _axes: tuple[_Axis, ...] = field(hash=False)
    values: tuple[int, ...]

    def __init__(self, *values, groups=None, **charges):
        if charges:
            remaining = _LEGACY_CHARGES[len(values) :]
            if groups is not None or charges.keys() != set(remaining):
                raise TypeError("specify custom charges in group order")
            values += tuple(charges[name] for name in remaining)
        self._init(_LEGACY_AXES if groups is None else _charge_axes(groups), values)

    def _init(self, axes, values):
        if not values:
            values = (0,) * len(axes)
        if len(values) != len(axes):
            raise ValueError(f"expected {len(axes)} charges, got {len(values)}")
        object.__setattr__(self, "_axes", axes)
        object.__setattr__(
            self, "values", tuple(axis.normalize(v) for axis, v in zip(axes, values))
        )

    @classmethod
    def _from_axes(cls, axes, values):
        q = object.__new__(cls)
        q._init(axes, values)
        return q

    @property
    def types(self):
        return tuple(axis.group for axis in self._axes)

    @property
    def is_fermion(self):
        """Fock parity is the XOR of the low bits of the Fermi-labelled charges."""
        return bool(sum(v for axis, v in zip(self._axes, self.values) if axis.fermionic) & 1)

    @property
    def n(self):
        return next(
            (v for axis, v in zip(self._axes, self.values) if axis.group in ("U1Fermi", "U1")), 0
        )

    @property
    def two_sz(self):
        if self._axes != _LEGACY_AXES:
            raise AttributeError("read custom charges by position")
        return self.values[1]

    @property
    def pg(self):
        return next((v for axis, v in zip(self._axes, self.values) if axis.operation == _XOR), 0)

    def as_tuple(self):
        return self.values

    def __repr__(self):
        charges = ", ".join(f"{axis.group}={value}" for axis, value in zip(self._axes, self.values))
        return f"Q({charges})"

    def _apply(self, other, sign):
        if not isinstance(other, Q):
            return NotImplemented
        if self._axes != other._axes:
            raise ValueError("cannot combine charges with different symmetry groups")
        values = _combine(self.values, other.values, (axis.operation for axis in self._axes), sign)
        return Q._from_axes(self._axes, values)

    def __add__(self, other):
        return self._apply(other, 1)

    def __sub__(self, other):
        return self._apply(other, -1)

    def __neg__(self):
        return Q._from_axes(self._axes, ()) - self


class Space:
    """Local charges in declared basis order and the selected global charges."""

    def __init__(self, charges, sector, charge_axes):
        self.charges = charges
        self.dims = tuple(map(len, charges))
        self.legacy_parity = charge_axes is _LEGACY_AXES
        self.axes = tuple(sorted(sector))
        self.operations = tuple(charge_axes[axis].operation for axis in self.axes)
        self.target = tuple(sector[axis] for axis in self.axes)
        if any(q._axes != charge_axes for site in charges for q in site):
            raise ValueError("local basis charges must match the driver's symmetry groups")
        self.local = tuple(
            tuple(tuple(q.values[axis] for axis in self.axes) for q in site) for site in charges
        )
        limit = torch.iinfo(torch.int64).max
        for j, (operation, target) in enumerate(zip(self.operations, self.target)):
            largest = [max(abs(q[j]) for q in site) for site in self.local]
            state_bound = max(largest) if operation == _XOR else sum(largest)
            if max(abs(target), state_bound, operation) > limit:
                raise ValueError(
                    "selected local/total charges exceed signed int64 tensor arithmetic"
                )
        self._tables = {}

    def add(self, x, y, sign=1):
        return _combine(x, y, self.operations, sign)

    def check(self, x, *, execution="torch"):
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
        if use_triton_validation(x.device, execution, len(self.dims), len(self.axes)):
            from .._kernels.triton.hamiltonian.packed import validate_space_cuda

            invalid = validate_space_cuda(x, dims, table, self.operations, self.target)
            if invalid == 2:
                raise ValueError("configuration contains an out-of-range local state ID")
            if invalid:
                raise ValueError("configuration is outside the selected charge sector")
            return x
        in_bounds = (x >= 0) & (x < dims)
        if not bool(in_bounds.all()):
            raise ValueError("configuration contains an out-of-range local state ID")
        if self.axes:
            q = table[sites, x]
            valid = torch.ones(len(x), dtype=torch.bool, device=x.device)
            for j, (operation, target) in enumerate(zip(self.operations, self.target)):
                if operation == _XOR:
                    parity = q[:, :, j]
                    while parity.shape[1] > 1:
                        even = parity[:, ::2].clone()
                        odd = parity[:, 1::2]
                        even[:, : odd.shape[1]] ^= odd
                        parity = even
                    total = parity[:, 0]
                else:
                    total = q[:, :, j].sum(dim=1)
                    if operation:
                        total = total.remainder(operation)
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

    def iter_chunks(self, chunk_size=4096, device="cpu", *, start=0, stop=None):
        """Yield contiguous chunks of the sector basis in ascending rank order."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.require_int64()
        stop = self.dimension if stop is None else stop
        if not 0 <= start <= stop <= self.dimension:
            raise ValueError("row range is outside the sector")
        for first in range(start, stop, chunk_size):
            ranks = torch.arange(first, min(stop, first + chunk_size), device=device)
            yield self._unrank(ranks)
