"""Ordered product bases and lazy Abelian sector indexing."""

from collections.abc import Iterable, Iterator, Mapping
from functools import cached_property
from numbers import Integral
from typing import SupportsIndex

import torch

from nqs_torch._dispatch import use_triton_validation

from ._configuration import ConstrainedProposal, fermion_layout
from ._prefix import PrefixConstraint, suffix_counts
from ._symmetry import _LEGACY_AXES, _XOR, Q, _Axis, _combine


class Space:
    """Local charges in declared basis order and the selected global charges."""

    charges: tuple[tuple[Q, ...], ...]
    dims: tuple[int, ...]
    axes: tuple[int, ...]
    operations: tuple[int, ...]
    target: tuple[int, ...]
    local: tuple[tuple[tuple[int, ...], ...], ...]
    legacy_parity: bool

    def __init__(
        self,
        charges: Iterable[Iterable[Q]],
        sector: Mapping[int, SupportsIndex] | Iterable[tuple[int, SupportsIndex]] | None = None,
        charge_axes: tuple[_Axis, ...] | None = None,
        *,
        target: Q | None = None,
    ) -> None:
        self.charges = tuple(map(tuple, charges))
        self.dims = tuple(map(len, self.charges))
        if not self.dims or not all(self.dims):
            raise ValueError("each site needs at least one local basis state")
        if not all(isinstance(q, Q) for site in self.charges for q in site):
            raise TypeError("local basis charges must be Q labels")
        if charge_axes is None:
            charge_axes = self.charges[0][0]._axes
        if target is not None:
            if sector is not None or not isinstance(target, Q) or target._axes != charge_axes:
                raise ValueError("target must be the sole sector specifier and match the basis")
            selected: dict[int, SupportsIndex] = dict(enumerate(target.values))
        else:
            selected = {} if sector is None else dict(sector)
        if any(
            not isinstance(axis, Integral)
            or isinstance(axis, bool)
            or not 0 <= axis < len(charge_axes)
            for axis in selected
        ):
            raise ValueError("sector axes must be positions in the ordered symmetry product")
        self.legacy_parity = charge_axes is _LEGACY_AXES
        self.axes = tuple(sorted(selected))
        self.operations = tuple(charge_axes[axis].operation for axis in self.axes)
        self.target = tuple(charge_axes[axis].normalize(selected[axis]) for axis in self.axes)
        if any(q._axes != charge_axes for site in self.charges for q in site):
            raise ValueError("local basis charges must match the driver's symmetry groups")
        self.local = tuple(
            tuple(tuple(q.values[axis] for axis in self.axes) for q in site)
            for site in self.charges
        )
        limit = torch.iinfo(torch.int64).max
        for j, (operation, value) in enumerate(zip(self.operations, self.target)):
            largest = [max(abs(q[j]) for q in site) for site in self.local]
            state_bound = max(largest) if operation == _XOR else sum(largest)
            if max(abs(value), state_bound, operation) > limit:
                raise ValueError(
                    "selected local/total charges exceed signed int64 tensor arithmetic"
                )
        self._tables = {}

    def add(self, x: Iterable[int], y: Iterable[int], sign: int = 1) -> tuple[int, ...]:
        """Combine conserved components using the operation of each selected axis."""
        return _combine(x, y, self.operations, sign)

    def _integer_states(self, x):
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
        return x.to(torch.int64)

    def _device_tables(self, device):
        if device not in self._tables:
            # Padding is only used to vectorize diagnostics for heterogeneous sites.
            table = [
                list(site) + [(0,) * len(self.axes)] * (max(self.dims) - len(site))
                for site in self.local
            ]
            self._tables[device] = (
                torch.tensor(self.dims, device=device),
                torch.tensor(table, device=device, dtype=torch.int64),
                torch.arange(len(self.dims), device=device),
            )
        return self._tables[device]

    def _charge_mask(self, x, table, sites):
        valid = torch.ones(len(x), dtype=torch.bool, device=x.device)
        if not self.axes:
            return valid
        q = table[sites, x]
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
            valid = valid & (total == target)
        return valid

    def contains(self, x: torch.Tensor, *, execution: str = "auto") -> torch.Tensor:
        """Return a device-local boolean mask for the legal states in an integer batch."""
        x = self._integer_states(x)
        dims, table, sites = self._device_tables(x.device)
        if use_triton_validation(x.device, execution, len(self.dims), len(self.axes)):
            from .._kernels.triton.hilbert.validation import space_flags_cuda

            return space_flags_cuda(x, dims, table, self.operations, self.target)
        in_bounds = (x >= 0) & (x < dims)
        safe = torch.where(in_bounds, x, 0)
        return in_bounds.all(1) & self._charge_mask(safe, table, sites)

    def check(self, x: torch.Tensor, *, execution: str = "torch") -> torch.Tensor:
        """Validate local state IDs and conserved charges without building an index."""
        x = self._integer_states(x)
        dims, table, sites = self._device_tables(x.device)
        if use_triton_validation(x.device, execution, len(self.dims), len(self.axes)):
            from .._kernels.triton.hilbert.validation import space_flags_cuda

            if not len(x):
                return x
            flags = space_flags_cuda(x, dims, table, self.operations, self.target, error_codes=True)
            invalid = int(flags.max().item())
            if invalid == 2:
                raise ValueError("configuration contains an out-of-range local state ID")
            if invalid:
                raise ValueError("configuration is outside the selected charge sector")
            return x
        in_bounds = (x >= 0) & (x < dims)
        if not bool(in_bounds.all()):
            raise ValueError("configuration contains an out-of-range local state ID")
        if self.axes and not bool(self._charge_mask(x, table, sites).all()):
            raise ValueError("configuration is outside the selected charge sector")
        return x

    @cached_property
    def _suffix(self):
        """Python integers preserve all legal tails even when global ranks overflow."""
        return suffix_counts(self)

    @cached_property
    def prefix_constraint(self) -> PrefixConstraint:
        """Reusable legal-prefix transitions without global sector indexing."""
        return PrefixConstraint(self)

    @cached_property
    def index(self) -> "SectorIndex":
        """Build the lexicographic sector index on first access."""
        return SectorIndex(self)

    @cached_property
    def constrained_proposal(self) -> ConstrainedProposal:
        """A full-support proposal on this space, independent of Hamiltonian rows."""
        return ConstrainedProposal(self)

    def random_states(self, size: SupportsIndex, *, generator: torch.Generator) -> torch.Tensor:
        """Draw random legal states using a generator on the desired device."""
        return self.constrained_proposal.sample(size, generator=generator)[0]

    @cached_property
    def fermion_layout(self) -> tuple[int, int, int | None]:
        """Bit width, electron count, and optional spin projection in molecular order."""
        return fermion_layout(self)


class SectorIndex:
    """Lexicographic rank/unrank using Python-int suffix counts and tensor traversal."""

    def __init__(self, space: Space) -> None:
        self.space = space
        self._suffix = space._suffix
        self.dimension: int = self._suffix[0].get(space.target, 0)
        self._tables = {}

    def require_int64(self) -> None:
        """Reject indexing if the full sector dimension exceeds signed int64."""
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

    def rank(self, states: torch.Tensor) -> torch.Tensor:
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

    def unrank(self, ranks: torch.Tensor) -> torch.Tensor:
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

    def iter_chunks(
        self,
        chunk_size: int = 4096,
        device: str | torch.device = "cpu",
        *,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[torch.Tensor]:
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
