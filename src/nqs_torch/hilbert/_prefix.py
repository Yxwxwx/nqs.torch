"""Bounded charge automaton for prefixes in the declared local basis order."""

from collections.abc import Iterable, Sequence
from operator import index
from typing import Protocol, SupportsIndex

import torch


class _PrefixSpace(Protocol):
    """Charge data used by both physical configurations and spatial occupations."""

    @property
    def axes(self) -> Sequence[int]: ...
    @property
    def dims(self) -> Sequence[int]: ...
    @property
    def target(self) -> tuple[int, ...]: ...
    @property
    def local(self) -> Sequence[Sequence[tuple[int, ...]]]: ...
    def add(self, x: tuple[int, ...], y: tuple[int, ...], /, sign: int = 1) -> tuple[int, ...]: ...


def suffix_counts(space: _PrefixSpace, budget=None, *, terminal_remainders=None):
    """Count reachable tails with Python integers, optionally bounding DP construction."""
    if terminal_remainders is None:
        terminal_remainders = ((0,) * len(space.axes),)
    suffix = [dict.fromkeys(terminal_remainders, 1)]
    entry = used = 0
    if budget is not None:
        # Conservative dict/set entry, tuple, integer charges and arbitrary-precision count.
        entry = 256 + 48 * len(space.axes) + sum(d.bit_length() for d in space.dims) // 8
        used = len(suffix[0]) * entry + 128 * (len(space.dims) + 1)
        if used > budget:
            raise MemoryError("suffix charge table exceeds the construction budget")
    for site in reversed(space.local):
        counts = {}
        for q in site:
            for tail, count in suffix[-1].items():
                total = space.add(q, tail)
                if budget is not None and total not in counts:
                    used += entry
                    if used > budget:
                        raise MemoryError("suffix charge table exceeds the construction budget")
                counts[total] = counts.get(total, 0) + count
        suffix.append(counts)
    return suffix[::-1]


class PrefixConstraint:
    """Legal successor table per site. Node zero at site zero is the root."""

    def __init__(
        self,
        space: _PrefixSpace,
        *,
        memory_budget_bytes: SupportsIndex = 256 << 20,
        terminal_remainders: Iterable[tuple[int, ...]] | None = None,
    ) -> None:
        budget = index(memory_budget_bytes)
        if budget < 1:
            raise ValueError("prefix table budget must be positive")
        suffix = suffix_counts(space, budget // 2, terminal_remainders=terminal_remainders)
        if space.target not in suffix[0]:
            raise ValueError("selected charge sector is empty")
        self.space = space
        levels = []
        remaining = [space.target]
        retained = 0
        for site, tails in zip(space.local, suffix[1:], strict=True):
            slots = len(remaining) * len(site)
            # Include temporary host lists/destination dictionary while building each level.
            if retained + slots * (320 + 48 * len(space.axes)) > budget // 2:
                raise MemoryError("prefix transitions exceed the construction budget")
            destinations = {}
            rows = []
            for rest in remaining:
                row = []
                for q in site:
                    tail = space.add(rest, q, sign=-1)
                    row.append(
                        destinations.setdefault(tail, len(destinations)) if tail in tails else -1
                    )
                rows.append(row)
            levels.append(torch.tensor(rows, dtype=torch.int64))
            retained += 8 * slots
            remaining = destinations
        # Include level offsets and widths in the same transfer as the transition IDs.
        offset = 2 * len(levels)
        self._levels = []
        layout = []
        for t in levels:
            self._levels.append((offset, t.shape))
            layout.extend((offset, t.shape[1]))
            offset += t.numel()
        packed = torch.cat([torch.tensor(layout, dtype=torch.int64), *(t.view(-1) for t in levels)])
        self.nbytes: int = packed.nbytes
        self._packed = {torch.device("cpu"): packed}
        self._devices = {}

    def packed_tables(self, device: str | torch.device) -> torch.Tensor:
        """Level (offset, width) pairs followed by row-major successor IDs."""
        device = torch.device(device)
        if device.index is None and device.type != "cpu":
            device = torch.empty(0, device=device).device
        if device not in self._packed:
            self._packed[device] = self._packed[torch.device("cpu")].to(device)
        return self._packed[device]

    def tables(self, device: str | torch.device) -> tuple[torch.Tensor, ...]:
        """Return one [node, local state] transition table per site."""
        packed = self.packed_tables(device)
        device = packed.device
        if device not in self._devices:
            self._devices[device] = tuple(
                packed.narrow(0, offset, shape.numel()).view(shape)
                for offset, shape in self._levels
            )
        return self._devices[device]

    def widths(self, device: str | torch.device) -> torch.Tensor:
        """Local alphabet widths from the device's packed transition metadata."""
        return self.packed_tables(device)[1 : 2 * len(self._levels) : 2]

    def initial(self, batch_size: int, *, device: str | torch.device) -> torch.Tensor:
        """Start every row at the root of the constraint table."""
        return torch.zeros(batch_size, device=device, dtype=torch.int64)

    def allowed(self, node: torch.Tensor, *, site: int) -> torch.Tensor:
        """Return a boolean mask of reachable next values for each prefix."""
        table = self.tables(node.device)[site]
        valid = (node >= 0) & (node < len(table))
        return (table[node.clamp(0, len(table) - 1)] >= 0) & valid[:, None]

    def advance(self, node: torch.Tensor, *, site: int, values: torch.Tensor) -> torch.Tensor:
        """Advance validated IDs; an illegal transition has destination -1."""
        table = self.tables(node.device)[site]
        valid = (node >= 0) & (node < len(table)) & (values >= 0) & (values < table.shape[1])
        result = table[node.clamp(0, len(table) - 1), values.clamp(0, table.shape[1] - 1)]
        return torch.where(valid, result, -1)
