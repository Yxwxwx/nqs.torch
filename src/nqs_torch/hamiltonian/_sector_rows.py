"""Bind exact bra rows to a sector without exposing operator internals to solvers."""

from functools import partial

import torch

from ._providers import external_provider
from ._rows import Connections


class SectorRows:
    """Resolve once per device and solve. A replacement provider owns its own guarantees."""

    def __init__(self, h, device, execution):
        self.space = h.space
        self.index = self.space.index
        self.dtype = h.dtype
        if self.dtype not in (torch.float64, torch.complex128):
            raise TypeError("ED requires a float64 or complex128 Hamiltonian")
        self.device = device
        self._source = h
        limit = max(0, self.index.dimension - 1)
        prepared = external_provider(h, device, execution, default_capacity=limit)
        compiled = prepared is None
        self.hermitian = compiled and h._plan.hermitian
        self._local = compiled and h._definition is not None
        self.extra_slots = getattr(h._plan, "slot_count", 0) if compiled else 0
        self.rank = self.index._rank if compiled else self.index.rank
        self.constant = h._plan.constant if self._local else None
        self.pack_cpu = (
            h._plan.packed_cpu_rows
            if self._local and self.index.dimension * h._plan._total < 2**63
            else None
        )
        self._compiled = compiled
        if prepared is None:
            self.capacity = h._plan.row_capacity
            self._query = partial(h._rows_checked, execution=execution)
        else:
            self.capacity = limit if prepared.capacity is None else prepared.capacity
            self._query = prepared.unpacked

    def evaluate(self, x) -> Connections:
        result = self._query(x)
        if self._compiled:
            return result
        diagonal, offsets, states, values = result
        return Connections(diagonal.to(self.dtype), offsets, states, values.to(self.dtype))

    def binary_tables(self, dtype, *, allow_flips):
        if not self._local:
            return None
        from ._exchange import exchange_tables

        return exchange_tables(self._source, dtype, reverse=True, allow_flips=allow_flips)

    def entries(self, state):
        """Small-sector Hermiticity audit, independent of compiled local optimizations."""
        if self._local:
            h = self._source
            return h._plan.reference_row(state, h._definition, h._expression)
        rows = self.evaluate(torch.tensor([state], dtype=torch.int64, device=self.device))
        result = dict(zip(map(tuple, rows.states.tolist()), rows.values.tolist(), strict=True))
        result[state] = rows.diagonal.item()
        return result
