"""Bind exact bra rows to a sector without exposing operator internals to solvers."""

from functools import partial
from operator import index

import torch

from . import Connections, PackedConnections, PackedRows, _row_query, _uses_compiled_rows
from ._local_rows import _external_rows, _prepared, _row_capacity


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
        prepared = _prepared(h, device, execution)
        compiled = prepared is None and _uses_compiled_rows(h)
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
            query = _row_query(h, execution, validated=True)
            self._query = query if compiled else partial(_external_rows, query)
            capacity = _row_capacity(h)
        else:
            self._query = prepared.evaluate
            capacity = prepared.capacity
        self.capacity = max(0, self.index.dimension - 1) if capacity is None else index(capacity)
        if self.capacity < 0:
            raise ValueError("row_capacity must be nonnegative")

    def evaluate(self, x) -> Connections:
        result = self._query(x)
        if isinstance(result, PackedRows):
            if not isinstance(result.connections, PackedConnections):
                raise TypeError("ED requires compact PackedConnections")
            result = result.connections.unpack(x.shape[1], result.bits)
        if self._compiled:
            return result
        diagonal, offsets, states, values = result
        if self.dtype == torch.float64 and (diagonal.is_complex() or values.is_complex()):
            raise TypeError("complex rows require a complex128 Hamiltonian")
        counts = offsets.diff()
        if not bool(
            (offsets[0] == 0)
            & (offsets[-1] == len(values))
            & ((counts >= 0) & (counts <= self.capacity)).all()
        ):
            raise ValueError("invalid row offsets or row capacity exceeded")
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
