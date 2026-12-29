"""Resolve Hamiltonian row providers independently of the wavefunction consumer."""

from typing import Callable, NamedTuple

import torch

from .._dispatch import (
    TRITON_COMPACT_MAX_SLOTS,
    TRITON_PADDED_LATTICE_MIN_SITES,
    use_nvidia_triton,
    use_triton_reduction,
)
from ..hilbert import Space
from ._operator import Hamiltonian
from ._providers import (
    PackedRows,
    _prepared,
    _row_capacity,
    _row_query,
    _uses_compiled_rows,
    prepare_connections,
)


class ExactRows(NamedTuple):
    evaluate: Callable
    row_chunk: int
    capacity: int | None = None
    fused: bool = False
    stream: bool = False
    padded_lattice: bool = False
    compiled: bool = False


def configurations_for_rows(h, x, execution):
    space = getattr(h, "space", None)
    if isinstance(h, Hamiltonian):
        x = h.space.check(x, execution=execution)
    elif (
        not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or x.is_floating_point()
        or x.is_complex()
        or x.dtype == torch.bool
    ):
        raise TypeError("configurations must be an integer torch tensor [B,L]")
    else:
        x = x.to(torch.int64)
    return x, space.dims if isinstance(space, Space) else None


def _compiled_evaluator(h, execution, *, padded=False):
    def evaluate(x):
        packed = h._packed_rows(x, execution, padded=padded)
        if packed is not None:
            return PackedRows(*packed)
        if (
            h._definition is not None
            and use_nvidia_triton(x.device, execution)
            and len(x) * h._plan._total < 2**63
        ):
            from ._path_masks import path_masks

            masks = path_masks(h._plan, x.device)
            if masks is not None:
                centers, rows = masks.rows(x, h._plan.constant)
                return PackedRows(centers, rows, masks.bits)
        return h._plan.rows(x)

    return evaluate


def exact_rows(h, x, chunk_size, execution, nvidia):
    prepared = _prepared(
        h, x.device, execution, padded_dtype=getattr(h, "dtype", None) if nvidia else None
    )
    if prepared is not None:
        limit = (1 << 21) // max(1, prepared.capacity or 0)
        return ExactRows(prepared.evaluate, min(chunk_size, max(1, limit)), prepared.capacity)
    if not _uses_compiled_rows(h):
        capacity = _row_capacity(h)
        limit = 64 if capacity is None else max(1, (1 << 21) // max(1, capacity))
        return ExactRows(
            _row_query(h, execution, opaque_keyword=True), min(chunk_size, limit), capacity
        )

    width = x.shape[1]
    plan = h._plan
    cpu_packed = x.device.type == "cpu" and width * getattr(plan, "bits", 2) <= 64
    logical = (
        getattr(plan, "logical", None) if execution == "auto" and (nvidia or cpu_packed) else None
    )
    molecule = logical is not None and logical.supports(x.device, nvidia)
    capacity = logical.slots if molecule and logical is not None else plan.row_capacity
    slots = capacity if molecule else getattr(plan, "slot_count", capacity)
    limit = max(1, (1 << 21) // max(1, slots))
    row_chunk = min(chunk_size, limit)
    stream = (
        molecule
        and logical is not None
        and nvidia
        and (logical.bits * width > 64 or slots > TRITON_COMPACT_MAX_SLOTS)
    )
    fused = use_triton_reduction(nvidia, h.dtype, capacity, molecule)
    padded_lattice = h._definition is not None and width >= TRITON_PADDED_LATTICE_MIN_SITES
    if fused and len(x) > row_chunk and padded_lattice and h._exchange is not None:
        # Reuse distinct neighbor evaluations across rows while bounding each model chunk.
        row_chunk = min(4 * chunk_size, limit)
    padded = fused and ((molecule and not stream) or padded_lattice)
    return ExactRows(
        _compiled_evaluator(h, execution, padded=padded),
        row_chunk,
        capacity,
        fused,
        stream,
        padded_lattice,
        compiled=True,
    )


def semistochastic_rows(h, x, execution, nvidia):
    prepared = _prepared(h, x.device, execution)
    if prepared is not None:
        return prepared.evaluate, prepared.capacity or 0, None
    if not _uses_compiled_rows(h):
        return _row_query(h, execution, opaque_keyword=True), _row_capacity(h) or 0, None
    logical = getattr(h._plan, "logical", None) if nvidia else None
    return _compiled_evaluator(h, execution), h._plan.row_capacity, logical


def direct_plan(h, *, threshold, device, execution):
    plan = prepare_connections(h, threshold=threshold, device=device, execution=execution)
    if plan is None:
        raise ValueError(
            "direct connections are unavailable for this Hamiltonian; "
            "use method='semistochastic' for exact-row sampling"
        )
    packed = (
        execution == "auto"
        and device.type == "cuda"
        and getattr(plan, "packed_slots", 0) > 0
        and callable(getattr(plan, "sample_packed", None))
    )
    return plan, packed
