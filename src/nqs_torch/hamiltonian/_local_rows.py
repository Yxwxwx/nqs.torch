"""Resolve Hamiltonian row providers independently of the wavefunction consumer."""

from functools import partial
from operator import index
from typing import Callable, NamedTuple

import torch

from .._dispatch import (
    TRITON_COMPACT_MAX_SLOTS,
    TRITON_PADDED_LATTICE_MIN_SITES,
    use_nvidia_triton,
    use_triton_reduction,
)
from ..hilbert import Space
from . import (
    Connections,
    Hamiltonian,
    PackedConnections,
    PackedRows,
    PaddedConnections,
    PreparedRows,
    _row_query,
    _uses_compiled_rows,
    prepare_connections,
    prepare_rows,
)


class ExactRows(NamedTuple):
    evaluate: Callable
    row_chunk: int
    capacity: int | None = None
    fused: bool = False
    stream: bool = False
    padded_lattice: bool = False
    compiled: bool = False


def _row_capacity(h):
    """Return the declared bound on non-diagonal entries, when available."""
    if _uses_compiled_rows(h):
        return h._plan.row_capacity
    capacity = getattr(h, "row_capacity", None)
    if capacity is None:
        return None
    capacity = index(capacity)
    if capacity < 0:
        raise ValueError("row_capacity must be nonnegative")
    return capacity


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


def _prepared(h, device, execution, *, default_capacity=None, padded_dtype=None):
    source = prepare_rows(h, device=device, execution=execution) if execution == "auto" else None
    if source is None:
        return None
    if not isinstance(source, PreparedRows) or not callable(source.evaluate):
        raise TypeError("prepare_rows must return PreparedRows with a callable evaluator")
    capacity = default_capacity if source.capacity is None else index(source.capacity)
    if capacity is not None and capacity < 0:
        raise ValueError("PreparedRows.capacity must be nonnegative")
    evaluate = partial(
        _external_rows, source.evaluate, capacity=capacity, padded_dtype=padded_dtype
    )
    return PreparedRows(evaluate, capacity)


def _external_rows(evaluate, x, *, capacity=None, padded_dtype=None):
    result = evaluate(x)
    packed = isinstance(result, PackedRows)
    rows = result.connections if packed else result
    if not isinstance(
        rows, (Connections, PackedConnections, PaddedConnections) if packed else Connections
    ):
        raise TypeError("row evaluator must return Connections or PackedRows")
    if any(not isinstance(t, torch.Tensor) or t.device != x.device for t in rows):
        raise ValueError("connection tensors must be on the configuration device")
    if rows.diagonal.shape != (len(x),):
        raise ValueError("expected one diagonal per row")
    states, values = rows.states, rows.values
    padded = isinstance(rows, PaddedConnections)
    if padded:
        if values.ndim != 2 or len(values) != len(x):
            raise ValueError("expected padded coefficients [batch, slots]")
        if capacity is not None and values.shape[1] > capacity:
            raise ValueError("padded row capacity exceeded")
    else:
        offsets = rows.row_offsets
        if offsets.shape != (len(x) + 1,) or offsets.dtype != torch.int64 or values.ndim != 1:
            raise ValueError("expected int64 offsets and flat coefficients")
        # Sampling consumes offsets before the reduction can validate them.
        valid = (
            (offsets[0] == 0) & (offsets[-1] == len(values)) & (offsets[1:] >= offsets[:-1]).all()
        )
        if capacity is not None:
            valid &= (offsets.diff() <= capacity).all()
        if not bool(valid):
            raise ValueError("invalid row offsets or row capacity exceeded")
    if not packed:
        if states.dtype != torch.int64 or states.shape != (len(values), x.shape[1]):
            raise ValueError("expected int64 [connections, sites] targets")
        return result
    centers, _, bits = result
    bits = index(bits)
    words = max(1, (bits * x.shape[1] + 63) // 64)
    prefix = () if words == 1 else (words,)
    if (
        not isinstance(centers, torch.Tensor)
        or centers.device != x.device
        or centers.dtype not in (torch.int32, torch.int64)
        or centers.shape != (*prefix, len(x))
        or states.dtype != centers.dtype
        or states.shape not in ((*prefix, values.numel()), (*prefix, *values.shape))
        or bits not in (1, 2)
        or (centers.dtype == torch.int32 and bits * x.shape[1] > 32)
    ):
        raise ValueError("packed rows require matching center and target codes, word axis first")
    if not padded:
        return result
    if (
        padded_dtype == values.dtype
        and rows.diagonal.dtype == torch.float64
        and use_triton_reduction(True, values.dtype, values.shape[1], True)
    ):
        # A zero slot can carry an arbitrary sentinel. Never pass it to a wavefunction.
        targets = torch.where(
            values != 0, states.reshape(*prefix, *values.shape), centers[..., None]
        )
        rows = PaddedConnections(
            rows.diagonal.resolve_neg().contiguous(),
            targets.flatten(-2),
            values.resolve_conj().resolve_neg().contiguous(),
        )
    else:
        rows = result.compact_connections()
    return PackedRows(centers, rows, bits)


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
