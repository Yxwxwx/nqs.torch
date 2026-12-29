"""Bind user-defined and compiled bra rows to one device and execution policy."""

from functools import partial
from inspect import Parameter, signature
from operator import index
from typing import Callable, NamedTuple, Protocol, cast

import torch

from nqs_torch._dispatch import use_triton_reduction
from nqs_torch._extensions import _operation

from ._operator import Hamiltonian
from ._packed import PackedConnections, PaddedConnections, compact_torch
from ._proposal import _DirectProposal
from ._rows import Connections


class _RowOperator(Protocol):
    """Operator metadata shared by native rows and registered adapters."""

    @property
    def dtype(self) -> torch.dtype: ...


class _ConnectionSource(Protocol):
    def connections(self, x: torch.Tensor, /) -> Connections: ...


# Raw actions also accept operators whose coefficients supply the dtype at evaluation.
type _ActionOperator = _RowOperator | _ConnectionSource


class PackedRows(NamedTuple):
    """Low-site-first center and target codes, [N] or int64 [words, N]."""

    centers: torch.Tensor
    connections: PackedConnections | PaddedConnections
    bits: int

    def compact_connections(self) -> PackedConnections:
        """Discard padding in row order, keeping the word axis even on empty batches."""
        rows = self.connections
        if isinstance(rows, PaddedConnections):
            codes = rows.states.reshape(*self.centers.shape[:-1], *rows.values.shape)
            return compact_torch(rows.diagonal, codes, rows.values)
        return rows


class PreparedRows(NamedTuple):
    """Device-local evaluator and optional upper bound on off-diagonal entries per row."""

    evaluate: Callable[[torch.Tensor], Connections | PackedRows]
    capacity: int | None = None

    def unpacked(self, x: torch.Tensor) -> Connections:
        """Return public int64 targets, discarding padded slots before unpacking."""
        result = self.evaluate(x)
        if isinstance(result, PackedRows):
            return result.compact_connections().unpack(x.shape[1], result.bits)
        return result


@_operation
def prepare_rows(
    prepare: Callable[..., PreparedRows | None],
    *,
    device: torch.device | str,
    execution: str = "auto",
) -> PreparedRows | None:
    """Select an optional exact-row evaluator, or return None to use connections."""
    return _with_execution(prepare, execution, opaque_keyword=True)(device=device)


def _uses_compiled_rows(h):
    """Private row plans may bypass only an unmodified built-in provider."""
    return type(h) is Hamiltonian and "connections" not in vars(h)


def _with_execution(method, execution, *, opaque_keyword=False):
    """Bind the optional selector once, without catching errors from user code."""
    try:
        parameters = signature(method).parameters.values()
    except (TypeError, ValueError):
        accepts_keyword = opaque_keyword  # Preserve the caller's established native signature.
    else:
        accepts_keyword = any(
            p.kind == Parameter.VAR_KEYWORD
            or (
                p.name == "execution"
                and p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            )
            for p in parameters
        )
    return partial(method, execution=execution) if accepts_keyword else method


@_operation
def prepare_connections(
    prepare: Callable[..., _DirectProposal | None],
    *,
    threshold: float,
    device: torch.device | str,
    execution: str = "auto",
) -> _DirectProposal | None:
    """Resolve a direct proposal supplied by the operator or a registered adapter."""
    if getattr(prepare, "__func__", None) is Hamiltonian.prepare_connections:
        source = cast(Hamiltonian, getattr(prepare, "__self__"))
        if getattr(source.connections, "__func__", None) is not Hamiltonian.connections:
            return None
        return prepare(threshold=threshold, device=device, execution=execution)
    return _with_execution(prepare, execution)(threshold=threshold, device=device)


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


def external_provider(
    h, device, execution, *, default_capacity=None, padded_dtype=None, opaque_keyword=False
):
    """Bind custom rows once per operation. None selects the built-in compiled path."""
    source = prepare_rows(h, device=device, execution=execution) if execution == "auto" else None
    if source is None:
        if _uses_compiled_rows(h):
            return None
        source = PreparedRows(
            _with_execution(h.connections, execution, opaque_keyword=opaque_keyword)
        )
    if not isinstance(source, PreparedRows) or not callable(source.evaluate):
        raise TypeError("prepare_rows must return PreparedRows with a callable evaluator")
    capacity = _row_capacity(h) if source.capacity is None else index(source.capacity)
    if capacity is None:
        capacity = default_capacity
    if capacity is not None and capacity < 0:
        raise ValueError("PreparedRows.capacity must be nonnegative")
    evaluate = partial(
        _external_rows,
        source.evaluate,
        capacity=capacity,
        padded_dtype=padded_dtype,
        dtype=getattr(h, "dtype", None),
    )
    return PreparedRows(evaluate, capacity)


def bind_rows(h, device, execution):
    """Provide public target configurations for rows already checked against the space."""
    source = external_provider(h, device, execution)
    if source is not None:
        return source
    return PreparedRows(partial(h._rows_checked, execution=execution), h._plan.row_capacity)


def _external_rows(evaluate, x, *, capacity, padded_dtype, dtype):
    result = evaluate(x)
    packed = isinstance(result, PackedRows)
    rows = result.connections if packed else result
    if not isinstance(rows, (PackedConnections, PaddedConnections) if packed else Connections):
        raise TypeError("row evaluator must return Connections or PackedRows with packed targets")
    if any(not isinstance(t, torch.Tensor) or t.device != x.device for t in rows):
        raise ValueError("connection tensors must be on the configuration device")
    if rows.diagonal.shape != (len(x),):
        raise ValueError("expected one diagonal per row")
    states, values = rows.states, rows.values
    if dtype in (torch.float32, torch.float64) and (
        values.is_complex() or rows.diagonal.is_complex()
    ):
        raise TypeError("complex rows require a complex Hamiltonian")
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
