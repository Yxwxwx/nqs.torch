"""Synchronous failure boundaries for precision-aware sample-parallel work."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Callable, cast

import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel

_COORDINATE: ContextVar[tuple[SampleParallel, torch.Tensor, torch.cuda.Stream | None] | None] = (
    ContextVar("nqs_torch_precision_coordinate", default=None)
)


class NumericalFailure(Exception):
    """A calculation failed before any optimizer update could be applied."""


class NumericalValueError(ValueError, NumericalFailure):
    """Invalid wavefunction values or observable statistics."""


class NumericalSolverError(RuntimeError, NumericalFailure):
    """A nonfinite or inadmissible natural-gradient solution."""


@contextmanager
def coordination_scope(parallel, device):
    """Keep cooperating ranks on the same collective schedule during an attempt."""
    context = None
    if parallel.group is not None:
        stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda" and dist.get_backend(parallel.group) == "nccl"
            else None
        )
        # The caching allocator can reuse storage still in flight on its allocation stream.
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            flag = torch.empty((), dtype=torch.int32, device=device)
        context = parallel, flag, stream
    token = _COORDINATE.set(context)
    try:
        yield
    finally:
        _COORDINATE.reset(token)


def coordinated():
    return _COORDINATE.get() is not None


def before_collective[**P, T](operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Rendezvous after rank-local work and before its callers communicate."""
    context = _COORDINATE.get()
    if context is None:
        return operation(*args, **kwargs)
    parallel, flag, stream = context
    result, error, code = _call_local(operation, args, kwargs)
    with torch.profiler.record_function("vmc::status_rendezvous"):
        if stream is not None and not torch.cuda.is_current_stream_capturing():
            # Run the host-known status rendezvous off the compute stream so
            # asynchronous compute kernels can overlap with in-flight collectives.
            with torch.cuda.stream(stream):
                status = int(parallel.max_(flag.fill_(code)).item())
        else:
            status = int(parallel.max_(flag.fill_(code)).item())
    _raise_collective_failure(operation, error, status)
    return cast(T, result)


def optional_collective[T](
    operation: Callable[..., T], parallel, device, *args, metadata=(), **kwargs
) -> tuple[T | None, tuple]:
    """Agree on an optional rank-local result, optionally gathering integer metadata."""
    if parallel.group is None:
        return operation(*args, **kwargs), (metadata,) if metadata else ()
    result, error, code = _call_local(operation, args, kwargs)
    local = 1 + code if code else int(result is None)
    if metadata:
        payload = torch.tensor((local, *metadata), dtype=torch.int64, device=device)
        rows = payload.new_empty((parallel.size, len(payload)))
        with torch.profiler.record_function("vmc::communication"):
            dist.all_gather(list(rows.unbind()), payload, group=parallel.group)
        records = rows.tolist()
        status = max(row[0] for row in records)
        collected = tuple(tuple(row[1:]) for row in records)
    else:
        status = int(parallel.max_(torch.tensor(local, dtype=torch.int32, device=device)).item())
        collected = ()
    if status > 1:
        _raise_collective_failure(operation, error, status - 1)
    return (None if status else result), collected


def _call_local[T](
    operation: Callable[..., T], args, kwargs
) -> tuple[T | None, Exception | None, int]:
    try:
        return operation(*args, **kwargs), None, 0
    except Exception as error:
        if isinstance(error, (MemoryError, torch.OutOfMemoryError)):
            return None, error, 3
        return None, error, 1 if isinstance(error, NumericalFailure) else 2


def _raise_collective_failure(operation, error, status):
    name = getattr(operation, "__qualname__", type(operation).__qualname__)
    if status == 3:
        if isinstance(error, (MemoryError, torch.OutOfMemoryError)):
            raise error
        raise MemoryError(f"rank-local {name} exceeded memory on another rank") from error
    if status == 2:
        if error is not None and not isinstance(error, NumericalFailure):
            raise error
        raise RuntimeError(f"rank-local {name} failed on another rank") from error
    if status == 1:
        detail = str(error) if error is not None else "numerical failure on another rank"
        raise NumericalFailure(f"{name}: {detail}") from error
