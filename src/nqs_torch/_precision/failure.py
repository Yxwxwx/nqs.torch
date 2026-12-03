"""Synchronous failure boundaries for precision-aware sample-parallel work."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

_COORDINATE = ContextVar("nqs_torch_precision_coordinate", default=None)


class NumericalFailure(Exception):
    """A calculation failed before any optimizer update could be applied."""


class NumericalValueError(ValueError, NumericalFailure):
    """Invalid wavefunction values or observable statistics."""


class NumericalSolverError(RuntimeError, NumericalFailure):
    """A nonfinite or inadmissible natural-gradient solution."""


@contextmanager
def coordination_scope(parallel, device):
    """Keep cooperating ranks on the same collective schedule during an attempt."""
    token = _COORDINATE.set((parallel, device) if parallel.group is not None else None)
    try:
        yield
    finally:
        _COORDINATE.reset(token)


def coordinated():
    return _COORDINATE.get() is not None


def before_collective(operation, *args, **kwargs):
    """Rendezvous after rank-local work and before its callers communicate."""
    context = _COORDINATE.get()
    if context is None:
        return operation(*args, **kwargs)
    parallel, device = context
    result, error, code = _call_local(operation, args, kwargs)
    status = int(parallel.max_(torch.tensor(code, dtype=torch.int32, device=device)).item())
    _raise_collective_failure(operation, error, status)
    return result


def optional_collective(operation, parallel, device, *args, metadata=(), **kwargs):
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


def _call_local(operation, args, kwargs):
    try:
        return operation(*args, **kwargs), None, 0
    except Exception as error:
        return None, error, 1 if isinstance(error, NumericalFailure) else 2


def _raise_collective_failure(operation, error, status):
    if status == 2:
        if error is not None and not isinstance(error, NumericalFailure):
            raise error
        raise RuntimeError(f"rank-local {operation.__qualname__} failed on another rank") from error
    if status == 1:
        name = operation.__qualname__
        detail = str(error) if error is not None else "numerical failure on another rank"
        raise NumericalFailure(f"{name}: {detail}") from error
