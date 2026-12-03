"""Synchronous failure boundaries for precision-aware sample-parallel work."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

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
    error = None
    try:
        result = operation(*args, **kwargs)
    except Exception as exc:
        error = exc
    code = 0 if error is None else (1 if isinstance(error, NumericalFailure) else 2)
    status = int(parallel.max_(torch.tensor(code, dtype=torch.int32, device=device)).item())
    if status == 2:
        if error is not None and code == 2:
            raise error
        raise RuntimeError(f"rank-local {operation.__qualname__} failed on another rank") from error
    if status == 1:
        name = operation.__qualname__
        detail = str(error) if error is not None else "numerical failure on another rank"
        raise NumericalFailure(f"{name}: {detail}") from error
    return result
