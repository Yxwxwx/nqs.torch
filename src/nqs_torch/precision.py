"""Numerical controls for wavefunction evaluation and variational derivatives."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

import torch

from ._precision.policy import PrecisionPolicy
from ._precision.runtime import PrecisionExecution, PrecisionReport, dense, precision_regions
from ._wavefunction import model_device, wavefunction_values

__all__ = [
    "PrecisionPolicy",
    "PrecisionReport",
    "dense",
    "evaluate",
    "precision_regions",
    "precision_scope",
]


@contextmanager
def precision_scope(
    model: Callable[[torch.Tensor], torch.Tensor],
    precision: PrecisionPolicy | str | None = None,
    *,
    role: Literal["value", "derivative"] = "value",
    device: torch.device | str | None = None,
) -> Iterator[PrecisionReport]:
    """Apply one resolved strategy to wavefunction operations in this scope."""
    execution = PrecisionExecution(
        model, model_device(model) if device is None else device, precision
    )
    with execution.scope(role):
        yield execution.report()


def evaluate(
    model: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    precision: PrecisionPolicy | str | None = None,
    role: Literal["value", "derivative"] = "value",
) -> torch.Tensor:
    """Evaluate logψ on x. The derivative role retains the active autograd graph."""
    with precision_scope(model, precision, role=role, device=x.device):
        if role == "value":
            with torch.no_grad():
                return wavefunction_values(model, x)
        return wavefunction_values(model, x)
