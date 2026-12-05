"""Numerical controls for wavefunction evaluation and variational derivatives."""

from contextlib import contextmanager

import torch

from ._precision.policy import PrecisionPolicy
from ._precision.runtime import PrecisionExecution, dense, precision_regions
from ._wavefunction import model_device, wavefunction_values

__all__ = ["PrecisionPolicy", "dense", "evaluate", "precision_regions", "precision_scope"]


@contextmanager
def precision_scope(
    model, precision: PrecisionPolicy | str | None = "reference", *, role="value", device=None
):
    """Apply one resolved strategy to wavefunction operations in this scope."""
    execution = PrecisionExecution(
        model, model_device(model) if device is None else device, precision
    )
    with execution.scope(role):
        yield execution.report()


def evaluate(model, x, *, precision: PrecisionPolicy | str | None = "reference", role="value"):
    """Evaluate logψ on x. The derivative role retains the active autograd graph."""
    with precision_scope(model, precision, role=role, device=x.device):
        if role == "value":
            with torch.no_grad():
                return wavefunction_values(model, x)
        return wavefunction_values(model, x)
