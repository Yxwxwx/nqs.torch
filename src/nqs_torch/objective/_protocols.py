"""Explicit protocols and evaluation payloads for excited-state and multi-state objectives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from nqs_torch.gradient._amplitude import AmplitudeTangentOperator, RealParameterLayout
from nqs_torch.gradient._ipi import IPILinearSystem


def _rank_tolerance(value):
    tolerance = float(value)
    if not 0 <= tolerance < 1:
        raise ValueError("rank_tol must be finite and in [0, 1)")
    return tolerance


@dataclass(frozen=True)
class ObjectiveEvaluation:
    """Explicit objective value, force, tangent/metric operator, and diagnostics.

    Natural-gradient solvers consume ``force``, ``tangent``, and ``target`` explicitly
    and never reconstruct an implicit single-state energy covariance RHS.
    """

    loss: torch.Tensor
    physical_energy: torch.Tensor
    energy_imag: torch.Tensor
    force: torch.Tensor
    layout: RealParameterLayout
    tangent: AmplitudeTangentOperator | None = None
    target: torch.Tensor | None = None
    measure: Any = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    revision: tuple = ()
    ipi: IPILinearSystem | None = None


class ExcitedObjective(Protocol):
    """Objective interface shared by overlap penalties and NES."""

    def evaluate(self, H, state, *, need_tangent: bool = False) -> ObjectiveEvaluation: ...
