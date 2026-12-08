"""Explicit protocols and evaluation payloads for excited-state and multi-state objectives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from nqs_torch.gradient._amplitude import AmplitudeTangentOperator, RealParameterLayout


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


class ExcitedObjective(Protocol):
    """Protocol implemented by Route A (OverlapPenalty) and Route B (NES)."""

    def evaluate(self, H, state, *, need_tangent: bool = False) -> ObjectiveEvaluation: ...
