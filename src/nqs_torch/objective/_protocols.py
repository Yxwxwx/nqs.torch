"""Explicit protocols and evaluation payloads for excited-state and multi-state objectives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import torch

from nqs_torch.gradient._amplitude import AmplitudeTangentOperator, RealParameterLayout
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.sampler import MeasureBatch, TupleBatch

if TYPE_CHECKING:
    from nqs_torch.vqs import MultiState


def _rank_tolerance(value: float) -> float:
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
    measure: MeasureBatch | TupleBatch | list[MeasureBatch] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    revision: tuple[tuple[int, int], ...] = ()


class ExcitedObjective(Protocol):
    """Objective interface shared by overlap penalties and NES."""

    def evaluate(
        self, H: _ActionOperator, state: MultiState, /, *, need_tangent: bool = False
    ) -> ObjectiveEvaluation: ...
