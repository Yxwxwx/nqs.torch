"""Variational and supervised objectives independent of concrete models and drivers."""

from ._autoregressive import autoregressive_loss
from ._nes import NES
from ._overlap import AdaptiveBetaSchedule, OverlapPenalty, SubspaceProjectorPenalty
from ._protocols import ExcitedObjective, ObjectiveEvaluation

__all__ = [
    "AdaptiveBetaSchedule",
    "ExcitedObjective",
    "NES",
    "ObjectiveEvaluation",
    "OverlapPenalty",
    "SubspaceProjectorPenalty",
    "autoregressive_loss",
]
