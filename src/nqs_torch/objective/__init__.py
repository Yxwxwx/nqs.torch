"""Variational and supervised objectives independent of concrete models and drivers."""

from ._autoregressive import autoregressive_loss
from ._ipi import BlockIPI
from ._nes import NES
from ._overlap import AdaptiveBetaSchedule, OverlapPenalty, SubspaceProjectorPenalty
from ._protocols import ExcitedObjective, ObjectiveEvaluation
from ._shifted import ShiftedTarget

__all__ = [
    "AdaptiveBetaSchedule",
    "ExcitedObjective",
    "BlockIPI",
    "NES",
    "ObjectiveEvaluation",
    "OverlapPenalty",
    "ShiftedTarget",
    "SubspaceProjectorPenalty",
    "autoregressive_loss",
]
