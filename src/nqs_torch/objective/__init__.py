"""Variational and supervised objectives independent of concrete models and drivers."""

from ._autoregressive import autoregressive_loss
from ._direct_ar import DirectAR
from ._joint import JointPenalty
from ._joint_controls import AdaptiveAlpha, wheeler_lambda_c, wheeler_weights_from_lambda_c
from ._nes import NES
from ._overlap import AdaptiveBetaSchedule, OverlapPenalty, SubspaceProjectorPenalty
from ._protocols import ExcitedObjective, ObjectiveEvaluation

__all__ = [
    "AdaptiveAlpha",
    "DirectAR",
    "JointPenalty",
    "wheeler_lambda_c",
    "wheeler_weights_from_lambda_c",
    "AdaptiveBetaSchedule",
    "ExcitedObjective",
    "NES",
    "ObjectiveEvaluation",
    "OverlapPenalty",
    "SubspaceProjectorPenalty",
    "autoregressive_loss",
]
