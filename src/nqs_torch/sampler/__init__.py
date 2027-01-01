"""Rank-local sampling and persistent chains."""

from collections.abc import Iterable
from typing import Unpack

from nqs_torch.hilbert import Space

from ._ar_born import AutoregressiveBorn
from ._autoregressive import AutoregressiveSampler
from ._batches import QuaternionicMeasure
from ._born import born_log_marginal_bound
from ._exact import ExactSampler
from ._gfmc import fixed_node_step
from ._metropolis import (
    MetropolisSampler,
    ParallelTempering,
    SamplerState,
    _ChainOptions,
    _HasSpace,
)
from ._multistate import (
    ExactSum,
    GuidedMixture,
    MeasureBatch,
    MeasureSamplerState,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
)
from ._positive_pairs import PairPilot, PositivePairMetropolis
from ._quaternionic import QuaternionicMetropolis
from ._state import SampleBatch, Sampler


def MetropolisFermionHop(
    space: Space, *, bonds: Iterable[Iterable[int]] | None = None, **kwargs: Unpack[_ChainOptions]
) -> MetropolisSampler:
    """Propose single excitations, optionally restricted to undirected site pairs."""
    from .rules import FermionHopRule, UniformExcitationRule

    rule = (
        FermionHopRule(bonds, active=True)
        if bonds is not None
        else UniformExcitationRule(include_doubles=False)
    )
    return MetropolisSampler(space, rule=rule, **kwargs)


def MetropolisHamiltonian(
    hamiltonian: _HasSpace, **kwargs: Unpack[_ChainOptions]
) -> MetropolisSampler:
    """Draw off-diagonal neighbors of a Hamiltonian with a declared space."""
    from .rules import HamiltonianRule

    return MetropolisSampler(hamiltonian.space, rule=HamiltonianRule(hamiltonian), **kwargs)


__all__ = [
    "AutoregressiveBorn",
    "AutoregressiveSampler",
    "ExactSampler",
    "fixed_node_step",
    "ExactSum",
    "GuidedMixture",
    "MeasureBatch",
    "MeasureSamplerState",
    "MetropolisFermionHop",
    "MetropolisHamiltonian",
    "MetropolisSampler",
    "NESMetropolis",
    "ParallelTempering",
    "PairPilot",
    "PositivePairMetropolis",
    "QuaternionicMeasure",
    "QuaternionicMetropolis",
    "SampleBatch",
    "Sampler",
    "SamplerState",
    "TupleBatch",
    "TupleSamplerState",
    "born_log_marginal_bound",
]
