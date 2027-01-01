"""Independent observable estimators for variational states."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from operator import index
from typing import Literal

import torch

from nqs_torch.hamiltonian._providers import _RowOperator
from nqs_torch.local_energy._api import _local_energy
from nqs_torch.local_energy._values import _unique_centers
from nqs_torch.memory import MemoryPolicy, _resource_limit, _ValueTuning
from nqs_torch.sampler import SampleBatch
from nqs_torch.wavefunction import inference_chunk_size

from ._audit import SpectrumAudit, audit_subspace
from ._ci_vmc import ci_vmc_gradient
from ._cross_state import (
    SubspaceEstimate,
    SubspaceObservations,
    estimate_subspace,
)
from ._density import OneBodyDensity
from ._distribution import ConfigurationDistribution
from ._kramers import KramersAudit, KramersObservations
from ._lanczos import (
    LanczosWavefunction,
    OneStepLanczos,
    OneStepLanczosResult,
    projected_energy_diagnostic,
)
from ._nes_matrix import NESMatrixEstimate, estimate_nes_matrix
from ._observations import Observations, observe_counts
from ._phase import direct_energy_gradient
from ._pt2 import PT2Estimate, stochastic_pt2
from ._refinement import (
    ModelSpaceRefinement,
    ModelSpaceRefinementResult,
)
from ._ritz import GeneralizedRitzResult, solve_generalized_ritz, subspace_principal_angles
from ._sparse_basis import SparseBasis
from ._spectrum import ReferenceOverlap, RootTracking, reference_overlap
from ._spin import OneBodyOperator, SpinCorrelationOperator, SpinSquaredOperator

__all__ = [
    "ConfigurationDistribution",
    "GeneralizedRitzResult",
    "KramersAudit",
    "KramersObservations",
    "LanczosWavefunction",
    "LocalEnergyEstimator",
    "ModelSpaceRefinement",
    "ModelSpaceRefinementResult",
    "NESMatrixEstimate",
    "Observations",
    "OneBodyDensity",
    "OneBodyOperator",
    "OneStepLanczos",
    "OneStepLanczosResult",
    "PT2Estimate",
    "stochastic_pt2",
    "ReferenceOverlap",
    "RootTracking",
    "SpectrumAudit",
    "SparseBasis",
    "SpinCorrelationOperator",
    "SpinSquaredOperator",
    "SubspaceEstimate",
    "SubspaceObservations",
    "audit_subspace",
    "ci_vmc_gradient",
    "direct_energy_gradient",
    "estimate_nes_matrix",
    "estimate_subspace",
    "observe_counts",
    "projected_energy_diagnostic",
    "reference_overlap",
    "solve_generalized_ritz",
    "subspace_principal_angles",
]


@dataclass(frozen=True)
class LocalEnergyEstimator:
    """Configure a row estimator; the caller owns the independent RNG stream."""

    method: str = "exact"
    threshold: float = 0.0
    n_draws: int = 100
    chunk_size: int | Literal["auto"] | None = None
    execution: str = "auto"

    amplitude_cache_bytes: int | Literal["auto"] = 0
    reuse_sample_logs: bool = True
    _memory: MemoryPolicy | None = field(default=None, kw_only=True, repr=False, compare=False)
    _neighbor_graph: object = field(default=None, kw_only=True, repr=False, compare=False)
    _centers_unique: bool = field(default=False, kw_only=True, repr=False, compare=False)
    _center_index: list | None = field(default=None, kw_only=True, repr=False, compare=False)
    _share: Callable | None = field(default=None, kw_only=True, repr=False, compare=False)
    _value_tuning: _ValueTuning | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def __call__(
        self,
        H: _RowOperator,
        model: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return self._evaluate(H, model, x, generator=generator)

    @property
    def _chunk(self):
        # A standalone estimator has no state plan to size its value batches.
        return 4096 if self.chunk_size is None else self.chunk_size

    def _evaluate(self, H, model, x, *, generator=None, known=None):
        chunk_size = self._chunk
        if (
            self.method == "direct"
            and self.threshold != 0
            and self.execution == "auto"
            and isinstance(x, torch.Tensor)
        ):
            rows = _resource_limit(
                chunk_size, 4096, name="estimator chunk_size", memory=self._memory
            )
            suggestion = inference_chunk_size(model, device=x.device, chunk_size=rows)
            if suggestion is not None and suggestion < rows:
                chunk_size = index(suggestion)
        inverse = None
        dims = None
        if (
            not self._centers_unique
            and len(x) > 1
            and (self.method == "exact" or self.threshold == 0)
        ):
            original = x
            if self._memory is None:
                x, inverse = torch.unique(x, dim=0, return_inverse=True)
            else:
                x, inverse, dims = _unique_centers(H, x, self.execution)
            if self._center_index is not None and not original.is_inference():
                coalesced = (x, inverse) if len(x) < len(original) else (None, None)
                self._center_index.append((original, original._version, *coalesced))
        result = _local_energy(
            H,
            model,
            x,
            method=self.method,
            threshold=self.threshold,
            n_draws=self.n_draws,
            chunk_size=chunk_size,
            execution=self.execution,
            generator=generator,
            amplitude_cache_bytes=self.amplitude_cache_bytes,
            known=known,
            memory=self._memory,
            graph=self._neighbor_graph,
            validated_dims=dims,
            tuning=self._value_tuning,
            share=self._share,
        )
        return result if inverse is None else result[inverse]

    def estimate_batch(
        self,
        H: _RowOperator,
        model: Callable[[torch.Tensor], torch.Tensor],
        samples: SampleBatch,
        *,
        generator: torch.Generator | None,
        chunk_size: int,
        known_logs: torch.Tensor | None = None,
    ) -> Observations:
        """Compute means and within-row moments for independent repeated draws."""
        evaluate = self
        if known_logs is not None:
            evaluate = partial(self._evaluate, known=(samples.configurations, known_logs))
        if samples.counts is None or self.method == "exact" or self.threshold == 0:
            return Observations(evaluate(H, model, samples.configurations, generator=generator))
        limit = _resource_limit(
            self._chunk, chunk_size, name="estimator chunk_size", memory=self._memory
        )
        return observe_counts(evaluate, H, model, samples, generator, min(chunk_size, limit))
