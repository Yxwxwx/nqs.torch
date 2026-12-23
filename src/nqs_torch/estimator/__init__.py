"""Independent observable estimators for variational states."""

from dataclasses import dataclass, field
from functools import partial
from operator import index
from typing import Literal

import torch

from nqs_torch.local_energy._api import _local_energy, _unique_centers
from nqs_torch.memory import MemoryPolicy, _resource_limit, _ValueTuning
from nqs_torch.wavefunction import inference_chunk_size

from ._cross_state import (
    GeneralizedRitzResult,
    SubspaceEstimate,
    estimate_subspace,
    solve_generalized_ritz,
    subspace_principal_angles,
)
from ._inwo import (
    CrossReplicaResidualResult,
    FrozenProjectionResult,
    INWODeployState,
    PairedValidationResult,
    ProtectedBasisResult,
    ResidualCouplingResult,
    SecondaryBlockResult,
    VariationalRitzResult,
    build_secondary_columns,
    compute_cross_replica_residual,
    compute_residual_coupling,
    draw_fixed_quota_full_support_panel,
    evaluate_inwo_action,
    evaluate_inwo_action_pair,
    evaluate_inwo_state,
    evaluate_paired_validation_groups,
    fit_frozen_projection,
    fold_first_cycle_coefficients,
    physical_subspace_angles,
    protect_and_orthonormalize,
    solve_exact_external_correction,
    solve_inwo_variational_ritz,
)
from ._nes_matrix import NESMatrixEstimate, estimate_nes_matrix
from ._nwo import (
    NWOBlock,
    NWOPanelMoments,
    NWOReadoutResult,
    NWOReference,
    estimate_nwo,
    readout_nwo_ab_panels,
    solve_nwo_ritz_from_moments,
    solve_raw_nonhermitian_diagnostic,
)
from ._nwo_phase1 import (
    NWOAnalyticAnchor,
    NWOSelectionResult,
    QProjectedFamily,
    anchor_exact_gram_and_b_overlap,
    audit_nwo_abc,
    audit_nwo_split_abc,
    audit_unmasked_states_abc,
    collect_split_panel_moments,
    compute_c_screen,
    estimate_nwo_reference_memory_bytes,
    eval_split_panel_vy,
    match_refreshed_uv,
    pattern_mean_diagonal,
    select_nwo_a1_a2,
)
from ._nwo_sds import (
    NWOSplitBasisMap,
    build_protected_external_transform,
    build_sds_basis_map,
    check_projected_curvature,
    decompose_p_residual,
    solve_anchor_galerkin,
    subspace_overlap_cos2,
    track_roots_by_u,
)
from ._observations import Observations, observe_counts
from ._phase import direct_energy_gradient
from ._shifted import ShiftedEstimate, estimate_shifted_target
from ._spin import OneBodyOperator, SpinSquaredOperator
from ._vnwo import (
    VNWODeployState,
    evaluate_vnwo_action,
    evaluate_vnwo_action_pair,
    evaluate_vnwo_state,
    solve_full_vnwo_ritz_from_moments,
)

__all__ = [
    "CrossReplicaResidualResult",
    "FrozenProjectionResult",
    "GeneralizedRitzResult",
    "INWODeployState",
    "LocalEnergyEstimator",
    "NESMatrixEstimate",
    "PairedValidationResult",
    "ProtectedBasisResult",
    "ResidualCouplingResult",
    "SecondaryBlockResult",
    "VariationalRitzResult",
    "NWOAnalyticAnchor",
    "NWOBlock",
    "NWOPanelMoments",
    "NWOReadoutResult",
    "NWOReference",
    "NWOSelectionResult",
    "NWOSplitBasisMap",
    "Observations",
    "OneBodyOperator",
    "QProjectedFamily",
    "ShiftedEstimate",
    "SpinSquaredOperator",
    "SubspaceEstimate",
    "VNWODeployState",
    "anchor_exact_gram_and_b_overlap",
    "audit_nwo_abc",
    "audit_nwo_split_abc",
    "audit_unmasked_states_abc",
    "build_protected_external_transform",
    "build_sds_basis_map",
    "build_secondary_columns",
    "check_projected_curvature",
    "collect_split_panel_moments",
    "compute_c_screen",
    "compute_cross_replica_residual",
    "compute_residual_coupling",
    "decompose_p_residual",
    "direct_energy_gradient",
    "draw_fixed_quota_full_support_panel",
    "estimate_nes_matrix",
    "estimate_nwo",
    "estimate_nwo_reference_memory_bytes",
    "estimate_shifted_target",
    "estimate_subspace",
    "eval_split_panel_vy",
    "evaluate_inwo_action",
    "evaluate_inwo_action_pair",
    "evaluate_inwo_state",
    "evaluate_paired_validation_groups",
    "evaluate_vnwo_action",
    "evaluate_vnwo_action_pair",
    "evaluate_vnwo_state",
    "fit_frozen_projection",
    "fold_first_cycle_coefficients",
    "match_refreshed_uv",
    "observe_counts",
    "pattern_mean_diagonal",
    "physical_subspace_angles",
    "protect_and_orthonormalize",
    "readout_nwo_ab_panels",
    "select_nwo_a1_a2",
    "solve_anchor_galerkin",
    "solve_exact_external_correction",
    "solve_full_vnwo_ritz_from_moments",
    "solve_generalized_ritz",
    "solve_inwo_variational_ritz",
    "solve_nwo_ritz_from_moments",
    "solve_raw_nonhermitian_diagnostic",
    "subspace_overlap_cos2",
    "subspace_principal_angles",
    "track_roots_by_u",
]


@dataclass(frozen=True)
class LocalEnergyEstimator:
    """Configure a row estimator; the caller owns the independent RNG stream."""

    method: str = "exact"
    threshold: float = 0.0
    n_draws: int = 100
    chunk_size: int | Literal["auto"] = 4096
    execution: str = "auto"

    amplitude_cache_bytes: int | Literal["auto"] = 0
    reuse_sample_logs: bool = True
    _memory: MemoryPolicy | None = field(default=None, kw_only=True, repr=False, compare=False)
    _neighbor_graph: object = field(default=None, kw_only=True, repr=False, compare=False)
    _centers_unique: bool = field(default=False, kw_only=True, repr=False, compare=False)
    _center_index: list | None = field(default=None, kw_only=True, repr=False, compare=False)
    _value_tuning: _ValueTuning | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def __call__(self, H, model, x, *, generator=None):
        return self._evaluate(H, model, x, generator=generator)

    def _evaluate(self, H, model, x, *, generator=None, known=None):
        chunk_size = self.chunk_size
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
        )
        return result if inverse is None else result[inverse]

    def estimate_batch(self, H, model, samples, *, generator, chunk_size, known_logs=None):
        """Compute means and within-row moments for independent repeated draws."""
        evaluate = self
        if known_logs is not None:
            evaluate = partial(self._evaluate, known=(samples.configurations, known_logs))
        if samples.counts is None or self.method == "exact" or self.threshold == 0:
            return Observations(evaluate(H, model, samples.configurations, generator=generator))
        limit = _resource_limit(
            self.chunk_size, chunk_size, name="estimator chunk_size", memory=self._memory
        )
        return observe_counts(evaluate, H, model, samples, generator, min(chunk_size, limit))
