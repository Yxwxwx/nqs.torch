"""Paired spectral uncertainties and comparison of physical Ritz states."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ._cross_state import SubspaceEstimate
from ._jackknife import _jackknife_components, _jackknife_error


@dataclass(frozen=True)
class RootTracking:
    """Rows index reference Ritz states and columns index the current energy order.

    The assignment maximizes the total squared overlap. At degeneracies the
    principal cosines of a cluster are invariant under rotations within it.
    """

    overlap_squared: torch.Tensor
    assignment: tuple[int, ...]
    principal_cosines: torch.Tensor
    cluster_cosines: dict[tuple[int, ...], torch.Tensor]


def _track_roots(reference: SubspaceEstimate, current: SubspaceEstimate, parallel) -> RootTracking:
    from scipy.optimize import linear_sum_assignment

    old, new = reference.observations, current.observations
    assert old is not None and new is not None
    left = old.amplitudes @ reference.eigenvectors
    right = new.amplitudes @ current.eigenvectors
    dtype = torch.promote_types(left.dtype, right.dtype)
    cross = parallel.sum_((old.weights[:, None] * left).to(dtype).mH @ right.to(dtype))
    square = cross.abs().square()
    _, order = linear_sum_assignment(square.cpu().numpy(), maximize=True)
    assignment = tuple(map(int, order))
    clusters = {}
    for group in reference.sampling_diagnostics["degenerate_clusters"]:
        if len(group) > 1:
            block = cross[group][:, [assignment[i] for i in group]]
            clusters[tuple(group)] = torch.linalg.svdvals(block).clamp_max(1)
    return RootTracking(square, assignment, torch.linalg.svdvals(cross).clamp_max(1), clusters)


def _spectrum(roots: torch.Tensor) -> torch.Tensor:
    """Append every positive-order energy difference in lower-triangle order."""
    k = roots.shape[-1]
    high, low = torch.tril_indices(k, k, offset=-1, device=roots.device)
    return torch.cat((roots, roots[..., high] - roots[..., low]), dim=-1)


def _uncertainty(
    result: SubspaceEstimate, confidence: float
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Root covariance and simultaneous half widths for all roots and gaps."""
    replicas = result.jackknife_energies
    if result.sampling_diagnostics["statistical_status"] == "exact_sum":
        n = result.effective_rank
        return result.energies.new_zeros(n, n), result.energies.new_zeros(n * (n + 1) // 2)
    if replicas is None:
        return None, None

    from scipy.special import stdtrit

    m = len(replicas)
    unit, scale = _jackknife_components(replicas)
    cov = ((m - 1) / m) * (unit.T @ unit)
    cov = (cov * scale) * scale[:, None]
    # Difference within each replica to retain correlations, including tiny splittings.
    errors = _jackknife_error(_spectrum(replicas))
    critical = -float(stdtrit(m - 1, (1 - confidence) / (2 * len(errors))))
    return cov, critical * errors
