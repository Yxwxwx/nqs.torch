"""Paired spectral uncertainties and comparison of physical Ritz states."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.distributed import SampleParallel

from ._cross_state import SubspaceEstimate, _check_measurement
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


@dataclass(frozen=True)
class ReferenceOverlap:
    """Normalized external-state overlaps and angles to the physical Ritz span."""

    overlaps: torch.Tensor
    principal_cosines: torch.Tensor

    @property
    def overlap_squared(self) -> torch.Tensor:
        """Return |<external i | Ritz j>|², retaining the original external columns."""
        return self.overlaps.abs().square()

    @property
    def captured_weight(self) -> torch.Tensor:
        """Projection of each normalized external state onto all retained roots."""
        return self.overlap_squared.sum(1)


@torch.no_grad()
def reference_overlap(
    estimate: SubspaceEstimate,
    amplitudes: torch.Tensor,
    *,
    parallel: SampleParallel = SampleParallel(),
    rank_tol: float = 1e-10,
) -> ReferenceOverlap:
    """Compare any number of FCI or MPS columns on retained common physical rows.

    Supply raw coefficients [local draws, external states] in the same orbital
    order, electron Fock convention and row order as the retained batch. For a
    complete FCI table index by space.index.rank(batch.configurations) first.
    With sampling the measure must cover both families. This computation does
    not evaluate the Hamiltonian on external states or change the Ritz gauge.
    """
    device = estimate.energies.device

    def prepare():
        rows = estimate.observations
        if rows is None:
            raise ValueError("reference_overlap requires retain_observations=True")
        if not 0 < rank_tol < 1:
            raise ValueError("rank_tol must be strictly between zero and one")
        if amplitudes.ndim != 2 or len(amplitudes) != len(rows.weights) or not amplitudes.shape[1]:
            raise ValueError("expected reference amplitudes [local draws, external states]")
        if not (amplitudes.is_floating_point() or amplitudes.is_complex()):
            raise TypeError("expected real or complex reference amplitudes")
        keep = rows.weights > 0
        ref = amplitudes.to(device=device, dtype=torch.complex128)[keep]
        if not ref.isfinite().all():
            raise ValueError("nonfinite reference amplitudes")
        log_u = rows.batch.log_measure.to(device=device, dtype=torch.float64)[keep]
        logabs = ref.abs().log() - 0.5 * log_u[:, None]
        peaks = logabs.amax(0) if len(ref) else logabs.new_full((ref.shape[1],), -torch.inf)
        psi = rows.amplitudes[keep] @ estimate.eigenvectors
        return ref, logabs, peaks, psi, rows.weights[keep]

    with coordination_scope(parallel, device):
        ref, logabs, peaks, psi, weights = before_collective(prepare)
        _check_measurement(
            parallel, n_ref=ref.shape[1], roots=estimate.effective_rank, tolerance=rank_tol
        )
        peak = parallel.max_(peaks)
        if not peak.isfinite().all():
            raise ValueError("unobserved or zero reference column")

        def moments():
            f = ref.sgn() * (logabs - peak).exp()
            bra = (weights[:, None] * f).mH
            return bra @ torch.cat((f, psi.to(f.dtype)), dim=1)

        joint = parallel.sum_(before_collective(moments))
        n = ref.shape[1]
        gram, cross = joint[:, :n], joint[:, n:]
        norm = gram.diagonal().real.sqrt()
        gram = gram / norm[:, None] / norm[None, :]
        cross = cross / norm[:, None]
        eig, vec = torch.linalg.eigh((gram + gram.mH) * 0.5)
        if eig[0] <= rank_tol * eig[-1]:
            raise ValueError("external reference columns are rank deficient on the measured rows")
        frame = (vec.mH @ cross) / eig.sqrt()[:, None]
        return ReferenceOverlap(cross, torch.linalg.svdvals(frame).clamp_max(1))
