"""Paired Ritz spectra and uncertainty from independent groups of complete tuples."""

from dataclasses import dataclass

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import SampleBatch, TupleBatch
from nqs_torch.stats import SamplingStats
from nqs_torch.stats._sampling import _sampling_panel

from ._jackknife import _jackknife_components
from ._ritz import GeneralizedRitzResult, solve_generalized_ritz
from ._spectrum import _spectrum


@dataclass(frozen=True)
class KramersObservations:
    """Rank-local group before shape fitting. Both row arrays use exp(-scale)."""

    batch: TupleBatch
    phi: torch.Tensor
    action: torch.Tensor
    scale: torch.Tensor
    log_t: torch.Tensor | None
    fit_phi: torch.Tensor | None = None
    fit_mass: torch.Tensor | None = None


@dataclass(frozen=True)
class KramersAudit:
    """Pooled doublet energies followed by all E_i - E_j, ordered by i then j < i.

    Errors and bias use leave-one-group-out refits. Mixing diagnostics use
    tuple influences conditional on the pooled fit, followed by occupations
    of adjacent spinor pairs. Only the jackknife includes refitting noise.
    """

    seed: int
    energies: torch.Tensor
    values: torch.Tensor
    covariance: torch.Tensor
    bias: torch.Tensor
    jackknife_values: torch.Tensor
    group_values: torch.Tensor
    overlap: torch.Tensor
    hamiltonian: torch.Tensor
    raw_splittings: torch.Tensor
    diagnostics: dict[str, object]
    mixing: tuple[SamplingStats, ...]
    observations: tuple[KramersObservations, ...] | None

    @property
    def complete(self) -> bool:
        """Whether all deletions succeeded and all doublets are individually resolved."""
        return (
            not self.diagnostics.get("failed_deletions")
            and "cluster_bootstrap" not in self.diagnostics
        )

    @property
    def gaps(self) -> torch.Tensor:
        return self.values[len(self.energies) :]

    @property
    def standard_errors(self) -> torch.Tensor:
        return self.covariance.diagonal().sqrt()


def _dual(m: torch.Tensor) -> torch.Tensor:
    # J M* J† in the adjacent gauge.
    i = torch.arange(len(m), device=m.device)
    signs = 1 - 2 * ((i[:, None] + i) & 1)
    return signs * m[i[:, None] ^ 1, i ^ 1].conj()


def paired_ritz(overlap: torch.Tensor, hamiltonian: torch.Tensor, rank_tol: float):
    """Keep raw defects and unconstrained splittings before projecting the two matrices."""
    if len(overlap) % 2:
        raise ValueError("expected an even number of Kramers columns")
    options = dict(require_full_rank=True, compute_nes_direct=False)
    unpaired = solve_generalized_ritz(overlap, hamiltonian, rank_tol=rank_tol, **options)
    splittings = unpaired.energies[1::2] - unpaired.energies[::2]
    defects = {}

    def project(m, label):
        dual = _dual(m)
        norm = m.norm().clamp_min(torch.finfo(m.real.dtype).tiny)
        defects[label + "_antihermitian"] = float((m - m.mH).norm() / norm)
        defects[label + "_self_dual"] = float((m - dual).norm() / norm)
        return 0.5 * m + 0.5 * dual

    # The common Ritz solver takes the Hermitian parts and insists on full rank.
    result = solve_generalized_ritz(
        project(overlap, "S"), project(hamiltonian, "F"), rank_tol=rank_tol, **options
    )
    return result, splittings, defects


def paired_statistics(
    groups: tuple[KramersObservations, ...],
    phi: torch.Tensor,
    action: torch.Tensor,
    result: GeneralizedRitzResult,
    parallel: SampleParallel,
    n_chains: int,
    max_lag: int,
) -> tuple[SamplingStats, ...]:
    d = phi.shape[1]
    psi = phi @ result.eigenvectors
    residual = action @ result.eigenvectors - psi * result.energies
    # A tuple, not a row or column, is the observation unit. Trace each doublet.
    influence = (psi.conj() * residual).real.reshape(-1, d, d // 2, 2).sum((1, 3)) * 0.5
    x = torch.cat([g.batch.configurations for g in groups])
    occupation = x.double().mean(1).unflatten(-1, (-1, 2)).sum(-1)
    chains, times = [], []
    for i, group in enumerate(groups):
        batch = group.batch
        if batch.chain_ids is None or batch.time_ids is None:
            raise ValueError("paired audit requires unmerged ordered chains")
        chains.append(batch.chain_ids + i * n_chains)
        times.append(batch.time_ids)
    draws = SampleBatch(x.flatten(1), chain_ids=torch.cat(chains), time_ids=torch.cat(times))
    series = torch.cat((_spectrum(influence), occupation), 1)
    return _sampling_panel(draws, series.unbind(1), parallel=parallel, max_lag=max_lag)


def refit_uncertainty(
    point: torch.Tensor, replicas: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bias and covariance in the same coordinates as the pooled values."""
    n = len(replicas)
    u, scale = _jackknife_components(replicas)
    cov = ((n - 1) / n) * (u.T @ u)
    return (n - 1) * (replicas - point).mean(0), (cov * scale) * scale[:, None]


def unresolved_pairs(energies, covariance, gap_tol):
    """Join adjacent doublets within an absolute tolerance or two gap standard errors."""
    k = len(energies)
    hi, lo = torch.tril_indices(k, k, offset=-1, device=energies.device)
    se = covariance.diagonal()[k:][hi - lo == 1].sqrt()
    adjacent = energies.diff()
    close = (adjacent <= gap_tol) | (adjacent <= 2 * se)
    clusters = []
    begin = 0
    for end, join in enumerate([*close.tolist(), False], 1):
        if not join:
            if end > begin + 1:
                clusters.append((begin, end))
            begin = end
    return clusters


_CLUSTER_SEED_TAG = 0x10000000


def cluster_bootstrap(groups, clusters, gram, reference, refit, seed, replicates):
    """Measure whole-cluster centroids and projectors in the pooled physical metric."""
    from nqs_torch._precision.failure import NumericalFailure

    rng = torch.Generator(device="cpu").manual_seed(seed ^ _CLUSTER_SEED_TAG)
    draws = torch.randint(groups, (replicates, groups), generator=rng, device="cpu")
    chol = torch.linalg.cholesky(0.5 * (gram + gram.mH)).mH

    def project(vectors, first, end):
        return torch.linalg.qr(chol @ vectors[:, 2 * first : 2 * end], mode="reduced").Q

    bases = [project(reference, i, j) for i, j in clusters]
    samples = []
    failures = {}
    for index, selection in enumerate(draws.tolist()):
        try:
            result = refit(selection)[-1]
        except (ValueError, NumericalFailure) as exc:
            failures[str(index)] = str(exc)
            continue
        row = []
        for (i, j), basis in zip(clusters, bases, strict=True):
            u = project(result.eigenvectors, i, j)
            cos = torch.linalg.svdvals(basis.mH @ u).clamp_max(1)
            # The Frobenius norm of the difference of the two orthogonal projectors.
            distance = (2 * (1 - cos.square()).sum()).sqrt()
            row.append(
                torch.stack((result.energies[2 * i : 2 * j].mean(), cos[-1].acos(), distance))
            )
        samples.append(torch.stack(row))
    report = dict(
        members=[list(range(i, j)) for i, j in clusters],
        replicates=replicates,
        valid=len(samples),
        failed=failures,
        seed=rng.initial_seed(),
    )
    if samples:
        values = torch.stack(samples)
        quantiles = values.quantile(values.new_tensor([0.025, 0.5, 0.975]), dim=0)
        report.update(
            centroid_quantiles=quantiles[:, :, 0].T.tolist(),
            max_angle_rad_quantiles=quantiles[:, :, 1].T.tolist(),
            projector_distance_quantiles=quantiles[:, :, 2].T.tolist(),
        )
    return report
