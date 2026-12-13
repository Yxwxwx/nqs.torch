"""Independent cross-state subspace estimation, generalized Ritz solver, and transition observables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import amplitude_from_logs, log_scale_axes, model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.local_energy._action import ActionMethod, apply_operator, apply_operator_pair
from nqs_torch.local_energy._api import _unique_state_rows

from ._spin import SpinSquaredOperator


@dataclass(frozen=True)
class GeneralizedRitzResult:
    """Generalized Ritz result with the supplied Gram spectrum and equilibrated rank."""

    energies: torch.Tensor
    eigenvectors: torch.Tensor
    gram_eigenvalues: torch.Tensor
    effective_rank: int
    rank_deficient: bool
    orthonormality_error: float
    anti_hermitian_S_norm: float
    anti_hermitian_H_norm: float
    min_gram_eigenvalue: float
    nes_direct_eigenvalues: torch.Tensor | None = None


@dataclass(frozen=True)
class SubspaceEstimate:
    """Frozen-parameter subspace S/H/O estimate, Ritz roots, transitions, and diagnostics."""

    energies: torch.Tensor
    eigenvectors: torch.Tensor
    overlap: torch.Tensor
    normalized_overlap: torch.Tensor
    hamiltonian: torch.Tensor
    gram_eigenvalues: torch.Tensor
    effective_rank: int
    rank_deficient: bool
    orthonormality_error: float
    anti_hermitian_S_norm: float
    anti_hermitian_H_norm: float
    physical_residual_norms: torch.Tensor | None = None
    variances: torch.Tensor | None = None
    spin_squared: torch.Tensor | None = None
    spin_variances: torch.Tensor | None = None
    observables: dict[str, torch.Tensor] = field(default_factory=dict)
    raw_observables: dict[str, torch.Tensor] = field(default_factory=dict)
    nes_direct_eigenvalues: torch.Tensor | None = None
    energy_errors: torch.Tensor | None = None
    gap_errors: torch.Tensor | None = None
    log_scales: torch.Tensor | None = None
    sampling_diagnostics: dict[str, Any] = field(default_factory=dict)
    jackknife_energies: torch.Tensor | None = None

    @property
    def energy_sum_error(self) -> torch.Tensor | None:
        """Jackknife SE of the sum over roots, including correlations between roots."""
        if self.jackknife_energies is None:
            return None
        return _jackknife_error(self.jackknife_energies.sum(dim=-1))


def _gram_column_norms(overlap: torch.Tensor) -> torch.Tensor:
    diagonal = overlap.diagonal(dim1=-2, dim2=-1).real
    return diagonal.abs().sqrt().masked_fill(diagonal == 0, 1.0)


def _divide_ritz_coordinates(matrix: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if matrix.is_complex():
        return torch.view_as_complex(torch.view_as_real(matrix.resolve_conj()) / scale[..., None])
    return matrix / scale


def _equilibrate_ritz(matrix: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    rows, columns = norms.unsqueeze(-1), norms.unsqueeze(-2)
    products = rows * columns
    subnormal = products < torch.finfo(norms.dtype).tiny
    # Both norms are below one for subnormal products, so divide by them separately.
    first = torch.where(subnormal, rows, 1.0)
    last = torch.where(subnormal, columns, products)
    return _divide_ritz_coordinates(_divide_ritz_coordinates(matrix, first), last)


def _hermitian_part(matrix: torch.Tensor) -> torch.Tensor:
    summed = matrix + matrix.mH
    return torch.where(summed.isfinite(), 0.5 * summed, 0.5 * matrix + 0.5 * matrix.mH)


def _scaled_frobenius(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    components = torch.view_as_real(matrix.resolve_conj()) if matrix.is_complex() else matrix
    peak = components.abs().amax()
    scale = peak.masked_fill(peak == 0, 1.0)
    return scale, torch.linalg.vector_norm(_divide_ritz_coordinates(matrix, scale))


def _antihermitian_norm(matrix: torch.Tensor, tolerance: float | None, name: str) -> float:
    difference = matrix - matrix.mH
    finite_difference = difference.isfinite().all()
    skew = torch.where(finite_difference, difference, 0.5 * matrix - 0.5 * matrix.mH)
    scale, defect = _scaled_frobenius(skew)
    defect = defect * torch.where(finite_difference, 0.5, 1.0)
    norm = float(defect * scale)
    if tolerance is None:
        return norm
    if tolerance == 0:
        exceeds = not torch.equal(matrix, matrix.mH)
    else:
        matrix_scale, matrix_norm = _scaled_frobenius(matrix)
        common = torch.maximum(scale, matrix_scale)
        limit = torch.maximum(
            common.new_tensor(tolerance) / common,
            tolerance * (matrix_norm * (matrix_scale / common)),
        )
        exceeds = bool(defect * (scale / common) > limit)
    if exceeds:
        raise ValueError(f"{name} matrix anti-Hermitian component {norm:.3e} exceeds tolerance")
    return norm


def solve_generalized_ritz(
    overlap: torch.Tensor,
    hamiltonian: torch.Tensor,
    *,
    rank_tol: float = 1e-10,
    require_full_rank: bool = False,
    hermitian_tol: float | None = None,
    compute_nes_direct: bool = True,
) -> GeneralizedRitzResult:
    """Solve H C = S C diag(E) with rank tested in unit-norm column coordinates.

    The eigenvectors are returned in the supplied coordinates, as are the Gram
    spectrum and anti-Hermitian norms. The complex spectrum of ``S^{-1} H`` is
    retained separately as ``nes_direct_eigenvalues`` when available.
    """
    if (
        overlap.ndim != 2
        or overlap.shape[0] != overlap.shape[1]
        or overlap.shape != hamiltonian.shape
    ):
        raise ValueError("overlap and hamiltonian must be matching square [K, K] matrices")
    k = overlap.shape[0]
    dtype = (
        torch.complex128 if (overlap.is_complex() or hamiltonian.is_complex()) else torch.float64
    )
    S_raw = overlap.detach().to(dtype)
    H_raw = hamiltonian.detach().to(dtype)

    if not torch.isfinite(S_raw).all() or not torch.isfinite(H_raw).all():
        raise ValueError("overlap and hamiltonian matrices must be finite")

    ah_s = _antihermitian_norm(S_raw, hermitian_tol, "overlap")
    ah_h = _antihermitian_norm(H_raw, hermitian_tol, "Hamiltonian")

    norms = _gram_column_norms(S_raw)
    S_balanced = _equilibrate_ritz(S_raw, norms)
    H_balanced = _equilibrate_ritz(H_raw, norms)
    if not torch.isfinite(S_balanced).all() or not torch.isfinite(H_balanced).all():
        raise ValueError("overlap and Hamiltonian must remain finite after column equilibration")
    S_herm = _hermitian_part(S_balanced)
    H_herm = _hermitian_part(H_balanced)

    gram_eigs, U = torch.linalg.eigh(S_herm)
    min_eig = float(gram_eigs[0].item())
    max_eig = float(gram_eigs[-1].item())
    if max_eig <= 0.0:
        raise ValueError(f"overlap Gram matrix has nonpositive spectrum (max eig = {max_eig:.3e})")
    if min_eig < -max(1e-8, rank_tol) * max_eig:
        raise ValueError(
            f"overlap Gram matrix has significant negative eigenvalue {min_eig:.3e} "
            f"(max eig = {max_eig:.3e}); check sampling weights or Hermiticity"
        )

    keep = gram_eigs > rank_tol * max_eig
    eff_rank = int(keep.sum().item())
    rank_deficient = eff_rank < k
    if require_full_rank and rank_deficient:
        raise ValueError(
            f"subspace Gram matrix is rank-deficient: effective rank {eff_rank} < K={k} "
            f"(eigenvalues={gram_eigs.tolist()})"
        )
    if eff_rank == 0:
        raise ValueError("subspace Gram matrix has zero effective rank")

    U_keep = U[:, keep]
    s_keep = gram_eigs[keep]
    W = U_keep * s_keep.rsqrt()[None, :]
    H_white = W.mH @ H_herm @ W
    H_white = _hermitian_part(H_white)
    energies, V = torch.linalg.eigh(H_white)
    balanced_vectors = W @ V

    ident = torch.eye(eff_rank, dtype=dtype, device=balanced_vectors.device)
    ortho_err = float(
        torch.linalg.norm(balanced_vectors.mH @ S_herm @ balanced_vectors - ident).item()
    )

    nes_direct = None
    if compute_nes_direct and not rank_deficient:
        try:
            nes_mat = torch.linalg.solve(S_balanced, H_balanced)
            nes_direct = torch.linalg.eigvals(nes_mat)
            nes_direct = nes_direct[nes_direct.real.argsort(stable=True)]
        except RuntimeError:
            nes_direct = None

    supplied_gram_eigs = torch.linalg.eigvalsh(_hermitian_part(S_raw))
    return GeneralizedRitzResult(
        energies=energies.to(torch.float64),
        eigenvectors=_divide_ritz_coordinates(balanced_vectors, norms[:, None]),
        gram_eigenvalues=supplied_gram_eigs,
        effective_rank=eff_rank,
        rank_deficient=rank_deficient,
        orthonormality_error=ortho_err,
        anti_hermitian_S_norm=ah_s,
        anti_hermitian_H_norm=ah_h,
        min_gram_eigenvalue=float(supplied_gram_eigs[0].item()),
        nes_direct_eigenvalues=nes_direct,
    )


def subspace_principal_angles(U: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute principal angles (radians) and projector distance ||P_U - P_V||_F between subspaces.

    Inputs ``U`` [D, m] and ``V`` [D, n] need not be orthonormal. The smaller
    numerical rank determines the number of angles. Each unmatched dimension
    contributes one to the squared distance, even for nested spans.
    """
    if U.ndim != 2 or V.ndim != 2 or U.shape[0] != V.shape[0]:
        raise ValueError("subspaces must be matrices with the same number of rows")
    dtype = torch.complex128 if (U.is_complex() or V.is_complex()) else torch.float64

    def basis(x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype)
        if not x.numel():
            return x[:, :0]
        # A column's arbitrary wavefunction normalization must not decide its rank.
        peak = x.abs().amax(dim=0)
        q, r = torch.linalg.qr(x / torch.where(peak > 0, peak, 1.0), mode="reduced")
        # QR alone fills missing dimensions with arbitrary orthogonal vectors.
        left, sigma, _ = torch.linalg.svd(r, full_matrices=False)
        tol = max(x.shape) * torch.finfo(sigma.dtype).eps * sigma[0]
        rank = int((sigma > tol).sum())
        return q if rank == q.shape[1] else q @ left[:, :rank]

    qu, qv = basis(U), basis(V)
    svals = torch.linalg.svdvals(qu.mH @ qv).clamp(0.0, 1.0)
    angles = torch.acos(svals)
    unmatched = abs(qu.shape[1] - qv.shape[1])
    proj_dist = float((unmatched + 2.0 * (1.0 - svals.square()).sum()).sqrt())
    return angles, proj_dist


def _wrap_states(states) -> tuple[Any, int]:
    """Accept a multi-state family or wrap a sequence in the public state container."""
    if callable(states) and (n_states := getattr(states, "n_states", None)) is not None:
        return states, int(n_states)
    if isinstance(states, torch.nn.Module):
        states = [states]
    if isinstance(states, Sequence) and not isinstance(states, (str, bytes)):
        if not states:
            raise ValueError("states sequence must be nonempty")

        from nqs_torch.models.multistate import StateCollection

        return StateCollection(states), len(states)
    raise TypeError("states must be a multi-state container or sequence of nn.Module states")


def _eval_family_amplitudes_frozen(
    family, x: torch.Tensor, log_scale: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Evaluate exp(-log_scale) * psi_a(x) [B, K] in FP64/complex128 with no_grad."""
    n = len(x)
    k = int(getattr(family, "n_states", 1))
    if n == 0:
        return torch.empty((0, k), dtype=torch.complex128, device=x.device)
    log_scale = log_scale_axes(log_scale, n, k, x.device)
    parts: list[torch.Tensor] = []
    amp_fn = getattr(family, "amplitude", None)
    for start in range(0, n, chunk_size):
        batch = x[start : start + chunk_size]
        sc = (
            log_scale[start : start + len(batch)]
            if log_scale.ndim and log_scale.shape[0] != 1
            else log_scale
        )
        if amp_fn is not None:
            val = amp_fn(batch, log_scale=sc)
        else:
            logs = family(batch)
            val = amplitude_from_logs(
                logs.to(torch.complex128 if logs.is_complex() else torch.float64), sc
            )
        parts.append(val.to(torch.complex128 if val.is_complex() else torch.float64))
    dt = parts[0].dtype
    for p in parts[1:]:
        dt = torch.promote_types(dt, p.dtype)
    return torch.cat([p.to(dt) for p in parts], dim=0)


def _column_log_scales(
    family, x: torch.Tensor, chunk_size: int, parallel: SampleParallel
) -> torch.Tensor:
    """Compute a global detached per-column peak log scale [K] for numerical balancing."""
    k = int(getattr(family, "n_states", 1))
    device = x.device

    def _local_col_peak() -> torch.Tensor:
        if len(x) == 0:
            return torch.full((k,), -torch.inf, dtype=torch.float64, device=device)
        peaks = []
        for batch in x.split(chunk_size):
            logs = family(batch).real.to(torch.float64)
            if bool(torch.isnan(logs).any()) or bool(torch.isposinf(logs).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) log-amplitude encountered during column scaling"
                )
            peaks.append(logs.amax(dim=0))
        return torch.stack(peaks, dim=0).amax(dim=0).clone()

    local_peak = before_collective(_local_col_peak)
    global_peak = parallel.max_(local_peak)
    return torch.where(global_peak.isfinite(), global_peak, torch.zeros_like(global_peak))


@dataclass(frozen=True)
class _JackknifeStats:
    """Uniform return contract for Ritz leave-one-block-out jackknife statistics (R3)."""

    energy_errors: torch.Tensor | None
    gap_errors: torch.Tensor | None
    status: str
    requested_rank: int
    full_rank: int
    min_replica_rank: int | None
    n_blocks_requested: int
    n_blocks_used: int
    invalid_blocks: int
    invalid_reasons: tuple[str, ...]
    blocking_scheme: str
    degenerate_clusters: tuple[tuple[int, ...], ...] = ()
    state_chain_importance_ess: list[float] | None = None
    energies: torch.Tensor | None = None


def _jackknife_error(replicas: torch.Tensor) -> torch.Tensor:
    n = len(replicas)
    return ((n - 1) / n * (replicas - replicas.mean(dim=0)).square().sum(dim=0)).sqrt()


def _jackknife_variance_share(replicas: torch.Tensor | None) -> list[float | None] | None:
    """Largest fraction of each root's jackknife variance due to a single block."""
    if replicas is None:
        return None
    # Subtract a common reference first, so identical replicas give exact zeros.
    delta = replicas - replicas[:1]
    deviation = (delta - delta.mean(0)).abs()
    scaled = deviation / deviation.amax(0)
    shares = scaled.square().sum(0).reciprocal()
    return [v if 0 < v <= 1 else None for v in shares.tolist()]


DEFAULT_DEGENERACY_GAP_TOL: float = 1e-5


def _find_degenerate_clusters(
    energies: torch.Tensor,
    gap_tol: float = DEFAULT_DEGENERACY_GAP_TOL,
) -> tuple[tuple[int, ...], ...]:
    """Identify contiguous near-degenerate root clusters using a shift-invariant gap threshold.

    Parameters
    ----------
    energies
        Sorted 1-D Ritz energies in the Hamiltonian's energy units (e.g., Hartree).
    gap_tol
        Nonnegative absolute energy-gap threshold in the same energy units as ``energies``
        (default ``1e-5``, i.e. 0.01 mEh when energies are in Hartree). Adjacent sorted roots
        with ``|E_{i} - E_{i-1}| <= gap_tol`` are grouped into one physical near-degenerate
        cluster. Because only energy differences are compared, the clustering is invariant to
        constant energy shifts such as adding or removing core energy ``ecore``.
    """
    if gap_tol < 0.0 or not (gap_tol == gap_tol):
        raise ValueError("gap_tol must be finite and nonnegative")
    n = len(energies)
    if n == 0:
        return ()
    vals = energies.detach().to(dtype=torch.float64).cpu().tolist()
    clusters: list[tuple[int, ...]] = []
    cur = [0]
    for idx in range(1, n):
        if abs(vals[idx] - vals[idx - 1]) <= gap_tol:
            cur.append(idx)
        else:
            clusters.append(tuple(cur))
            cur = [idx]
    clusters.append(tuple(cur))
    return tuple(clusters)


def _find_mc_unresolved_adjacent_pairs(
    energies: torch.Tensor,
    energy_errors: torch.Tensor | None,
    z_value: float = 1.96,
) -> list[list[int]]:
    """Adjacent sorted root pairs whose nominal MC intervals overlap (distinct from physical degeneracy)."""
    if energy_errors is None or len(energies) < 2 or len(energy_errors) != len(energies):
        return []
    vals = energies.detach().to(dtype=torch.float64).cpu().tolist()
    errs = energy_errors.detach().to(dtype=torch.float64).cpu().tolist()
    pairs: list[list[int]] = []
    for idx in range(1, len(vals)):
        if abs(vals[idx] - vals[idx - 1]) <= z_value * (errs[idx - 1] + errs[idx]):
            pairs.append([idx - 1, idx])
    return pairs


def _all_gather_small(obj: Any, parallel: SampleParallel) -> list[Any]:
    if parallel.group is None:
        return [obj]
    gathered: list[Any] = [None] * parallel.size
    dist.all_gather_object(gathered, obj, group=parallel.group)
    return gathered


def _largest_equal_blocks(total: int, max_blocks: int) -> int | None:
    """Return largest m in [2, min(max_blocks, total // 2)] dividing total evenly, or None."""
    upper = min(int(max_blocks), total // 2)
    for m in range(upper, 1, -1):
        if total % m == 0:
            return m
    return None


def _leave_one_block_sum(blocks: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(blocks[:1])
    left = torch.cat((zero, blocks[:-1].cumsum(0)))
    right = torch.cat((blocks[1:].flip((0,)).cumsum(0).flip((0,)), zero))
    return left + right


def _full_rank_replicas(
    overlap: torch.Tensor, hamiltonian: torch.Tensor, rank_tol: float
) -> torch.Tensor | None:
    """Batch independent full-rank Ritz solves. Leave exceptional replicas to the scalar solver."""
    dtype = torch.complex128 if overlap.is_complex() or hamiltonian.is_complex() else torch.float64
    overlap = overlap.to(dtype)
    norms = _gram_column_norms(overlap)
    gram = _hermitian_part(_equilibrate_ritz(overlap, norms))
    projected = _hermitian_part(_equilibrate_ritz(hamiltonian.to(dtype), norms))
    if not (gram.isfinite().all() & projected.isfinite().all()):
        return None
    if gram.shape[-1] == 1:
        if rank_tol >= 1 or not (gram.real > 0).all():
            return None
        energies = (projected.real / gram.real).squeeze(-1)
    else:
        try:
            values, vectors = torch.linalg.eigh(gram)
            if not (values[:, 0] > max(rank_tol, 0.0) * values[:, -1]).all():
                return None
            basis = vectors * values.rsqrt().unsqueeze(-2)
            white = _hermitian_part(basis.mH @ projected @ basis)
            if not white.isfinite().all():
                return None
            energies = torch.linalg.eigvalsh(white)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            # Some backends support individual solves only.
            return None
    return energies if energies.isfinite().all() else None


def _jackknife_ritz(
    weights: torch.Tensor,
    f: torch.Tensor,
    h: torch.Tensor,
    chain_ids: torch.Tensor | None,
    rank_tol: float,
    n_blocks: int,
    *,
    time_ids: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    parallel: SampleParallel = SampleParallel(),
    requested_rank: int | None = None,
    target_rank: int | None = None,
    main_energies: torch.Tensor | None = None,
    degeneracy_gap_tol: float = DEFAULT_DEGENERACY_GAP_TOL,
) -> _JackknifeStats:
    """Rank-preserving, distributed-composable block jackknife over Ritz energies and gaps.

    Never truncates rank-dropped replicas via ``min_len`` and never selectively drops invalid
    replicas while reporting an ordinary SE. Computes composable block sufficient statistics
    ``S_b = sum_{i in b} w_i f_i^H f_i`` and ``H_b = sum_{i in b} w_i f_i^H h_i`` across ranks
    (``O(n_blocks * K^2)`` communication, never gathering configurations or wavefunctions).
    """
    k = f.shape[1]
    req_rank = k if requested_rank is None else int(requested_rank)
    tgt_rank = req_rank if target_rank is None else int(target_rank)
    clusters = (
        _find_degenerate_clusters(main_energies, gap_tol=degeneracy_gap_tol)
        if main_energies is not None
        else ()
    )

    def _invalid(
        status: str,
        reasons: tuple[str, ...],
        *,
        scheme: str = "none",
        min_rep_rank: int | None = None,
        inv_blocks: int = 0,
        chain_ess: list[float] | None = None,
    ) -> _JackknifeStats:
        return _JackknifeStats(
            energy_errors=None,
            gap_errors=None,
            status=status,
            requested_rank=req_rank,
            full_rank=tgt_rank,
            min_replica_rank=min_rep_rank,
            n_blocks_requested=int(n_blocks),
            n_blocks_used=0,
            invalid_blocks=inv_blocks,
            invalid_reasons=reasons,
            blocking_scheme=scheme,
            degenerate_clusters=clusters,
            state_chain_importance_ess=chain_ess,
        )

    if n_blocks < 2:
        return _invalid("disabled", ("n_jackknife_blocks_less_than_2",))

    # Check if any rank carries coalesced counts (which lost chain/time sample identity)
    local_has_counts = counts is not None
    all_has_counts = _all_gather_small(local_has_counts, parallel)
    if any(all_has_counts):
        return _invalid("unavailable_metadata", ("coalesced_batch_lost_chain_structure",))

    b_local = len(weights)
    device = weights.device
    mat_dtype = f.dtype
    local_meta = {
        "n": b_local,
        "has_chain": chain_ids is not None and b_local > 0,
        "has_time": time_ids is not None and b_local > 0,
    }
    chain_inverse = None
    if chain_ids is not None and b_local > 0:
        uniq_c, chain_inverse, cnt_c = torch.unique(
            chain_ids, sorted=True, return_inverse=True, return_counts=True
        )
        local_meta["chain_counts"] = {
            int(c): int(n) for c, n in zip(uniq_c.tolist(), cnt_c.tolist(), strict=True)
        }
    else:
        local_meta["chain_counts"] = {}

    if time_ids is not None and b_local > 0 and len(local_meta["chain_counts"]) == 1:
        times = torch.unique(time_ids, sorted=True)
        local_meta.update(
            time_min=int(times[0]), time_max=int(times[-1]), time_unique_count=len(times)
        )

    all_meta = _all_gather_small(local_meta, parallel)
    b_global = sum(m["n"] for m in all_meta)
    if b_global < 4:
        return _invalid("insufficient_samples", ("fewer_than_4_global_samples",))

    any_chain = any(m["has_chain"] for m in all_meta)
    all_nonempty_have_chain = all(m["has_chain"] for m in all_meta if m["n"] > 0)
    if any_chain and not all_nonempty_have_chain:
        return _invalid("unavailable_metadata", ("inconsistent_chain_ids_across_ranks",))

    # Determine global logical block IDs [0..m-1] per local sample
    local_block_idx: torch.Tensor | None = None
    m_blocks = 0
    scheme = "none"

    if any_chain:
        global_chain_counts: dict[int, int] = {}
        for m in all_meta:
            for cid, cnt in m["chain_counts"].items():
                global_chain_counts[cid] = global_chain_counts.get(cid, 0) + cnt
        sorted_cids = sorted(global_chain_counts.keys())
        if len(sorted_cids) >= 2:
            lengths = set(global_chain_counts.values())
            if len(lengths) != 1:
                return _invalid(
                    "invalid_blocks",
                    ("unequal_chain_lengths",),
                    scheme="chain_groups",
                )
            scheme = "chain_groups"
            m_blocks = len(sorted_cids)
            if chain_inverse is None:
                local_block_idx = torch.empty(0, dtype=torch.int64, device=device)
            elif len(local_meta["chain_counts"]) == m_blocks:
                local_block_idx = chain_inverse.to(device)
            else:
                cid_to_blk = {cid: idx for idx, cid in enumerate(sorted_cids)}
                mapping = torch.tensor(
                    [cid_to_blk[c] for c in local_meta["chain_counts"]], device=device
                )
                local_block_idx = mapping[chain_inverse.to(device)]
        else:
            # Single chain globally: require valid contiguous time_ids (never slice shuffled rows)
            all_nonempty_have_time = all(m["has_time"] for m in all_meta if m["n"] > 0)
            if not all_nonempty_have_time:
                return _invalid(
                    "unavailable_metadata",
                    ("single_chain_missing_time_ids",),
                    scheme="single_chain_time_blocks",
                )
            nonempty_t = [m for m in all_meta if m["n"] > 0]
            t_min = int(min(m["time_min"] for m in nonempty_t))
            t_max = max(m["time_max"] for m in nonempty_t)
            if any(m["time_unique_count"] != m["n"] for m in nonempty_t) or (
                t_max - t_min + 1 != b_global
            ):
                return _invalid(
                    "invalid_blocks",
                    ("single_chain_noncontiguous_or_duplicate_time_ids",),
                    scheme="single_chain_time_blocks",
                )
            m_eff = _largest_equal_blocks(b_global, n_blocks)
            if m_eff is None:
                return _invalid(
                    "invalid_blocks",
                    ("cannot_partition_single_chain_into_equal_blocks",),
                    scheme="single_chain_time_blocks",
                )
            scheme = "single_chain_time_blocks"
            m_blocks = m_eff
            blk_len = b_global // m_blocks
            if b_local > 0:
                assert time_ids is not None
                local_block_idx = ((time_ids.to(torch.int64) - t_min) // blk_len).clamp(
                    0, m_blocks - 1
                )
                local_blk_counts = torch.bincount(local_block_idx, minlength=m_blocks).to(
                    dtype=torch.int64, device=device
                )
            else:
                local_block_idx = torch.empty(0, dtype=torch.int64, device=device)
                local_blk_counts = torch.zeros(m_blocks, dtype=torch.int64, device=device)
            global_blk_counts = parallel.sum_(local_blk_counts)
            if not bool((global_blk_counts == blk_len).all()):
                return _invalid(
                    "invalid_blocks",
                    ("single_chain_cross_rank_duplicate_or_unequal_time_blocks",),
                    scheme="single_chain_time_blocks",
                )
    else:
        # i.i.d. / exchangeable draws without chain structure: equal contiguous global slices
        m_eff = _largest_equal_blocks(b_global, n_blocks)
        if m_eff is None:
            return _invalid(
                "invalid_blocks",
                ("cannot_partition_samples_into_equal_blocks",),
                scheme="iid_blocks",
            )
        scheme = "iid_blocks"
        m_blocks = m_eff
        blk_len = b_global // m_blocks
        global_offset = sum(all_meta[r]["n"] for r in range(parallel.rank))
        if b_local > 0:
            g_indices = torch.arange(
                global_offset, global_offset + b_local, dtype=torch.int64, device=device
            )
            local_block_idx = g_indices // blk_len
        else:
            local_block_idx = torch.empty(0, dtype=torch.int64, device=device)

    assert local_block_idx is not None and m_blocks >= 2

    # Composable block sufficient statistics S_b and H_b: O(m_blocks * K^2) across ranks
    S_blocks_local = torch.zeros((m_blocks, k, k), dtype=mat_dtype, device=device)
    H_blocks_local = torch.zeros((m_blocks, k, k), dtype=mat_dtype, device=device)
    if b_local > 0:
        # Group once, retaining the original summation order within each block.
        order = local_block_idx.argsort(stable=True)
        sizes = torch.bincount(local_block_idx, minlength=m_blocks).tolist()
        if min(sizes) == max(sizes):
            grouped = order.view(m_blocks, -1)
            wf = f[grouped] * weights[grouped, None]
            torch.bmm(wf.mH, f[grouped], out=S_blocks_local)
            torch.bmm(wf.mH, h[grouped], out=H_blocks_local)
        else:
            # Distributed shards can own different fractions of each global block.
            for blk, rows in enumerate(order.split(sizes)):
                if len(rows):
                    wf = weights[rows, None] * f[rows]
                    S_blocks_local[blk] = wf.mH @ f[rows]
                    H_blocks_local[blk] = wf.mH @ h[rows]

    S_blocks = parallel.sum_(S_blocks_local)
    H_blocks = parallel.sum_(H_blocks_local)
    S_tot = S_blocks.sum(dim=0)
    S_omit = _leave_one_block_sum(S_blocks)
    H_omit = _leave_one_block_sum(H_blocks)
    chain_ess = None
    if scheme == "chain_groups":
        chain_mass = S_blocks.diagonal(dim1=-2, dim2=-1).real
        total_mass = S_tot.diagonal().real
        fractions = chain_mass / total_mass.masked_fill(total_mass == 0, 1.0)
        sum_squares = fractions.square().sum(dim=0)
        chain_ess = sum_squares.masked_fill(sum_squares == 0, torch.inf).reciprocal().tolist()

    min_rep_rank: int | None = tgt_rank
    stacked = _full_rank_replicas(S_omit, H_omit, rank_tol) if tgt_rank == k else None
    if stacked is None:
        eigs_list: list[torch.Tensor] = []
        invalid_blocks = 0
        invalid_reasons: list[str] = []
        min_rep_rank = None

        for S_loo, H_loo in zip(S_omit, H_omit, strict=True):
            try:
                res = solve_generalized_ritz(
                    S_loo,
                    H_loo,
                    rank_tol=rank_tol,
                    require_full_rank=False,
                    compute_nes_direct=False,
                )
            except ValueError:
                invalid_blocks += 1
                if "replica_ritz_failed" not in invalid_reasons:
                    invalid_reasons.append("replica_ritz_failed")
                min_rep_rank = 0
                continue
            rep_rank = int(res.effective_rank)
            min_rep_rank = rep_rank if min_rep_rank is None else min(min_rep_rank, rep_rank)
            if rep_rank != tgt_rank or not bool(torch.isfinite(res.energies).all()):
                invalid_blocks += 1
                reason = (
                    "replica_rank_drop" if rep_rank != tgt_rank else "replica_nonfinite_energies"
                )
                if reason not in invalid_reasons:
                    invalid_reasons.append(reason)
                continue
            eigs_list.append(res.energies)

        # Strictly refuse to emit an ordinary jackknife SE if ANY replica dropped rank or failed
        if invalid_blocks > 0 or len(eigs_list) != m_blocks:
            status = "rank_unstable" if "replica_rank_drop" in invalid_reasons else "invalid_blocks"
            return _invalid(
                status,
                tuple(invalid_reasons),
                scheme=scheme,
                min_rep_rank=min_rep_rank,
                inv_blocks=invalid_blocks,
                chain_ess=chain_ess,
            )

        stacked = torch.stack(eigs_list, dim=0)  # [m_blocks, tgt_rank]
    return _JackknifeStats(
        energies=stacked,
        energy_errors=_jackknife_error(stacked),
        gap_errors=_jackknife_error(stacked[:, 1:] - stacked[:, :1]) if tgt_rank >= 2 else None,
        status="valid",
        requested_rank=req_rank,
        full_rank=tgt_rank,
        min_replica_rank=min_rep_rank,
        n_blocks_requested=int(n_blocks),
        n_blocks_used=m_blocks,
        invalid_blocks=0,
        invalid_reasons=(),
        blocking_scheme=scheme,
        degenerate_clusters=clusters,
        state_chain_importance_ess=chain_ess,
    )


def _estimate_mcmc_tau_int(
    series: torch.Tensor,
    chain_ids: torch.Tensor | None,
    time_ids: torch.Tensor | None,
) -> float | None:
    """Estimate integrated autocorrelation time tau_int from per-chain time series."""
    if chain_ids is None or time_ids is None or len(series) < 8:
        return None
    # Stable lexicographic order, without a full-length mask per chain.
    _, lengths = torch.unique(chain_ids, sorted=True, return_counts=True)
    valid = lengths >= 4
    eligible = lengths[valid]
    if not len(eligible):
        return None
    t_len = int(eligible.min())
    starts = (lengths.cumsum(0) - lengths)[valid]
    by_time = time_ids.argsort(stable=True)
    order = by_time[chain_ids[by_time].argsort(stable=True)]
    indices = starts[:, None] + torch.arange(t_len, device=starts.device)
    mat = series[order[indices]].to(torch.float64)
    centered = mat - mat.mean()
    var = float(centered.square().mean().item())
    if var <= 1e-30:
        return 1.0
    max_lag = min(t_len // 2, 64)
    tau = 1.0
    for lag in range(1, max_lag + 1):
        cov = float((centered[:, :-lag] * centered[:, lag:]).mean().item())
        rho = cov / var
        if rho <= 0.0:
            break
        tau += 2.0 * rho
    return float(max(1.0, tau))


def _frozen_rows(space, x, log_u, execution):
    """Reuse exact actions only for rows with the same frozen measure."""
    if len(x) < 2:
        return x, log_u, None
    dims = getattr(space, "dims", None)
    if dims is not None and (
        len(dims) != x.shape[1] or not ((x >= 0) & (x < x.new_tensor(dims))).all()
    ):
        raise ValueError("physical rows contain invalid local state IDs")
    unique, inverse = _unique_state_rows(x, dims, execution)
    if len(unique) == len(x):
        return x, log_u, None
    scales = log_u.new_full((len(unique),), -torch.inf)
    scales.scatter_reduce_(0, inverse, log_u, reduce="amax")
    if not torch.equal(scales[inverse], log_u):
        return x, log_u, None
    return unique, scales, inverse


def _physical_support(x, weights, chain_ids, inverse=None):
    """Count distinct positive-weight configurations and static retained chains on this rank."""
    active = weights > 0
    if inverse is None:
        states, labels = torch.unique(x[active], dim=0, return_inverse=True)
        distinct = len(states)
    else:
        labels = inverse[active]
        distinct = len(labels.unique())
    result = {"n_distinct_physical_rows_local": distinct}
    if chain_ids is not None:
        _, chains, lengths = torch.unique(
            chain_ids.to(x.device)[active], return_inverse=True, return_counts=True
        )
        first = torch.full_like(lengths, len(x))
        last = torch.full_like(lengths, -1)
        first.scatter_reduce_(0, chains, labels, reduce="amin")
        last.scatter_reduce_(0, chains, labels, reduce="amax")
        repeated = lengths >= 2
        eligible, static = torch.stack(
            (repeated.sum(), (repeated & (first == last)).sum())
        ).tolist()
        result.update(n_chains_with_multiple_draws_local=eligible, n_static_chains_local=static)
    return result


@torch.no_grad()
def _importance_coverage(weights, amplitudes, counts, parallel):
    repeats = torch.ones_like(weights) if counts is None else counts
    # Coalesced weights include the count, but squared contributions are per draw.
    per_draw = (weights / repeats.clamp_min(1))[:, None] * amplitudes.abs().square()
    local_max = per_draw.amax(dim=0) if len(weights) else weights.new_zeros(amplitudes.shape[1])
    peak = parallel.max_(local_max)
    unit = per_draw / peak.masked_fill(peak == 0, 1)
    total = parallel.sum_((repeats[:, None] * unit).sum(dim=0))
    square = parallel.sum_((repeats[:, None] * unit.square()).sum(dim=0))
    ess = total.square() / square.masked_fill(square == 0, 1)
    max_weight = (peak != 0) / total.masked_fill(total == 0, 1)
    return ess.tolist(), max_weight.tolist()


@torch.no_grad()
def _physical_ritz_time_halves(weights, f, h, time_ids, rank_tol, parallel):
    if time_ids is None:
        bounds = [0, 0, bool(len(weights))]
    elif len(time_ids):
        bounds = [int(-time_ids.min()), int(time_ids.max()), 0]
    else:
        bounds = [-(1 << 62), -(1 << 62), 0]
    if not len(weights):
        bounds = [-(1 << 62), -(1 << 62), 0]
    neg_first, last, missing = parallel.max_(
        torch.tensor(bounds, dtype=torch.int64, device=f.device)
    ).tolist()
    first = -neg_first
    if missing or first >= last:
        return None
    if time_ids is None:
        time_ids = torch.empty(0, dtype=torch.int64, device=f.device)
    early = time_ids <= (first + last) // 2
    matrices = []
    energies = []
    ranks = []
    for mask in (early, ~early):
        w = weights * mask
        mass = parallel.sum_(w.sum())
        weighted = (w[:, None] * f).mH
        overlap = parallel.sum_(weighted @ f)
        operator = parallel.sum_(weighted @ h)
        if mass <= 0 or not bool(overlap.diagonal().real.gt(0).any()):
            return None
        overlap, operator = overlap / mass, operator / mass
        matrices.append((overlap, operator))
        result = solve_generalized_ritz(
            overlap, operator, rank_tol=rank_tol, compute_nes_direct=False
        )
        energies.append(result.energies)
        ranks.append(result.effective_rank)
    return {
        "first_time": first,
        "last_time": last,
        "ranks": ranks,
        "early_energies": energies[0].tolist(),
        "late_energies": energies[1].tolist(),
        "root_drift": (energies[1] - energies[0]).tolist() if ranks == [f.shape[1]] * 2 else None,
        "overlap_difference_norm": float(torch.linalg.matrix_norm(matrices[1][0] - matrices[0][0])),
        "hamiltonian_difference_norm": float(
            torch.linalg.matrix_norm(matrices[1][1] - matrices[0][1])
        ),
    }


@torch.no_grad()
def estimate_subspace(
    H,
    *,
    states,
    sampling,
    observables: Mapping[str, Any] | None = None,
    spin_operator: Any | None = None,
    measure_spin: bool = False,
    n_samples: int | None = None,
    seed: int = 0,
    parallel: SampleParallel = SampleParallel(),
    chunk_size: int = 4096,
    action_method: ActionMethod = "exact",
    action_threshold: float = 0.0,
    action_draws: int = 100,
    rank_tol: float = 1e-10,
    require_full_rank: bool = False,
    n_jackknife_blocks: int = 16,
    degeneracy_gap_tol: float = DEFAULT_DEGENERACY_GAP_TOL,
    execution: str = "auto",
) -> SubspaceEstimate:
    """Independently estimate physical S/H/O matrices and Ritz eigenstates on frozen states.

    Works identically for ``ExactSum`` (physical D x K enumeration, never D^K) and
    common-measure Monte Carlo samplers (``GuidedMixture`` or pre-drawn ``MeasureBatch``).
    All matrices S, H, O share the exact same frozen column scales and measure ``u(x)``,
    so the unknown normalizing factor ``Z_u`` cancels identically in Ritz roots and
    transformed transition matrix elements ``C^H O C``.

    A valid block jackknife retains the ordered leave-one-block-out Ritz spectra in
    ``jackknife_energies[block, root]``. For paired changes use the same frozen
    ``MeasureBatch`` and the same block partition in both evaluations.
    """
    family, k = _wrap_states(states)
    device = model_device(family)
    if parallel.group is not None and not coordinated():
        with coordination_scope(parallel, device):
            return estimate_subspace(
                H,
                states=family,
                sampling=sampling,
                observables=observables,
                spin_operator=spin_operator,
                measure_spin=measure_spin,
                n_samples=n_samples,
                seed=seed,
                parallel=parallel,
                chunk_size=chunk_size,
                action_method=action_method,
                action_threshold=action_threshold,
                action_draws=action_draws,
                rank_tol=rank_tol,
                require_full_rank=require_full_rank,
                n_jackknife_blocks=n_jackknife_blocks,
                degeneracy_gap_tol=degeneracy_gap_tol,
                execution=execution,
            )
    space = getattr(H, "space", getattr(family, "space", None))
    if space is None:
        raise ValueError("Hamiltonian or states must expose a Hilbert Space")

    sampling_diag: dict[str, Any] = {}
    est_gen = torch.Generator(device=device).manual_seed(
        (seed + 1000003 + 2 * parallel.rank) % (1 << 64)
    )
    smp_gen = torch.Generator(device=device).manual_seed((seed + 2 * parallel.rank) % (1 << 64))

    # Determine sampling mode by duck-typing (never importing objective or concrete models)
    if hasattr(sampling, "configurations") and hasattr(sampling, "log_measure"):
        # Pre-drawn MeasureBatch
        batch = sampling
        x = batch.configurations.to(device)
        weights = batch.normalized_weights(parallel)
        log_u = batch.log_measure.to(device=device, dtype=torch.float64)
        chain_ids = batch.chain_ids
        time_ids = getattr(batch, "time_ids", None)
        batch_counts = getattr(batch, "counts", None)
        is_exact = False
        sampling_diag = {"mode": "measure_batch", "n_rows_local": len(x)}
    elif getattr(sampling, "is_exact_sum", False):
        x = before_collective(sampling.configurations, space, device=device, parallel=parallel)
        weights = torch.ones(len(x), dtype=torch.float64, device=device)
        log_u = torch.zeros(len(x), dtype=torch.float64, device=device)
        chain_ids = None
        time_ids = None
        batch_counts = None
        is_exact = True
        sampling_diag = {
            "mode": "exact_sum",
            "n_states_local": len(x),
            "dimension": space.index.dimension,
        }
    elif hasattr(sampling, "sample_measure"):
        total_samples = 2048 if n_samples is None else int(n_samples)
        _, local_samples = parallel.partition(total_samples)
        batch, _ = sampling.sample_measure(
            space,
            family,
            n_samples=local_samples,
            generator=smp_gen,
            state=None,
            parallel=parallel,
            chunk_size=chunk_size,
        )
        x = batch.configurations.to(device)
        weights = batch.normalized_weights(parallel)
        log_u = batch.log_measure.to(device=device, dtype=torch.float64)
        chain_ids = batch.chain_ids
        time_ids = getattr(batch, "time_ids", None)
        batch_counts = getattr(batch, "counts", None)
        is_exact = False
        sampling_diag = dict(getattr(sampling, "diagnostics", {}))
        sampling_diag.setdefault("mode", "guided_mixture")
        sampling_diag["n_rows_local"] = len(x)
    else:
        raise TypeError(
            "sampling must be ExactSum, GuidedMixture, or a MeasureBatch for estimate_subspace"
        )

    # Keep every observation for statistics. Never share independent stochastic actions.
    rows, measure, inverse = x, log_u, None
    if not is_exact and action_method == "exact" and execution == "auto":
        rows, measure, inverse = before_collective(_frozen_rows, space, x, log_u, execution)

    def restore(value):
        return value if inverse is None else value[inverse]

    # Global per-column balance scale s_a (identical for f, h, and every observable o)
    col_scales = _column_log_scales(family, rows, chunk_size, parallel)
    # Total log_scale_{ia} = 0.5 * log_u[i] + col_scales[a]
    # Then f_{ia} = exp(-col_scales[a]) psi_a(x_i) / sqrt(u(x_i))
    #      h_{ia} = exp(-col_scales[a]) (H psi_a)(x_i) / sqrt(u(x_i))
    total_scale = 0.5 * measure[:, None] + col_scales[None, :]

    def local_amplitude_and_action():
        f = _eval_family_amplitudes_frozen(family, rows, total_scale, chunk_size)
        if action_method != "exact" and action_threshold > 0.0:
            h, h_pair = apply_operator_pair(
                H,
                family,
                rows,
                log_scale=total_scale,
                chunk_size=chunk_size,
                execution=execution,
                threshold=action_threshold,
                n_draws=action_draws,
                generator=est_gen,
                method=action_method,
            )
        else:
            h = apply_operator(
                H,
                family,
                rows,
                log_scale=total_scale,
                chunk_size=chunk_size,
                execution=execution,
                method="exact",
            )
            h = restore(h)
            h_pair = h
        return restore(f), h, h_pair

    f, h, h_pair = before_collective(local_amplitude_and_action)

    mat_dtype = torch.complex128 if (f.is_complex() or h.is_complex()) else torch.float64
    if parallel.group is not None:
        is_c = bool(
            parallel.max_(
                torch.tensor(
                    int(len(x) > 0 and mat_dtype.is_complex), device=device, dtype=torch.int64
                )
            ).item()
        )
        mat_dtype = torch.complex128 if is_c else torch.float64
    f_c = f.to(mat_dtype)
    h_c = h.to(mat_dtype)
    h2_c = h_pair.to(mat_dtype)
    wf = weights[:, None] * f_c

    S = parallel.sum_(wf.mH @ f_c)
    H_sub = parallel.sum_(wf.mH @ h_c)
    # Cross-estimated <H psi_a | H psi_b> (exact when action is exact; avoids action variance bias in semi!)
    H2_sub = parallel.sum_((weights[:, None] * h_c).mH @ h2_c)

    norm_S = _equilibrate_ritz(S, _gram_column_norms(S))

    ritz = solve_generalized_ritz(
        S,
        H_sub,
        rank_tol=rank_tol,
        require_full_rank=require_full_rank,
        compute_nes_direct=True,
    )

    C = ritz.eigenvectors.to(mat_dtype)
    # Residual norm squared for each Ritz state chi_r = sum_a C_{ar} psi_a:
    # ||(H - E_r) chi_r||^2 / ||chi_r||^2 = (C^H H2_sub C)_{rr} - E_r^2  (since C^H S C = I, C^H H C = E)
    h2_ritz = (C.mH @ H2_sub @ C).diagonal().real
    # Also direct exact residual in FullSum to avoid catastrophic cancellation near machine precision:
    if is_exact:
        h_ritz_vec = h_c @ C  # [D_local, K_eff]
        f_ritz_vec = f_c @ C  # [D_local, K_eff]
        res_vec = h_ritz_vec - f_ritz_vec * ritz.energies[None, :]
        res_sq = parallel.sum_((weights[:, None] * res_vec.abs().square()).sum(dim=0)).real
        phys_res_norms = res_sq.clamp_min(0.0).sqrt()
        variances = res_sq
    else:
        variances = h2_ritz - ritz.energies.square()
        phys_res_norms = variances.clamp_min(0.0).sqrt()

    # Optional S^2 spin measurement
    spin_sq = None
    spin_var = None
    if measure_spin or spin_operator is not None:
        s2_op = spin_operator if spin_operator is not None else SpinSquaredOperator(space)
        s2_act = before_collective(
            apply_operator,
            s2_op,
            family,
            rows,
            log_scale=total_scale,
            chunk_size=chunk_size,
            execution=execution,
            method="exact",
        )
        s2_act = restore(s2_act).to(mat_dtype)
        S2_sub = parallel.sum_(wf.mH @ s2_act)
        S2_ritz = (C.mH @ S2_sub @ C).diagonal().real
        spin_sq = S2_ritz
        if is_exact:
            s2_vec = s2_act @ C - (f_c @ C) * S2_ritz[None, :]
            spin_var = parallel.sum_((weights[:, None] * s2_vec.abs().square()).sum(dim=0)).real
        else:
            S4_sub = parallel.sum_((weights[:, None] * s2_act).mH @ s2_act)
            s4_ritz = (C.mH @ S4_sub @ C).diagonal().real
            spin_var = s4_ritz - S2_ritz.square()

    # Arbitrary transition observables O^{Ritz} = C^H O_sub C
    ritz_obs: dict[str, torch.Tensor] = {}
    raw_obs: dict[str, torch.Tensor] = {}
    if observables:
        for name, op in observables.items():
            o_act = before_collective(
                apply_operator,
                op,
                family,
                rows,
                log_scale=total_scale,
                chunk_size=chunk_size,
                execution=execution,
                method="exact",
            )
            o_act = restore(o_act)
            o_dtype = torch.promote_types(mat_dtype, o_act.dtype) if len(x) > 0 else mat_dtype
            if parallel.group is not None:
                o_is_c = bool(
                    parallel.max_(
                        torch.tensor(
                            int(len(x) > 0 and o_dtype.is_complex),
                            device=device,
                            dtype=torch.int64,
                        )
                    ).item()
                )
                o_dtype = torch.complex128 if o_is_c else torch.float64
            O_sub = parallel.sum_(wf.to(o_dtype).mH @ o_act.to(o_dtype))
            raw_obs[name] = O_sub
            ritz_obs[name] = C.to(o_dtype).mH @ O_sub @ C.to(o_dtype)

    energy_se = None
    gap_se = None
    jackknife_energies = None
    jk_diag: dict[str, Any]
    if is_exact:
        jk_diag = {
            "statistical_status": "exact_sum",
            "requested_rank": k,
            "full_rank": int(ritz.effective_rank),
            "min_replica_rank": int(ritz.effective_rank),
            "n_blocks_requested": 0,
            "n_blocks_used": 0,
            "invalid_blocks": 0,
            "invalid_reasons": [],
            "blocking_scheme": "exact_sum",
            "state_chain_importance_ess": None,
            "degenerate_clusters": [
                list(c)
                for c in _find_degenerate_clusters(ritz.energies, gap_tol=degeneracy_gap_tol)
            ],
            "degeneracy_gap_tol": float(degeneracy_gap_tol),
            "degeneracy_clustering_basis": "point_estimate_absolute_gap",
            "mc_unresolved_adjacent_pairs": [],
            "skipped_jackknife_blocks": 0,
        }
    else:
        jk = _jackknife_ritz(
            weights,
            f_c,
            h_c,
            chain_ids,
            rank_tol,
            n_jackknife_blocks,
            time_ids=time_ids,
            counts=batch_counts,
            parallel=parallel,
            requested_rank=k,
            target_rank=int(ritz.effective_rank),
            main_energies=ritz.energies,
            degeneracy_gap_tol=degeneracy_gap_tol,
        )
        energy_se = jk.energy_errors
        gap_se = jk.gap_errors
        jackknife_energies = jk.energies
        jk_diag = {
            "statistical_status": jk.status,
            "requested_rank": jk.requested_rank,
            "full_rank": jk.full_rank,
            "min_replica_rank": jk.min_replica_rank,
            "n_blocks_requested": jk.n_blocks_requested,
            "n_blocks_used": jk.n_blocks_used,
            "invalid_blocks": jk.invalid_blocks,
            "invalid_reasons": list(jk.invalid_reasons),
            "blocking_scheme": jk.blocking_scheme,
            "state_chain_importance_ess": jk.state_chain_importance_ess,
            "degenerate_clusters": [list(c) for c in jk.degenerate_clusters],
            "degeneracy_gap_tol": float(degeneracy_gap_tol),
            "degeneracy_clustering_basis": "point_estimate_absolute_gap",
            "mc_unresolved_adjacent_pairs": _find_mc_unresolved_adjacent_pairs(
                ritz.energies, energy_se
            ),
            "skipped_jackknife_blocks": jk.invalid_blocks,
        }

    # Separate quadrature-weight ESS from physical per-state importance-weight ESS (w_i |f_a(x_i)|^2)
    # and chain-based MCMC autocorrelation time tau_int so correlated sample count is never conflated with ESS.
    w_sq_sum = float(parallel.sum_(weights.square().sum()).item())
    quad_ess = 1.0 / w_sq_sum if w_sq_sum > 0 else 0.0
    max_w = float(parallel.max_(weights.max() if len(weights) else weights.new_zeros(())).item())
    state_imp_ess, state_max_imp_w = _importance_coverage(weights, f_c, batch_counts, parallel)
    root_imp_ess, root_max_imp_w = _importance_coverage(weights, f_c @ C, batch_counts, parallel)
    time_halves = (
        None
        if is_exact
        else _physical_ritz_time_halves(weights, f_c, h_c, time_ids, rank_tol, parallel)
    )
    tau_int = None
    if not is_exact and len(x) > 0 and batch_counts is None:
        # Use local trace observable Re(sum_a conj(f_a) h_a) as scalar autocorrelation proxy
        local_trace = (f_c.conj() * h_c).sum(dim=1).real
        tau_int = _estimate_mcmc_tau_int(local_trace, chain_ids, time_ids)
    sampling_diag.update(
        quadrature_weight_ess=quad_ess,
        max_quadrature_weight=max_w,
        state_importance_ess=state_imp_ess,
        state_max_importance_weight=state_max_imp_w,
        ritz_importance_ess=root_imp_ess,
        ritz_max_importance_weight=root_max_imp_w,
        ritz_time_halves=time_halves,
        ritz_max_jackknife_variance_share=_jackknife_variance_share(jackknife_energies),
        mcmc_tau_int=tau_int,
        mcmc_tau_int_convention="positive_sequence_lag_on_local_trace_Re_sum_conj_f_h",
        has_negative_variance=bool((variances < 0).any()),
        **jk_diag,
    )
    if not is_exact:
        support = before_collective(_physical_support, x, weights, chain_ids, inverse)
        sampling_diag.update(support)
        # Chains are rank-local. Distinct physical rows can overlap across ranks.
        totals = parallel.sum_(
            x.new_tensor(
                [
                    support.get("n_chains_with_multiple_draws_local", 0),
                    support.get("n_static_chains_local", 0),
                    int(chain_ids is None and len(x) > 0),
                ]
            )
        )
        repeated, static, missing = totals.tolist()
        if not missing:
            sampling_diag.update(n_chains_with_multiple_draws=repeated, n_static_chains=static)

    return SubspaceEstimate(
        energies=ritz.energies,
        eigenvectors=C,
        overlap=S,
        normalized_overlap=norm_S,
        hamiltonian=H_sub,
        gram_eigenvalues=ritz.gram_eigenvalues,
        effective_rank=ritz.effective_rank,
        rank_deficient=ritz.rank_deficient,
        orthonormality_error=ritz.orthonormality_error,
        anti_hermitian_S_norm=ritz.anti_hermitian_S_norm,
        anti_hermitian_H_norm=ritz.anti_hermitian_H_norm,
        physical_residual_norms=phys_res_norms,
        variances=variances,
        spin_squared=spin_sq,
        spin_variances=spin_var,
        observables=ritz_obs,
        raw_observables=raw_obs,
        nes_direct_eigenvalues=ritz.nes_direct_eigenvalues,
        energy_errors=energy_se,
        gap_errors=gap_se,
        jackknife_energies=jackknife_energies,
        log_scales=col_scales,
        sampling_diagnostics=sampling_diag,
    )
