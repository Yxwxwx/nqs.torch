"""Blocked subspace uncertainty estimates and rank diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

import torch
import torch.distributed as dist

from nqs_torch._precision.failure import before_collective
from nqs_torch.distributed import SampleParallel

from ._ritz import _equilibrate_ritz, _gram_column_norms, _hermitian_part, solve_generalized_ritz


@dataclass(frozen=True)
class _JackknifeStats:
    """Leave-one-block-out jackknife statistics for the Ritz spectrum."""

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


def _jackknife_components(replicas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Center each observable before squaring, even with a large common energy offset."""
    midpoint = 0.5 * replicas.amin(0) + 0.5 * replicas.amax(0)
    delta = replicas - midpoint
    scale = delta.abs().amax(0)
    unit = delta / scale.masked_fill(scale == 0, 1)
    return unit - unit.mean(0), scale


def _jackknife_error(replicas: torch.Tensor) -> torch.Tensor:
    n = len(replicas)
    centered, scale = _jackknife_components(replicas)
    return scale * ((n - 1) / n * centered.square().sum(0)).sqrt()


def _jackknife_variance_share(replicas: torch.Tensor | None) -> list[float | None] | None:
    """Largest fraction of each root's jackknife variance due to a single block."""
    if replicas is None:
        return None
    centered, _ = _jackknife_components(replicas)
    square = centered.square()
    shares = square.amax(0) / square.sum(0)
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
    if gap_tol < 0.0 or not isfinite(gap_tol):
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
    if not any_chain and any(m["has_time"] for m in all_meta):
        return _invalid("unavailable_metadata", ("time_ids_without_chain_ids",))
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
            offsets = (
                time_ids.to(torch.int64) - t_min
                if time_ids is not None
                else torch.empty(0, dtype=torch.int64, device=device)
            )
            if len(nonempty_t) > 1:
                # A missing time and a duplicate in the same block cancel in block counts.
                def occupancy():
                    flags = torch.zeros(b_global, dtype=torch.int32, device=device)
                    return flags.index_fill_(0, offsets, 1)

                if not bool((parallel.sum_(before_collective(occupancy)) == 1).all()):
                    return _invalid(
                        "invalid_blocks",
                        ("single_chain_cross_rank_duplicate_or_unequal_time_blocks",),
                        scheme=scheme,
                    )
            local_block_idx = offsets // blk_len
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
