"""Coverage, chain stability and paired errors for physical Ritz estimates."""

from __future__ import annotations

import torch

from nqs_torch._precision.failure import before_collective

from ._jackknife import (
    _find_degenerate_clusters,
    _find_mc_unresolved_adjacent_pairs,
    _jackknife_ritz,
    _jackknife_variance_share,
    _JackknifeStats,
)
from ._ritz import solve_generalized_ritz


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


def subspace_statistics(
    sampling_diag,
    batch,
    weights,
    f_c,
    h_c,
    psi,
    ritz,
    variances,
    *,
    parallel,
    rank_tol,
    n_jackknife_blocks,
    degeneracy_gap_tol,
    is_exact,
    stochastic,
    inverse,
):
    """Retain the original observation order for errors, including zero-mass draws."""
    x, chain_ids = batch.configurations, batch.chain_ids
    time_ids = getattr(batch, "time_ids", None)
    batch_counts = getattr(batch, "counts", None)
    k = f_c.shape[1]
    if is_exact:
        jk = _JackknifeStats(
            energy_errors=None,
            gap_errors=None,
            status="stochastic_action" if stochastic else "exact_sum",
            requested_rank=k,
            full_rank=ritz.effective_rank,
            min_replica_rank=ritz.effective_rank,
            n_blocks_requested=0,
            n_blocks_used=0,
            invalid_blocks=0,
            invalid_reasons=(),
            blocking_scheme="exact_sum",
            degenerate_clusters=_find_degenerate_clusters(
                ritz.energies, gap_tol=degeneracy_gap_tol
            ),
        )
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
    # A retained row of multiplicity c contributes c individual weights to Kish ESS.
    per_draw = weights if batch_counts is None else weights / batch_counts.clamp_min(1)
    mass, square = parallel.sum_(torch.stack((weights.sum(), torch.dot(weights, per_draw))))
    local_max = per_draw.max() if len(weights) else weights.new_zeros(())
    max_w = float(parallel.max_(local_max) / mass)
    quad_ess = float(mass.square() / square)
    state_imp_ess, state_max_imp_w = _importance_coverage(weights, f_c, batch_counts, parallel)
    root_imp_ess, root_max_imp_w = _importance_coverage(weights, psi, batch_counts, parallel)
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
        ritz_max_jackknife_variance_share=_jackknife_variance_share(jk.energies),
        mcmc_tau_int=tau_int,
        mcmc_tau_int_convention="positive_sequence_lag_on_local_trace_Re_sum_conj_f_h",
        has_negative_variance=bool((variances < 0).any()),
        stochastic_action=stochastic,
        statistical_status=jk.status,
        requested_rank=jk.requested_rank,
        full_rank=jk.full_rank,
        min_replica_rank=jk.min_replica_rank,
        n_blocks_requested=jk.n_blocks_requested,
        n_blocks_used=jk.n_blocks_used,
        invalid_blocks=jk.invalid_blocks,
        invalid_reasons=list(jk.invalid_reasons),
        blocking_scheme=jk.blocking_scheme,
        state_chain_importance_ess=jk.state_chain_importance_ess,
        degenerate_clusters=[list(c) for c in jk.degenerate_clusters],
        degeneracy_gap_tol=float(degeneracy_gap_tol),
        degeneracy_clustering_basis="point_estimate_absolute_gap",
        mc_unresolved_adjacent_pairs=_find_mc_unresolved_adjacent_pairs(
            ritz.energies, jk.energy_errors
        ),
        skipped_jackknife_blocks=jk.invalid_blocks,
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

    return jk
