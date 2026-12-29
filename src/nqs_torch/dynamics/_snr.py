"""Estimate spectral force signal-to-noise ratios from IID draws or Markov blocks."""

from math import isfinite

import torch

from nqs_torch.sampler import AutoregressiveSampler, ExactSampler, MetropolisSampler

from ._protocols import TangentProblem, TDVPContractError
from ._tangent import MCTangentMap


def _validate_snr_eligibility(problem: TangentProblem) -> str:
    """Validate statistical contracts for real-force SNR filtering.

    Synchronizes batch metadata across all ranks so empty ranks never diverge from
    non-empty ranks in eligibility or mode selection.
    Returns ``"iid_counts"``, ``"iid_raw"``, or ``"mcmc_blocks"``.
    """
    backend = problem.metadata.get("backend")
    if backend != "mc":
        raise TDVPContractError("real-force SNR filtering is only defined for Monte Carlo tVMC")
    sample_meta = problem.metadata.get("sample_meta") or {}
    if sample_meta.get("reweighted", False):
        raise TDVPContractError(
            "SNR filtering cannot be combined with within-step importance reweighting"
        )
    tangent: MCTangentMap = problem.tangent
    parallel = tangent.parallel
    samples = tangent.raw_estimate.samples
    device = samples.configurations.device
    has_rows = len(samples.configurations) > 0

    sampler = problem.metadata.get("sampler")
    if isinstance(sampler, MetropolisSampler) and sampler.sampling_power < 2.0:
        raise TDVPContractError(
            "real-force SNR requires equal-weight Born draws (sampling_power == 2.0)"
        )

    # Synchronize batch metadata and per-occurrence weight bounds across all ranks so an
    # empty rank (where Metropolis/ExactSampler may omit chain_ids/time_ids/counts) agrees.
    if samples.weights is not None and has_rows:
        local_w_max = float(samples.weights.max().item())
        local_w_min = float(samples.weights.min().item())
    elif has_rows:
        local_w_max = 1.0
        local_w_min = 1.0
    else:
        local_w_max = float("-inf")
        local_w_min = float("inf")

    w_stats = parallel.max_(
        torch.tensor([local_w_max, -local_w_min], device=device, dtype=torch.float64)
    ).tolist()
    g_max, g_min = w_stats[0], -w_stats[1]
    if isfinite(g_max) and isfinite(g_min) and (g_max - g_min) > 1e-12 * max(1.0, abs(g_max)):
        raise TDVPContractError(
            "real-force SNR requires equal-weight Born draws; tempered or importance-weighted "
            "samples are not supported"
        )

    flags = torch.tensor(
        [
            int(samples.counts is not None),
            int(samples.chain_ids is not None),
            int(samples.time_ids is not None),
            int(has_rows and samples.chain_ids is None),
            int(has_rows and samples.time_ids is None),
            int(has_rows and samples.counts is None),
        ],
        device=device,
        dtype=torch.int64,
    )
    (
        any_counts,
        any_chains,
        any_times,
        nonempty_no_chains,
        nonempty_no_times,
        nonempty_no_counts,
    ) = parallel.max_(flags).tolist()

    if any_counts:
        if nonempty_no_counts:
            raise TDVPContractError(
                "inconsistent counts metadata across non-empty ranks for IID SNR"
            )
        return "iid_counts"
    if any_chains or any_times:
        if nonempty_no_chains or nonempty_no_times or not (any_chains and any_times):
            raise TDVPContractError("MCMC SNR requires both chain_ids and time_ids on SampleBatch")
        return "mcmc_blocks"
    is_iid = isinstance(sampler, (ExactSampler, AutoregressiveSampler)) or bool(
        getattr(sampler, "iid_samples", False)
    )
    if not is_iid:
        raise TDVPContractError(
            "SNR requires either IID draws (ExactSampler/AutoregressiveSampler/counts) or "
            "MCMC draws with chain_ids and time_ids"
        )
    return "iid_raw"


def _compute_real_force_snr_weights(
    problem: TangentProblem,
    eigenvectors: torch.Tensor,
    *,
    snr_tol: float,
    min_blocks: int,
    memory_budget_bytes: int,
) -> torch.Tensor:
    """Compute 6th-order modal SNR filter weights for the real-coordinate TDVP RHS.

    Real-time per-sample contribution: g_s = Im(D_s^* delta_E_s).
    Imag-time per-sample contribution: g_s = -Re(D_s^* delta_E_s).
    """
    mode = _validate_snr_eligibility(problem)
    tangent: MCTangentMap = problem.tangent
    parallel = tangent.parallel
    raw = tangent.raw_estimate
    samples = raw.samples
    O_raw = tangent.raw_jacobian(memory_budget_bytes=memory_budget_bytes)
    w = raw.weights
    mean_O = parallel.sum_((w[:, None] * O_raw).sum(0))
    D_raw = O_raw - mean_O[None, :]
    delta_e = raw.centered_values.to(torch.complex128)
    product = D_raw.conj() * delta_e[:, None]
    g_raw = product.imag if problem.propagation == "real" else -product.real  # [B_local, P]
    c = g_raw @ eigenvectors  # [B_local, P]
    device = eigenvectors.device
    P = eigenvectors.shape[1]

    if mode in ("iid_counts", "iid_raw"):
        counts = (
            samples.counts.to(torch.float64)
            if samples.counts is not None
            else torch.ones(len(c), dtype=torch.float64, device=device)
        )
        n_total = parallel.sum_(counts.sum()).item()
        if n_total < 2:
            raise TDVPContractError("IID SNR requires at least 2 global samples")
        mean_c = parallel.sum_((counts[:, None] * c).sum(0)) / n_total
        sq_diff = parallel.sum_((counts[:, None] * (c - mean_c[None, :]).square()).sum(0))
        se = (sq_diff / (n_total * (n_total - 1.0))).clamp_min(0.0).sqrt()
    else:
        # MCMC block-means statistics using ordered chain_ids and time_ids.
        # Every rank (including empty ranks with len(c) == 0) enters all collectives unconditionally.
        unique_chains = (
            torch.unique(samples.chain_ids)
            if len(c) and samples.chain_ids is not None
            else torch.empty(0, dtype=torch.int64, device=device)
        )
        n_local_chains = len(unique_chains)
        global_chains = int(
            parallel.sum_(torch.tensor(n_local_chains, device=device, dtype=torch.int64)).item()
        )
        splits_per_chain = 1
        if 0 < global_chains < min_blocks:
            splits_per_chain = (min_blocks + global_chains - 1) // global_chains
        block_means_local = []
        if len(c) and samples.chain_ids is not None and samples.time_ids is not None:
            for cid in unique_chains:
                mask = samples.chain_ids == cid
                times = samples.time_ids[mask]
                order = torch.argsort(times)
                chain_c = c[mask][order]
                if len(chain_c) < splits_per_chain:
                    continue
                if splits_per_chain == 1:
                    block_means_local.append(chain_c.mean(0))
                else:
                    block_len = len(chain_c) // splits_per_chain
                    if block_len < 1:
                        continue
                    trimmed = chain_c[: block_len * splits_per_chain].view(
                        splits_per_chain, block_len, P
                    )
                    for b_idx in range(splits_per_chain):
                        block_means_local.append(trimmed[b_idx].mean(0))
        local_blocks = (
            torch.stack(block_means_local, dim=0)
            if block_means_local
            else torch.empty((0, P), dtype=torch.float64, device=device)
        )
        m_total = int(
            parallel.sum_(torch.tensor(len(local_blocks), device=device, dtype=torch.int64)).item()
        )
        if m_total < min_blocks:
            raise TDVPContractError(
                f"MCMC SNR requires at least {min_blocks} independent chain/time blocks, "
                f"got {m_total}; increase sample count / chains or set snr_tol=0"
            )
        mean_c = parallel.sum_(local_blocks.sum(0)) / m_total
        sq_diff = parallel.sum_((local_blocks - mean_c[None, :]).square().sum(0))
        se = (sq_diff / (m_total * (m_total - 1.0))).clamp_min(0.0).sqrt()

    abs_mean = mean_c.abs()
    weights = torch.zeros(P, dtype=torch.float64, device=device)
    nonzero_mean = abs_mean > 0.0
    zero_se = se == 0.0
    weights = torch.where(nonzero_mean & zero_se, torch.ones_like(weights), weights)
    regular = nonzero_mean & (~zero_se)
    if regular.any():
        snr = abs_mean[regular] / se[regular]
        ratio = snr_tol / snr
        weights[regular] = 1.0 / (1.0 + ratio.pow(6))
    return weights
