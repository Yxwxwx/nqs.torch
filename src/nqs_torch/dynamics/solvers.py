"""Regularized, rank-aware, and direct-SVD tangent solvers for TDVP / tVMC."""

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from math import isfinite
from operator import index
from typing import Literal, cast

import torch

from nqs_torch._precision.failure import NumericalSolverError, before_collective
from nqs_torch.optimizer import MatrixFreeSR as _BaseMatrixFreeSR
from nqs_torch.optimizer import MinSR as _BaseMinSR
from nqs_torch.optimizer._qgt import QGT, diagonal_scale, diagonal_shift
from nqs_torch.optimizer.solver import (
    SolveResult,
    conjugate_gradient,
    relative_residual,
    spectral_solve,
)
from nqs_torch.sampler import AutoregressiveSampler, ExactSampler, MetropolisSampler

from ._protocols import TangentProblem, TDVPContractError
from ._tangent import FullSumTangentMap, MCTangentMap


def _frozen_context(tangent) -> AbstractContextManager:
    ctx = getattr(tangent, "frozen_context", None)
    return cast(AbstractContextManager, ctx()) if callable(ctx) else nullcontext()


def _validate_snr_eligibility(problem: TangentProblem) -> str:
    """Validate strict Phase-1 statistical contracts for real-force SNR filtering.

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
            "SNR filtering cannot be combined with within-step importance reweighting in Phase 1"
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
            "samples are not supported in Phase 1"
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


def _build_reg_vector(diag_g, diag_shift, diag_scale, diag_regularization):
    shift = diagonal_shift(diag_shift, allow_zero=True)
    scale = diagonal_scale(diag_scale)
    reg = torch.full_like(diag_g, shift)
    if scale > 0.0:
        reg.add_(diag_g, alpha=scale)
    if diag_regularization is not None:
        extra = torch.as_tensor(diag_regularization, dtype=diag_g.dtype, device=diag_g.device)
        if extra.shape != diag_g.shape:
            raise ValueError(
                f"diag_regularization must have shape {tuple(diag_g.shape)}, got {tuple(extra.shape)}"
            )
        if not torch.isfinite(extra).all() or (extra < 0).any():
            raise ValueError("diag_regularization must be finite and nonnegative")
        reg.add_(extra)
    return reg


@dataclass(frozen=True)
class Spectral:
    """Rank-aware dense spectral solver supporting ridge, relative diagonal, cutoffs, and SNR."""

    hard_cutoff: float = 1e-12
    smooth_cutoff: float = 0.0
    diag_shift: float = 0.0
    diag_scale: float = 0.0
    diag_regularization: torch.Tensor | None = None
    snr_tol: float = 0.0
    min_snr_blocks: int = 4
    cutoff_mode: Literal["eigenvalue", "singular_value"] = "eigenvalue"
    memory_budget_bytes: int = 1 << 28

    def __post_init__(self):
        diagonal_shift(self.diag_shift, allow_zero=True)
        diagonal_scale(self.diag_scale)
        if not (isfinite(self.hard_cutoff) and self.hard_cutoff >= 0):
            raise ValueError("hard_cutoff must be finite and nonnegative")
        if not (isfinite(self.smooth_cutoff) and self.smooth_cutoff >= 0):
            raise ValueError("smooth_cutoff must be finite and nonnegative")
        if not (isfinite(self.snr_tol) and self.snr_tol >= 0):
            raise ValueError("snr_tol must be finite and nonnegative")
        if index(self.min_snr_blocks) < 2:
            raise ValueError("min_snr_blocks must be at least 2")
        if self.cutoff_mode not in ("eigenvalue", "singular_value"):
            raise ValueError("cutoff_mode must be 'eigenvalue' or 'singular_value'")

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        with _frozen_context(tangent):
            snr_cb = None
            if self.snr_tol > 0.0:
                _validate_snr_eligibility(problem)

                def snr_weights(eigenvectors, _eigenvalues, _active):
                    return _compute_real_force_snr_weights(
                        problem,
                        eigenvectors,
                        snr_tol=self.snr_tol,
                        min_blocks=self.min_snr_blocks,
                        memory_budget_bytes=self.memory_budget_bytes,
                    )

                snr_cb = snr_weights

            if isinstance(tangent, FullSumTangentMap):
                G = tangent.dense_metric(memory_budget_bytes=self.memory_budget_bytes // 2)
                rhs = tangent.adjoint(problem.target)
                reg = _build_reg_vector(
                    G.diagonal(),
                    self.diag_shift,
                    self.diag_scale,
                    self.diag_regularization,
                )
                G_reg = G.clone()
                G_reg.diagonal().add_(reg)
            elif isinstance(tangent, MCTangentMap):
                qgt = tangent.qgt(memory_budget_bytes=self.memory_budget_bytes)
                rhs = qgt.rhs_euclidean(problem.target)
                reg = qgt.regularization_diagonal(
                    diag_shift=self.diag_shift,
                    diag_scale=self.diag_scale,
                    diag_regularization=self.diag_regularization,
                )
                G_reg = qgt.dense(memory_budget_bytes=self.memory_budget_bytes // 3)
                G_reg.diagonal().add_(reg)
            else:
                raise TypeError(
                    f"Spectral solver does not support tangent type {type(tangent).__name__}"
                )

            if self.cutoff_mode == "eigenvalue":
                res = spectral_solve(
                    G_reg,
                    rhs,
                    hard_cutoff=self.hard_cutoff,
                    smooth_cutoff=self.smooth_cutoff,
                    snr_filter=snr_cb,
                )
            else:
                res = _spectral_solve_singular_cutoffs(
                    G_reg,
                    rhs,
                    hard_sv_cutoff=self.hard_cutoff,
                    smooth_sv_cutoff=self.smooth_cutoff,
                    snr_filter=snr_cb,
                )
            return res, rhs


@dataclass(frozen=True)
class SVD:
    """Budget-bounded direct tangent SVD / least-squares reference solver.

    Solves ``min_v ||X v - q||^2 + v^T R v`` directly on the realified tangent design
    matrix ``X = [Re(A); Im(A)]`` without forming ``G = X^T X``:

    - ``R = 0``: thin SVD of ``X``; ``hard_cutoff`` and 6th-order ``smooth_cutoff`` act
      on singular values of ``X``.
    - Strictly positive diagonal ``R`` (all ``r_i > 0``): thin SVD of the whitened
      design ``X_w = X R^{-1/2} = U diag(sigma) V^T`` with
      ``v = R^{-1/2} V diag(f_k sigma_k / (sigma_k^2 + 1)) U^T q`` and
      ``f_k = 1 / (1 + (smooth_cutoff * sigma_max / sigma_k)^6)``; cutoffs act on
      singular values of ``X_w``, so filtered ``SVD`` is not automatically equivalent
      to ``Spectral`` on ``G + R`` at the same cutoff value.
    - Mixed zero and positive entries in ``R``: explicitly rejected with
      ``TDVPContractError``.
    - ``effective_rank`` reports retained singular modes of ``X`` (or ``X_w``), and
      ``condition_number`` reports ``sigma_max / sigma_min_retained`` of that design.
    - ``residual`` is always computed against the original parameter-space linear system.
    """

    hard_cutoff: float = 1e-12
    smooth_cutoff: float = 0.0
    diag_shift: float = 0.0
    diag_scale: float = 0.0
    diag_regularization: torch.Tensor | None = None
    memory_budget_bytes: int = 1 << 28

    def __post_init__(self):
        diagonal_shift(self.diag_shift, allow_zero=True)
        diagonal_scale(self.diag_scale)
        if not (isfinite(self.hard_cutoff) and self.hard_cutoff >= 0):
            raise ValueError("hard_cutoff must be finite and nonnegative")
        if not (isfinite(self.smooth_cutoff) and self.smooth_cutoff >= 0):
            raise ValueError("smooth_cutoff must be finite and nonnegative")
        if index(self.memory_budget_bytes) < 1:
            raise ValueError("memory_budget_bytes must be positive")

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        if not isinstance(tangent, (FullSumTangentMap, MCTangentMap)):
            raise TypeError(f"SVD solver does not support tangent type {type(tangent).__name__}")
        with _frozen_context(tangent):
            parallel = tangent.parallel
            device = tangent.device
            p = tangent.n_parameters
            local_rows = 2 * len(
                tangent.x if isinstance(tangent, FullSumTangentMap) else tangent.derivatives.x
            )
            counts = parallel.row_counts(local_rows, device)
            total_rows = sum(counts)
            k = min(total_rows, p)
            # Budget covers local Jacobian/design + gathered global X [M, P] + thin SVD U, S, Vh workspace
            required = 8 * (local_rows * p + 3 * total_rows * p + 2 * k * p + k * k)
            max_req = (
                required
                if parallel.group is None
                else int(
                    parallel.max_(torch.tensor(required, device=device, dtype=torch.int64)).item()
                )
            )
            if max_req > self.memory_budget_bytes:
                raise MemoryError(
                    f"direct tangent SVD requires about {max_req} bytes; limit {self.memory_budget_bytes}"
                )

            X_local = tangent.design(memory_budget_bytes=self.memory_budget_bytes)
            q_local = tangent.realify(problem.target)
            # Gather global X [M, P] and q [M] across ranks when distributed
            if parallel.group is None:
                X = X_local
                q = q_local
            else:
                row_elem_counts = tuple(c * p for c in counts)
                X = parallel.gather_vector(X_local.contiguous().reshape(-1), row_elem_counts).view(
                    total_rows, p
                )
                q = parallel.gather_vector(q_local.contiguous(), counts)

            rhs = X.T @ q
            if p == 0 or total_rows == 0:
                return SolveResult(
                    torch.zeros(p, dtype=torch.float64, device=device),
                    0.0,
                    1,
                    effective_rank=0,
                    condition_number=1.0,
                ), rhs

            diag_g = X.square().sum(0)
            reg = _build_reg_vector(
                diag_g, self.diag_shift, self.diag_scale, self.diag_regularization
            )
            has_reg = bool((reg > 0).any())
            if has_reg and not bool((reg > 0).all()):
                raise TDVPContractError(
                    "SVD with diagonal regularization requires either all zero or strictly positive diagonal entries"
                )

            if not torch.isfinite(X).all() or not torch.isfinite(q).all():
                raise NumericalSolverError("tangent design or target contains nonfinite values")

            if has_reg:
                # Exact Tikhonov-whitened SVD: X_w = X R^{-1/2} = U S V^T, v = R^{-1/2} V (f*S/(S^2+1)) U^T q
                inv_sqrt = reg.rsqrt()
                Xw = X * inv_sqrt[None, :]
                U, S, Vh = before_collective(torch.linalg.svd, Xw, full_matrices=False)
                s_max = float(S[0].item()) if len(S) else 0.0
                if s_max <= 0.0:
                    direction = torch.zeros(p, dtype=torch.float64, device=device)
                    eff_rank, cond = 0, float("inf")
                else:
                    active = S > max(self.hard_cutoff * s_max, 0.0)
                    weights = torch.zeros_like(S)
                    if active.any():
                        sa = S[active]
                        filt = torch.ones_like(sa)
                        if self.smooth_cutoff > 0.0:
                            filt = 1.0 / (1.0 + ((self.smooth_cutoff * s_max) / sa).pow(6))
                        weights[active] = filt * sa / (sa.square() + 1.0)
                        eff_rank = int(active.sum().item())
                        cond = float((s_max / sa[-1]).item())
                    else:
                        eff_rank, cond = 0, float("inf")
                    direction = (Vh.T @ (weights * (U.T @ q))) * inv_sqrt
                res = relative_residual(lambda v: X.T @ (X @ v) + reg * v, direction, rhs)
                return SolveResult(
                    direction, res, 1, effective_rank=eff_rank, condition_number=cond
                ), rhs

            # Unregularized direct thin SVD (never squares condition number)
            U, S, Vh = before_collective(torch.linalg.svd, X, full_matrices=False)
            s_max = float(S[0].item()) if len(S) else 0.0
            if s_max <= 0.0:
                direction = torch.zeros(p, dtype=torch.float64, device=device)
                res = relative_residual(lambda v: X.T @ (X @ v), direction, rhs)
                return SolveResult(
                    direction, res, 1, effective_rank=0, condition_number=float("inf")
                ), rhs
            threshold = max(self.hard_cutoff * s_max, 0.0)
            active = S > threshold
            weights = torch.zeros_like(S)
            if active.any():
                sa = S[active]
                filt = torch.ones_like(sa)
                if self.smooth_cutoff > 0.0:
                    filt = 1.0 / (1.0 + ((self.smooth_cutoff * s_max) / sa).pow(6))
                weights[active] = filt / sa
                eff_rank = int(active.sum().item())
                cond = float((s_max / sa[-1]).item())
            else:
                eff_rank, cond = 0, float("inf")
            direction = Vh.T @ (weights * (U.T @ q))
            if not torch.isfinite(direction).all():
                raise NumericalSolverError("direct tangent SVD produced nonfinite direction")
            res = relative_residual(lambda v: X.T @ (X @ v), direction, rhs)
            return SolveResult(
                direction, res, 1, effective_rank=eff_rank, condition_number=cond
            ), rhs


def _spectral_solve_singular_cutoffs(
    matrix, rhs, *, hard_sv_cutoff, smooth_sv_cutoff, snr_filter=None, psd_tolerance=1e-8
):
    """Rank-aware eigensolve where cutoffs act on singular values sigma_k = sqrt(mu_k)."""
    symmetric = 0.5 * (matrix + matrix.T)
    if not torch.isfinite(symmetric).all() or not torch.isfinite(rhs).all():
        raise NumericalSolverError("metric or RHS contains nonfinite values")
    if len(rhs) == 0:
        return SolveResult(rhs.clone(), 0.0, 1, effective_rank=0, condition_number=1.0)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    mu_max = float(eigenvalues[-1].item())
    mu_min = float(eigenvalues[0].item())
    if mu_min < -psd_tolerance * max(1.0, abs(mu_max)):
        raise NumericalSolverError(
            f"metric is significantly non-PSD (min eigenvalue {mu_min:.3e}, max {mu_max:.3e})"
        )
    if mu_max <= 0.0:
        direction = torch.zeros_like(rhs)
        return SolveResult(
            direction,
            relative_residual(symmetric.mv, direction, rhs),
            1,
            effective_rank=0,
            condition_number=float("inf"),
        )
    sigma_max = mu_max**0.5
    threshold = max((hard_sv_cutoff * sigma_max) ** 2, 0.0)
    active = eigenvalues > threshold
    projected = eigenvectors.T @ rhs
    weights = torch.zeros_like(eigenvalues)
    if active.any():
        mu_active = eigenvalues[active]
        sigma_active = mu_active.sqrt()
        mode_filter = torch.ones_like(mu_active)
        if smooth_sv_cutoff > 0.0:
            ratio = (smooth_sv_cutoff * sigma_max) / sigma_active
            mode_filter = 1.0 / (1.0 + ratio.pow(6))
        if snr_filter is not None:
            mode_filter = mode_filter * snr_filter(eigenvectors, eigenvalues, active)[active]
        weights[active] = mode_filter / mu_active
        effective_rank = int(active.sum().item())
        condition_number = mu_max / float(mu_active[0].item())
    else:
        effective_rank = 0
        condition_number = float("inf")
    direction = eigenvectors @ (weights * projected)
    return SolveResult(
        direction,
        relative_residual(symmetric.mv, direction, rhs),
        1,
        effective_rank=effective_rank,
        condition_number=condition_number,
    )


@dataclass(frozen=True)
class Dense:
    """Dense Cholesky solver for strictly positive-definite regularized metrics."""

    diag_shift: float = 1e-4
    diag_scale: float = 0.0
    diag_regularization: torch.Tensor | None = None
    memory_budget_bytes: int = 1 << 28

    def __post_init__(self):
        diagonal_shift(self.diag_shift, allow_zero=True)
        diagonal_scale(self.diag_scale)
        if self.diag_shift == 0.0 and self.diag_scale == 0.0 and self.diag_regularization is None:
            raise TDVPContractError(
                "Dense Cholesky solver requires positive regularization; use Spectral or SVD for singular metrics"
            )

    def _solve_fullsum_deferred(self, problem: TangentProblem):
        """Solve FullSum Dense Cholesky returning device tensors for single-sync stage assembly."""
        tangent = problem.tangent
        assert isinstance(tangent, FullSumTangentMap)
        with _frozen_context(tangent):
            G = tangent.dense_metric(memory_budget_bytes=self.memory_budget_bytes // 2)
            rhs = tangent.adjoint(problem.target)
            G_reg = G.clone()
            if self.diag_scale == 0.0 and self.diag_regularization is None:
                shift = self.diag_shift
                G_reg.diagonal().add_(shift)
                reg = None
            else:
                reg = _build_reg_vector(
                    G.diagonal(), self.diag_shift, self.diag_scale, self.diag_regularization
                )
                if not bool((reg > 0).all()):
                    raise TDVPContractError(
                        "Dense Cholesky solver requires strictly positive diagonal regularization"
                    )
                G_reg.diagonal().add_(reg)
            factor, info = torch.linalg.cholesky_ex(G_reg)
            sol = torch.cholesky_solve(rhs[:, None], factor)[:, 0]
            gv_raw = G @ sol
            gv_reg = (gv_raw + self.diag_shift * sol) if reg is None else (gv_raw + reg * sol)
            rhs_norm = rhs.norm()
            lin_res_t = (gv_reg - rhs).norm() / torch.where(rhs_norm == 0, 1.0, rhs_norm)
            return sol, rhs, gv_raw, lin_res_t, info

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        with _frozen_context(tangent):
            if isinstance(tangent, FullSumTangentMap):
                sol, rhs, _, lin_res_t, info = self._solve_fullsum_deferred(problem)
                info_val, lin_res = torch.stack((info.to(torch.float64), lin_res_t)).tolist()
                if int(info_val) != 0:
                    raise NumericalSolverError(f"QGT factorization failed at pivot {int(info_val)}")
                res = SolveResult(sol, float(lin_res), 1)
                return res, rhs
            if isinstance(tangent, MCTangentMap):
                qgt = tangent.qgt(memory_budget_bytes=self.memory_budget_bytes)
                rhs = qgt.rhs_euclidean(problem.target)
                res = qgt.solve_rhs(
                    rhs,
                    diag_shift=self.diag_shift,
                    diag_scale=self.diag_scale,
                    diag_regularization=self.diag_regularization,
                    memory_budget_bytes=self.memory_budget_bytes,
                )
                return res, rhs
            raise TypeError(f"Dense solver does not support tangent type {type(tangent).__name__}")


@dataclass(frozen=True)
class MinSR:
    """Sample-space MinSR / factored / sharded solver wrapping nqs_torch.optimizer.MinSR."""

    diag_shift: float = 1e-4
    diag_scale: float = 0.0
    diag_regularization: torch.Tensor | None = None
    memory_budget_bytes: int | Literal["auto"] = 1 << 28
    gram_storage: Literal["replicated", "sharded", "auto"] = field(
        default="replicated", kw_only=True
    )
    solver: Literal["cholesky", "cg", "auto", "refine32"] = field(default="cholesky", kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=200, kw_only=True)
    preconditioner: Literal["auto", "none", "jacobi", "nystrom"] = field(
        default="auto", kw_only=True
    )

    def __post_init__(self):
        diagonal_shift(self.diag_shift, allow_zero=True)
        diagonal_scale(self.diag_scale)
        if self.diag_shift == 0.0 and self.diag_scale == 0.0 and self.diag_regularization is None:
            raise TDVPContractError(
                "MinSR requires positive diagonal regularization; use Spectral or SVD for singular metrics"
            )
        _BaseMinSR(
            diag_shift=self.diag_shift if self.diag_shift > 0 else 1.0,
            memory_budget_bytes=self.memory_budget_bytes,
            gram_storage=self.gram_storage,
            solver=self.solver,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            preconditioner=self.preconditioner,
        )

    def _base(self, budget):
        return _BaseMinSR(
            diag_shift=self.diag_shift,
            memory_budget_bytes=budget,
            gram_storage=self.gram_storage,
            solver=self.solver,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            preconditioner=self.preconditioner,
        )

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        with _frozen_context(tangent):
            if isinstance(tangent, FullSumTangentMap):
                budget = (
                    tangent.state.memory_budget_bytes
                    if self.memory_budget_bytes == "auto"
                    else min(self.memory_budget_bytes, tangent.state.memory_budget_bytes)
                )
                parallel = tangent.parallel
                # Validate sharded/world-size and workspace requirements BEFORE building the Jacobian.
                if self.gram_storage == "sharded" and parallel.size == 1:
                    raise ValueError("a sharded MinSR Gram requires at least two ranks")
                base = self._base(budget)
                counts = parallel.row_counts(2 * len(tangent.x), tangent.device)
                global_rows = sum(counts)
                width = parallel.partition(tangent.n_parameters)[1]
                operand_bytes = 8 * (
                    (3 if (self.diag_scale > 0 or self.diag_regularization is not None) else 2)
                    * (2 * len(tangent.x) * tangent.n_parameters)
                    + global_rows * width
                )
                replicated_bytes = operand_bytes + 24 * global_rows**2
                if not base._replicated_cholesky and parallel.group is not None:
                    replicated_bytes = int(
                        parallel.max_(
                            torch.tensor(replicated_bytes, device=tangent.device, dtype=torch.int64)
                        ).item()
                    )
                layout = base._layout(
                    counts, parallel, replicated_bytes, budget, device=tangent.device
                )
                est_gram = (
                    8 * global_rows * (max(layout.counts) + 11)
                    if layout.sharded
                    else 24 * global_rows**2
                )
                max_work = (
                    operand_bytes + est_gram
                    if parallel.group is None
                    else int(
                        parallel.max_(
                            torch.tensor(
                                operand_bytes + est_gram,
                                device=tangent.device,
                                dtype=torch.int64,
                            )
                        ).item()
                    )
                )
                if max_work > budget:
                    raise MemoryError(
                        f"FullSum MinSR requires about {max_work} bytes; limit {budget}"
                    )
                X = tangent.design(memory_budget_bytes=budget)
                qgt_fs = QGT.from_design(X, parallel=parallel, complex_rows=True)
                return base._solve_target_with_force(
                    qgt_fs,
                    problem.target,
                    counts,
                    diag_scale=self.diag_scale,
                    diag_regularization=self.diag_regularization,
                    euclidean=True,
                )

            if isinstance(tangent, MCTangentMap):
                budget = self.memory_budget_bytes
                plan = getattr(tangent.state, "_memory_plan", None)
                if plan is not None:
                    available = plan["derivative_budget_bytes"]
                    budget = available if budget == "auto" else min(budget, available)
                elif budget == "auto":
                    raise ValueError(
                        "memory_budget_bytes='auto' requires a MemoryPolicy on MCState"
                    )
                base = self._base(budget)
                return base.direction_target(
                    tangent.model,
                    tangent.deriv_estimate,
                    problem.target,
                    diag_scale=self.diag_scale,
                    diag_regularization=self.diag_regularization,
                    chunk_size=tangent.chunk_size,
                    parallel=tangent.parallel,
                    euclidean=True,
                )
            raise TypeError(f"MinSR does not support tangent type {type(tangent).__name__}")


@dataclass(frozen=True)
class MatrixFree:
    """Matrix-free CG tangent solver reusing chunked JVP/VJP with no B x P or P x P buffer."""

    diag_shift: float = 1e-4
    diag_regularization: torch.Tensor | None = None
    tolerance: float = 1e-8
    max_steps: int = 200
    linearization_budget_bytes: int = 128 << 20
    preconditioner: Literal["none", "diagonal"] = "none"
    warm_start: bool = False

    def __post_init__(self):
        diagonal_shift(self.diag_shift, allow_zero=True)
        if self.diag_shift == 0.0 and self.diag_regularization is None:
            raise TDVPContractError(
                "MatrixFree CG requires positive diagonal regularization; "
                "use Spectral or SVD for singular metrics"
            )
        if not 0 < self.tolerance < 1 or index(self.max_steps) < 1:
            raise ValueError("MatrixFree requires 0 < tolerance < 1 and positive max_steps")
        if self.preconditioner not in ("none", "diagonal"):
            raise ValueError("preconditioner must be 'none' or 'diagonal'")

    def _build_preconditioner(self, tangent, rhs, reg_or_shift):
        if self.preconditioner != "diagonal":
            return None
        diag_g = before_collective(
            tangent.diagonal_chunked, memory_budget_bytes=self.linearization_budget_bytes
        )
        if diag_g is None:
            if isinstance(reg_or_shift, torch.Tensor):
                inv = reg_or_shift.reciprocal()
                return lambda r: r * inv
            return None
        diag_total = diag_g + reg_or_shift
        inv = diag_total.clamp_min(1e-30).reciprocal()
        return lambda r: r * inv

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        guess = problem.metadata.get("warm_start_velocity") if self.warm_start else None
        with _frozen_context(tangent):
            if isinstance(tangent, FullSumTangentMap):
                if tangent._log_derivs is not None:
                    before_collective(tangent._log_derivs.prepare, self.linearization_budget_bytes)
                rhs = tangent.adjoint(problem.target)
                if self.diag_regularization is not None:
                    reg = _build_reg_vector(
                        torch.zeros_like(rhs), self.diag_shift, 0.0, self.diag_regularization
                    )
                    if not bool((reg > 0).all()):
                        raise TDVPContractError("MatrixFree requires strictly positive diagonal")

                    def matvec(v):
                        return tangent.metric_matvec(v) + reg * v

                    reg_or_shift = reg
                else:
                    shift = diagonal_shift(self.diag_shift)

                    def matvec(v):
                        return tangent.metric_matvec(v) + shift * v

                    reg_or_shift = shift

                precond = self._build_preconditioner(tangent, rhs, reg_or_shift)
                res = conjugate_gradient(
                    matvec,
                    rhs,
                    tolerance=self.tolerance,
                    max_steps=self.max_steps,
                    precondition=precond,
                    initial_guess=guess,
                )
                return res, rhs

            if isinstance(tangent, MCTangentMap):
                if self.preconditioner == "none" and not self.warm_start:
                    base = _BaseMatrixFreeSR(
                        diag_shift=self.diag_shift,
                        tolerance=self.tolerance,
                        max_steps=self.max_steps,
                        linearization_budget_bytes=self.linearization_budget_bytes,
                    )
                    return base.direction_target(
                        tangent.model,
                        tangent.deriv_estimate,
                        problem.target,
                        diag_regularization=self.diag_regularization,
                        chunk_size=tangent.chunk_size,
                        parallel=tangent.parallel,
                        euclidean=True,
                    )
                before_collective(tangent.derivatives.prepare, self.linearization_budget_bytes)
                rhs = tangent.adjoint(problem.target)
                if self.diag_regularization is not None:
                    reg = _build_reg_vector(
                        torch.zeros_like(rhs), self.diag_shift, 0.0, self.diag_regularization
                    )
                    if not bool((reg > 0).all()):
                        raise TDVPContractError("MatrixFree requires strictly positive diagonal")

                    def mc_matvec(v):
                        return tangent.metric_matvec(v) + reg * v

                    reg_or_shift = reg
                else:
                    shift = diagonal_shift(self.diag_shift)

                    def mc_matvec(v):
                        return tangent.metric_matvec(v) + shift * v

                    reg_or_shift = shift

                precond = self._build_preconditioner(tangent, rhs, reg_or_shift)
                res = conjugate_gradient(
                    mc_matvec,
                    rhs,
                    tolerance=self.tolerance,
                    max_steps=self.max_steps,
                    precondition=precond,
                    initial_guess=guess,
                )
                return res, rhs
            raise TypeError(f"MatrixFree does not support tangent type {type(tangent).__name__}")


def recommend_solver(
    n_parameters: int,
    n_rows: int,
    *,
    needs_spectral_filter: bool = False,
    needs_snr: bool = False,
    needs_direct_svd: bool = False,
    positive_regularization: bool = True,
    memory_budget_bytes: int = 1 << 28,
    world_size: int = 1,
    has_factors: bool = False,
    complex_wavefunction: bool = True,
) -> dict[str, object]:
    """Explainable budget-, structure-, and parallelism-driven tangent solver recommendation.

    Mathematical requirements (spectral filtering, SNR, singular metric, direct SVD)
    always take precedence over runtime cost; Cholesky never substitutes for spectral cutoffs.
    """
    p = index(n_parameters)
    rows = index(n_rows)
    budget = index(memory_budget_bytes)
    world = max(1, index(world_size))
    comps = 2 if complex_wavefunction else 1
    real_rows = comps * rows
    local_rows = (rows + world - 1) // world
    dense_bytes = 16 * local_rows * p + 24 * p * p
    jac_bytes = 0 if has_factors else 16 * local_rows * p
    minsr_rep_bytes = jac_bytes + 24 * real_rows * real_rows
    sharded_rows = (real_rows + world - 1) // world
    minsr_shard_bytes = jac_bytes + 8 * real_rows * (sharded_rows + 16)
    implicit_dual_bytes = jac_bytes + 8 * (real_rows // world) * p + 64 * p
    svd_bytes = 8 * (
        real_rows * p + 3 * real_rows * p + 2 * min(real_rows, p) * p + min(real_rows, p) ** 2
    )

    if needs_direct_svd:
        return {
            "solver": "SVD",
            "reason": "direct singular-value solve / un-squared conditioning requested",
            "estimated_bytes": svd_bytes,
            "fits_budget": svd_bytes <= budget,
        }
    if needs_spectral_filter or needs_snr or not positive_regularization:
        return {
            "solver": "Spectral",
            "reason": "preserves spectral cutoff, smooth filter, SNR, or singular-metric semantics",
            "estimated_bytes": dense_bytes,
            "fits_budget": dense_bytes <= budget,
        }
    if (p <= 512 or p <= real_rows) and dense_bytes <= budget:
        return {
            "solver": "Dense",
            "reason": "strictly positive regularization with compact P fits dense Cholesky",
            "estimated_bytes": dense_bytes,
            "fits_budget": True,
        }
    if real_rows < p or has_factors:
        if (
            world > 1
            and (real_rows >= 8192 or minsr_rep_bytes > budget)
            and minsr_shard_bytes <= budget
        ):
            return {
                "solver": "MinSR",
                "gram_storage": "sharded",
                "cg_solver": "cg",
                "reason": (
                    "multi-rank factored/dual problem uses sharded Gram + distributed CG "
                    "for O(M^2/p) memory and overlapped reductions"
                ),
                "estimated_bytes": minsr_shard_bytes,
                "fits_budget": True,
            }
        if minsr_rep_bytes <= budget:
            return {
                "solver": "MinSR",
                "gram_storage": "replicated",
                "cg_solver": "cholesky",
                "reason": "sample-space row dimension fits replicated MinSR Cholesky dual solve",
                "estimated_bytes": minsr_rep_bytes,
                "fits_budget": True,
            }
        if not has_factors and implicit_dual_bytes <= budget:
            return {
                "solver": "MinSR",
                "gram_storage": "auto",
                "cg_solver": "cg",
                "reason": (
                    "explicit M x M Gram exceeds budget; use implicit dual MinSR "
                    "(u -> shift*u + Y(Y^T u)) on row-sharded design"
                ),
                "estimated_bytes": implicit_dual_bytes,
                "fits_budget": True,
            }
    if dense_bytes <= budget:
        return {
            "solver": "Dense",
            "reason": "strictly positive regularization fits dense Cholesky within budget",
            "estimated_bytes": dense_bytes,
            "fits_budget": True,
        }
    return {
        "solver": "MatrixFree",
        "reason": "explicit metric and sample-space Gram exceed budget; use O(P) matrix-free CG",
        "estimated_bytes": 64 * p,
        "fits_budget": True,
    }


__all__ = ["SVD", "Dense", "MatrixFree", "MinSR", "Spectral", "recommend_solver"]
