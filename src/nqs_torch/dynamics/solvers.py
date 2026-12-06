"""Regularized and rank-aware tangent solvers for TDVP / tVMC."""

from dataclasses import dataclass, field
from math import isfinite
from operator import index
from typing import Literal

import torch

from nqs_torch._precision.failure import NumericalSolverError, before_collective
from nqs_torch.optimizer import MatrixFreeSR as _BaseMatrixFreeSR
from nqs_torch.optimizer import MinSR as _BaseMinSR
from nqs_torch.optimizer._qgt import diagonal_scale, diagonal_shift
from nqs_torch.optimizer.solver import (
    SolveResult,
    conjugate_gradient,
    positive_definite,
    relative_residual,
    spectral_solve,
)
from nqs_torch.sampler import AutoregressiveSampler, ExactSampler, MetropolisSampler

from ._protocols import TangentProblem, TDVPContractError
from ._tangent import FullSumTangentMap, MCTangentMap


def _validate_snr_eligibility(problem: TangentProblem) -> str:
    """Validate strict Phase-1 statistical contracts for real-force SNR filtering.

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
    samples = tangent.raw_estimate.samples
    if samples.weights is not None:
        # Check if weights are non-uniform (tempered or importance samples)
        w = samples.weights
        w_min = float(w.min().item()) if len(w) else float("inf")
        w_max = float(w.max().item()) if len(w) else float("-inf")
        g_max = float(
            tangent.parallel.max_(torch.tensor(w_max, device=w.device, dtype=torch.float64)).item()
        )
        g_min = -float(
            tangent.parallel.max_(torch.tensor(-w_min, device=w.device, dtype=torch.float64)).item()
        )
        if isfinite(g_max) and isfinite(g_min) and (g_max - g_min) > 1e-12 * max(1.0, abs(g_max)):
            raise TDVPContractError(
                "real-force SNR requires equal-weight Born draws; tempered or importance-weighted "
                "samples are not supported in Phase 1"
            )
    sampler = problem.metadata.get("sampler")
    if isinstance(sampler, MetropolisSampler) and sampler.sampling_power < 2.0:
        raise TDVPContractError(
            "real-force SNR requires equal-weight Born draws (sampling_power == 2.0)"
        )
    if samples.counts is not None:
        return "iid_counts"
    if samples.chain_ids is not None or samples.time_ids is not None:
        if samples.chain_ids is None or samples.time_ids is None:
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
    # Project per-sample force contributions onto eigenbasis V: c_sk = g_s @ V_k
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
        # MCMC block-means statistics using ordered chain_ids and time_ids
        assert samples.chain_ids is not None and samples.time_ids is not None
        block_means_local = []
        if len(c):
            unique_chains = torch.unique(samples.chain_ids)
            n_local_chains = len(unique_chains)
            global_chains = int(
                parallel.sum_(torch.tensor(n_local_chains, device=device, dtype=torch.int64)).item()
            )
            # Determine sub-blocks per chain so total blocks >= min_blocks when possible
            splits_per_chain = 1
            if global_chains < min_blocks and global_chains > 0:
                splits_per_chain = (min_blocks + global_chains - 1) // global_chains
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
                    # Drop remainder for equal-length contiguous time blocks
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
    # Zero mean -> 0.0; nonzero mean & zero SE -> 1.0 (exact trusted mode); else smooth 6th-order
    weights = torch.where(nonzero_mean & zero_se, torch.ones_like(weights), weights)
    regular = nonzero_mean & (~zero_se)
    if regular.any():
        snr = abs_mean[regular] / se[regular]
        ratio = snr_tol / snr
        weights[regular] = 1.0 / (1.0 + ratio.pow(6))
    return weights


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

    def _effective_cutoffs(self) -> tuple[float, float]:
        if self.cutoff_mode == "eigenvalue":
            return self.hard_cutoff, self.smooth_cutoff
        # Singular values sigma_k = sqrt(mu_k); hard threshold sigma > eps * sigma_max
        # equals mu > eps^2 * mu_max. For smooth filter: [1 + (eps * sigma_max / sigma)^6]^-1
        # = [1 + (eps^2 * mu_max / mu)^3]^-1. Wait: spectral_solve applies pow(6) on
        # (smooth_cutoff * mu_max / mu), so for singular_value mode we apply exact conversion
        # below when solving.
        return self.hard_cutoff**2, self.smooth_cutoff**2

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        snr_cb = None
        if self.snr_tol > 0.0:
            _validate_snr_eligibility(problem)

            def snr_cb(eigenvectors, _eigenvalues, _active):
                return _compute_real_force_snr_weights(
                    problem,
                    eigenvectors,
                    snr_tol=self.snr_tol,
                    min_blocks=self.min_snr_blocks,
                    memory_budget_bytes=self.memory_budget_bytes,
                )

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
            rhs = qgt.rhs(problem.target)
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
                "Dense Cholesky solver requires positive regularization; use Spectral for singular metrics"
            )

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        if isinstance(tangent, FullSumTangentMap):
            G = tangent.dense_metric(memory_budget_bytes=self.memory_budget_bytes // 2)
            rhs = tangent.adjoint(problem.target)
            reg = _build_reg_vector(
                G.diagonal(), self.diag_shift, self.diag_scale, self.diag_regularization
            )
            if not bool((reg > 0).all()):
                raise TDVPContractError(
                    "Dense Cholesky solver requires strictly positive diagonal regularization"
                )
            G_reg = G.clone()
            G_reg.diagonal().add_(reg)
            sol = positive_definite(G_reg, rhs)
            res = SolveResult(sol, relative_residual(G_reg.mv, sol, rhs), 1)
            return res, rhs
        if isinstance(tangent, MCTangentMap):
            qgt = tangent.qgt(memory_budget_bytes=self.memory_budget_bytes)
            rhs = qgt.rhs(problem.target)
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
    solver: Literal["cholesky", "cg", "auto"] = field(default="cholesky", kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=200, kw_only=True)

    def __post_init__(self):
        diagonal_shift(self.diag_shift, allow_zero=True)
        diagonal_scale(self.diag_scale)
        if self.diag_shift == 0.0 and self.diag_scale == 0.0 and self.diag_regularization is None:
            raise TDVPContractError(
                "MinSR requires positive diagonal regularization; use Spectral for singular metrics"
            )
        # Validate MinSR solver/storage arguments eagerly
        _BaseMinSR(
            diag_shift=self.diag_shift if self.diag_shift > 0 else 1.0,
            memory_budget_bytes=self.memory_budget_bytes,
            gram_storage=self.gram_storage,
            solver=self.solver,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
        )

    def _base(self, budget):
        return _BaseMinSR(
            diag_shift=self.diag_shift,
            memory_budget_bytes=budget,
            gram_storage=self.gram_storage,
            solver=self.solver,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
        )

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        if isinstance(tangent, FullSumTangentMap):
            budget = (
                tangent.state.memory_budget_bytes
                if self.memory_budget_bytes == "auto"
                else self.memory_budget_bytes
            )
            X = tangent.design(memory_budget_bytes=budget)
            q = tangent.realify(problem.target)
            reg = _build_reg_vector(
                tangent.parallel.sum_(X.square().sum(0)),
                self.diag_shift,
                self.diag_scale,
                self.diag_regularization,
            )
            if not bool((reg > 0).all()):
                raise TDVPContractError("MinSR requires strictly positive diagonal regularization")
            # Exact whitened dual Woodbury: v = R^-1 X^T (I + X R^-1 X^T)^-1 q
            inv_sqrt = reg.rsqrt()
            Xw = X * inv_sqrt[None, :]
            counts = tangent.parallel.row_counts(len(X), X.device)
            global_rows = sum(counts)
            if 24 * global_rows**2 > budget:
                raise MemoryError(
                    f"FullSum MinSR Gram requires about {24 * global_rows**2} bytes; limit {budget}"
                )
            col_shard = tangent.parallel.shard_columns(Xw, counts)
            gram = tangent.parallel.sum_(before_collective(torch.mm, col_shard, col_shard.T))
            gram.diagonal().add_(1.0)
            q_all = tangent.parallel.gather_vector(q, counts)
            coef = before_collective(positive_definite, gram, q_all)
            offset = sum(counts[: tangent.parallel.rank])
            v = tangent.parallel.sum_(Xw.T @ coef[offset : offset + len(X)]) * inv_sqrt
            rhs = tangent.parallel.sum_(X.T @ q)
            res = relative_residual(lambda p: tangent.metric_matvec(p) + reg * p, v, rhs)
            return SolveResult(v, res, 1), rhs

        if isinstance(tangent, MCTangentMap):
            budget = self.memory_budget_bytes
            if budget == "auto":
                plan = getattr(tangent.state, "_memory_plan", None)
                if plan is None:
                    raise ValueError(
                        "memory_budget_bytes='auto' requires a MemoryPolicy on MCState"
                    )
                budget = plan["derivative_budget_bytes"]
            base = self._base(budget)
            return base.direction_target(
                tangent.model,
                tangent.deriv_estimate,
                problem.target,
                diag_scale=self.diag_scale,
                diag_regularization=self.diag_regularization,
                chunk_size=tangent.chunk_size,
                parallel=tangent.parallel,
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

    def __post_init__(self):
        diagonal_shift(self.diag_shift, allow_zero=True)
        if self.diag_shift == 0.0 and self.diag_regularization is None:
            raise TDVPContractError(
                "MatrixFree CG requires positive diagonal regularization; "
                "use Spectral for singular metrics"
            )
        if not 0 < self.tolerance < 1 or index(self.max_steps) < 1:
            raise ValueError("MatrixFree requires 0 < tolerance < 1 and positive max_steps")

    def solve(self, problem: TangentProblem) -> tuple[SolveResult, torch.Tensor]:
        tangent = problem.tangent
        if isinstance(tangent, FullSumTangentMap):
            rhs = tangent.adjoint(problem.target)
            if self.diag_regularization is not None:
                reg = _build_reg_vector(
                    torch.zeros_like(rhs), self.diag_shift, 0.0, self.diag_regularization
                )
                if not bool((reg > 0).all()):
                    raise TDVPContractError("MatrixFree requires strictly positive diagonal")

                def matvec(v):
                    return tangent.metric_matvec(v) + reg * v
            else:
                shift = diagonal_shift(self.diag_shift)

                def matvec(v):
                    return tangent.metric_matvec(v) + shift * v

            res = conjugate_gradient(
                matvec, rhs, tolerance=self.tolerance, max_steps=self.max_steps
            )
            return res, rhs

        if isinstance(tangent, MCTangentMap):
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
            )
        raise TypeError(f"MatrixFree does not support tangent type {type(tangent).__name__}")


__all__ = ["Dense", "MatrixFree", "MinSR", "Spectral"]
