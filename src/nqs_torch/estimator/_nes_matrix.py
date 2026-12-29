"""Frozen Born NES matrix local energy with bounded block accumulation."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from math import frexp, ldexp
from operator import index
from typing import Protocol

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import global_column_scales, model_device, scale_amplitude
from nqs_torch.distributed import SampleParallel
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.hilbert import Space
from nqs_torch.linalg import _ordered_eigensystem
from nqs_torch.local_energy._action import (
    ActionMethod,
    born_local_matrix,
    nes_operator_rows,
    weight_nes_matrix,
)
from nqs_torch.sampler import TupleBatch, TupleSamplerState

from ._cross_state import _eval_family_amplitudes_frozen, _wrap_states


class _BornSampler(Protocol):
    """Each block may carry a complete tuple chain forward to the next block."""

    @property
    def mode(self) -> str: ...

    def sample_tuples(
        self,
        space: Space,
        family: torch.nn.Module,
        /,
        *,
        n_tuples: int,
        generator: torch.Generator,
        state: TupleSamplerState | None,
        parallel: SampleParallel,
        chunk_size: int,
    ) -> tuple[TupleBatch, TupleSamplerState | None]: ...


@dataclass(frozen=True)
class NESMatrixEstimate:
    """Non-Hermitian Born matrix mean, complex roots and block diagnostics."""

    matrix: torch.Tensor
    eigenvalues: torch.Tensor
    energy_errors: torch.Tensor | None
    eigenvector_condition: float
    relative_eigen_residual: float
    n_tuples: int
    block_sizes: tuple[int, ...]
    block_matrices: torch.Tensor
    log_scales: torch.Tensor
    acceptance_rates: tuple[float | None, ...]


def _matrix_statistics(means, masses):
    parts = torch.view_as_real(means)
    peak = float(parts.abs().amax())
    limits = torch.finfo(parts.dtype)
    limit = limits.max**0.5
    scale = None
    # A large complex entry can overflow in GEEV or in a squared jackknife deviation.
    if peak > limit:
        scale = ldexp(1.0, frexp(peak / limit)[1])
        scaled = parts / scale
        if bool(((parts != 0) & (scaled.abs() < limits.tiny)).any()):
            raise NumericalValueError("Born NES spectrum cannot retain the block matrix range")
        means = torch.view_as_complex(scaled)

    mean = (means * masses[:, None, None]).sum(0)
    vals, _, condition, residual = _ordered_eigensystem(mean, scale=scale)
    errors = None
    if len(means) > 1:
        omit = (mean - masses[:, None, None] * means) / (1 - masses[:, None, None])
        leave_one = torch.linalg.eigvals(omit).real.sort(dim=-1).values
        pseudo = (vals.real - (1 - masses[:, None]) * leave_one) / masses[:, None]
        centered = pseudo - (masses[:, None] * pseudo).sum(0)
        deviation = centered.abs().amax(0)
        safe = deviation.masked_fill(deviation == 0, 1)
        variance = (masses[:, None] * (centered / safe).square()).sum(0) / (len(means) - 1)
        errors = variance.sqrt() * deviation

    if scale is not None:
        mean = torch.view_as_complex(torch.view_as_real(mean) * scale)
        vals = torch.view_as_complex(torch.view_as_real(vals) * scale)
        if errors is not None:
            errors = errors * scale
        if not bool(vals.isfinite().all()) or (
            errors is not None and not bool(errors.isfinite().all())
        ):
            raise NumericalValueError(
                "Born NES spectrum or block errors exceed the floating-point range"
            )
    return mean, vals, errors, float(condition), float(residual)


@torch.no_grad()
def estimate_nes_matrix(
    H: _ActionOperator,
    *,
    states: torch.nn.Module | Sequence[torch.nn.Module],
    sampling: _BornSampler | TupleBatch,
    n_tuples: int = 2048,
    n_blocks: int = 16,
    seed: int = 0,
    parallel: SampleParallel = SampleParallel(),
    chunk_size: int = 4096,
    action_method: ActionMethod = "exact",
    action_threshold: float = 0.0,
    action_draws: int = 100,
    execution: str = "auto",
) -> NESMatrixEstimate:
    """Estimate E[Phi(X)^-1 H Phi(X)] independently of optimization.

    Supply a Born tuple sampler or a pre-drawn TupleBatch from the Born
    measure. Blocks of live draws continue independent rank-local chains.
    The delete-block error describes ordered real parts, which can exchange
    labels at degeneracy. Complex eigenvalues and uncombined blocks are kept.
    """
    family, m = _wrap_states(states)
    device = model_device(family)
    space = getattr(H, "space", getattr(family, "space", None))
    chunk_size, n_tuples, n_blocks = map(index, (chunk_size, n_tuples, n_blocks))
    fixed = isinstance(sampling, TupleBatch)
    if space is None or m < 1 or chunk_size < 1:
        raise ValueError("NES matrix estimation needs a space, states and positive chunk_size")
    if not fixed and getattr(sampling, "mode", None) != "born":
        raise ValueError("estimate_nes_matrix requires a Born tuple sampler or a Born TupleBatch")
    if not fixed and not 1 <= n_blocks <= n_tuples:
        raise ValueError("need at least one tuple in each requested block")
    sample_rng = torch.Generator(device=device).manual_seed((seed + 2 * parallel.rank) % (1 << 64))
    action_rng = torch.Generator(device=device).manual_seed(
        (seed + 1000003 + 2 * parallel.rank) % (1 << 64)
    )
    scope = nullcontext() if coordinated() else coordination_scope(parallel, device)
    block_sizes, block_means, block_scales, rates = [], [], [], []
    chain_state = None

    def local_mean(configs, scales, weights):
        result = torch.zeros((m, m), device=device, dtype=torch.complex128)
        n_sites = configs.shape[-1]
        tuple_chunk = max(1, chunk_size // m)
        for start in range(0, len(configs), tuple_chunk):
            sub = configs[start : start + tuple_chunk].reshape(-1, n_sites)
            phi = _eval_family_amplitudes_frozen(family, sub, scales[None, :], chunk_size)
            phi, action, _, col_offsets = nes_operator_rows(
                H,
                family,
                sub,
                phi,
                scales,
                chunk_size,
                method=action_method,
                threshold=action_threshold,
                n_draws=action_draws,
                generator=action_rng,
                execution=execution,
            )
            matrix, _, _ = born_local_matrix(phi.reshape(-1, m, m), action.reshape(-1, m, m))
            weighted = weight_nes_matrix(matrix, weights[start : start + len(matrix)], col_offsets)
            result.add_(weighted.sum(0))
        return result

    with scope:
        for block_id in range(1 if fixed else n_blocks):
            if isinstance(sampling, TupleBatch):
                batch = before_collective(sampling.to, device)
                rate = None
            else:
                target = n_tuples // n_blocks + int(block_id < n_tuples % n_blocks)
                _, local_n = parallel.partition(target)
                batch, chain_state = sampling.sample_tuples(
                    space,
                    family,
                    n_tuples=local_n,
                    generator=sample_rng,
                    state=chain_state,
                    parallel=parallel,
                    chunk_size=chunk_size,
                )
                rate = getattr(sampling, "diagnostics", {}).get("acceptance_rate")

            weights = batch.normalized_weights(parallel)

            def prepare_batch():
                if batch.n_states != m:
                    raise ValueError("Born tuple order does not match state count")
                n_local = batch.n_draws_local
                if n_local is None:
                    n_local = (
                        len(batch.configurations)
                        if batch.counts is None
                        else int(batch.counts.sum())
                    )
                configs = batch.configurations
                active_weights = weights
                if batch.weights is not None or batch.counts is not None:
                    # A zero-mass tuple can be a node and has no local matrix energy.
                    active = weights > 0
                    configs, active_weights = configs[active], weights[active]
                return (
                    configs.to(device),
                    active_weights.to(device),
                    torch.as_tensor(n_local, device=device),
                )

            configs, active_weights, n_local = before_collective(prepare_batch)
            block_sizes.append(int(parallel.sum_(n_local).item()))
            rates.append(rate)
            scales, _ = global_column_scales(
                family, configs.flatten(0, 1), chunk_size, parallel, reuse=False
            )
            block_scales.append(scales)
            block_means.append(
                parallel.sum_(before_collective(local_mean, configs, scales, active_weights))
            )

    block_scale = torch.stack(block_scales)
    common_scale = block_scale.amax(0)
    shift = common_scale[None, :] - block_scale
    means = scale_amplitude(torch.stack(block_means), shift[:, :, None] - shift[:, None, :])
    masses = torch.tensor(block_sizes, device=device, dtype=torch.float64)
    masses /= masses.sum()
    mean, vals, errors, cond, residual = _matrix_statistics(means, masses)
    return NESMatrixEstimate(
        mean,
        vals,
        errors,
        cond,
        residual,
        sum(block_sizes),
        tuple(block_sizes),
        means,
        common_scale,
        tuple(rates),
    )
