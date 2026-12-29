"""Matrix-free stochastic reconfiguration and relative damping."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from struct import pack, unpack
from typing import Literal, Self, TypedDict

import torch
from torch import Tensor, nn

from nqs_torch._precision.failure import before_collective, coordination_scope, optional_collective
from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._log_derivatives import flatten

from ._qgt import _Diagonal, diagonal_shift, operator_shift
from ._sr_common import _derivatives, _EnergyRows, _EnergySR, _WeightedRows
from .solver import (
    SolveResult,
    conjugate_gradient,
)


class _TraceCache(TypedDict):
    scale: float
    signature: tuple[int, int, int, int, int, int]
    refreshes: int
    step: int


def _trace_cache(state, key):
    if state is None:
        return None, 0, -1, 0
    signature = state.get("signature", ())
    if len(signature) != 6 or signature[:-1] != key:
        return None, 0, -1, 0
    count, saved, refreshes = signature[-1], state.get("step"), state.get("refreshes")
    if (
        type(refreshes) is not int
        or refreshes < 1
        or type(saved) is not int
        or type(count) is not int
        or count < 1
        or "scale" not in state
    ):
        raise ValueError("invalid trace cache")
    return diagonal_shift(state["scale"]), refreshes, saved, count


@dataclass(frozen=True)
class MatrixFreeSR(_EnergySR):
    """Chunked JVP/VJP SR with no B×P or P×P buffer, including across ranks."""

    diag_shift: float = 1e-3
    tolerance: float = 1e-6
    max_steps: int = 100
    linearization_budget_bytes: int | Literal["auto"] = 128 << 20

    def _budget(self, available=None):
        cap = self.linearization_budget_bytes
        if cap == "auto":
            if available is None:
                raise ValueError(
                    "linearization_budget_bytes='auto' requires a MemoryPolicy on the state"
                )
            return available
        return cap if available is None else min(cap, available)

    def _prepare(self, model, estimate, chunk_size):
        derivatives = _derivatives(model, estimate, chunk_size)
        before_collective(derivatives.prepare, self._budget() - compute_operand_bytes())
        return derivatives

    def _solve(self, apply, rhs: torch.Tensor, regularization) -> SolveResult:
        def matvec(vector):
            return apply(vector) + regularization * vector

        return conjugate_gradient(
            matvec,
            rhs,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            reuse_workspace=rhs.is_cuda,
            check_every=4 if rhs.is_cuda and self.max_steps >= 4 else 1,
        )

    def tangent_workspace(
        self, sizes: Sequence[int], rows: int, samples: int, ranks: int
    ) -> tuple[str, int]:
        return "matrix_free", 0

    def propose_damping(
        self,
        model: nn.Module,
        estimate: _WeightedRows,
        *,
        step: int,
        state: _TraceCache | None = None,
        chunk_size: int = 128,
        parallel: SampleParallel | None = None,
        num_probes: int = 8,
        update_interval: int = 10,
        seed: int = 0,
    ) -> tuple[Self, _TraceCache]:
        """Return a fixed-shift solver and a proposed Hutchinson cache for one MC update.

        Call with the number of committed updates. Save the returned mapping only
        after a successful update. Rank-local rows concatenate in process order.
        All ranks must use the same probe settings and active cache.
        """
        parallel = SampleParallel() if parallel is None else parallel
        weights = estimate.weights
        metadata = [len(weights)] + [0] * 11

        def prepare(fields):
            if self.damping_mode != "relative":
                raise ValueError("propose_damping requires relative damping")
            if any(type(v) is not int or v < 1 for v in (num_probes, update_interval, chunk_size)):
                raise ValueError(
                    "probe count, update interval and chunk size must be positive integers"
                )
            if type(step) is not int or step < 0 or type(seed) is not int:
                raise ValueError("expected a nonnegative integer step and integer seed")
            derivatives = _derivatives(model, estimate, chunk_size)
            params = derivatives.n_parameters
            key = (num_probes, update_interval, chunk_size, seed, params)
            previous, refreshes, saved, cached_count = _trace_cache(state, key)
            if parallel.group is not None:
                # Send exact FP64 bits in the same integer all-gather as the row counts.
                controls = (*key[:3], seed % 2**63, params, step, refreshes, saved, cached_count)
                fields[1:] = unpack(
                    "=11q", pack("=9q2d", *controls, self.diag_shift, previous or 0.0)
                )
            return derivatives, previous, refreshes, saved, cached_count

        ready, records = optional_collective(
            prepare, parallel, weights.device, metadata, metadata=metadata
        )
        assert ready is not None
        derivatives, previous, refreshes, saved, cached_count = ready
        if any(row[1:] != records[0][1:] for row in records[1:]):
            raise ValueError("all ranks must agree on the trace cache and probe settings")
        counts = tuple(row[0] for row in records)
        count = sum(counts)
        if not count:
            raise ValueError("relative damping requires a nonempty global sample")
        signature = (num_probes, update_interval, chunk_size, seed, derivatives.n_parameters, count)
        if count != cached_count:
            previous, refreshes = None, 0
        elif not 0 <= saved < step:
            raise ValueError("invalid trace cache or uncommitted step")
        if previous is None or step % update_interval == 0:
            with coordination_scope(parallel, weights.device):
                generator = torch.Generator(device="cpu").manual_seed((seed + refreshes) % 2**63)
                start = sum(counts[: parallel.rank])
                root = weights.sqrt()
                trace = weights.new_zeros((), dtype=torch.float64)
                # Probe real and phase blocks separately, with O(N) workspace.
                for _ in range(num_probes):
                    bits = torch.randint(2, (count,), generator=generator)
                    signs = bits.narrow(0, start, len(weights)).to(root).mul_(2).sub_(1)
                    weighted = root * signs
                    target = weighted - weights * parallel.sum_(weighted.sum())
                    for z in (target, 1j * target):
                        v = parallel.sum_(flatten(before_collective(derivatives.adjoint, z)))
                        trace.add_(v.dot(v))
                scale = max(float(trace) / (num_probes * count), torch.finfo(torch.float64).tiny)
                if previous is not None:
                    scale = previous**0.5 * scale**0.5
                refreshes += 1
        else:
            scale = previous
        shift = diagonal_shift(diagonal_shift(self.diag_shift) * scale)
        return replace(self, damping_mode="absolute", diag_shift=shift), _TraceCache(
            scale=scale, signature=signature, refreshes=refreshes, step=step
        )

    def _metric(self, derivatives, weights, parallel, *, allow_zero=False):
        def apply(vector):
            projected = before_collective(derivatives.jvp, vector)
            mean = parallel.sum_((weights * projected).sum())
            result = before_collective(derivatives.adjoint, weights * (projected - mean))
            return parallel.sum_(flatten(result))

        if self.damping_mode == "relative":
            count = sum(parallel.row_counts(len(weights), weights.device))
            shift = operator_shift(
                self.diag_shift, apply, derivatives.n_parameters, count, weights.device
            )
        else:
            shift = diagonal_shift(self.diag_shift, allow_zero=allow_zero)
        return apply, shift

    def direction_target(
        self,
        model: nn.Module,
        estimate: _WeightedRows,
        target: Tensor,
        *,
        diag_regularization: _Diagonal = None,
        chunk_size: int,
        parallel: SampleParallel,
        euclidean: bool = False,
    ) -> tuple[SolveResult, Tensor]:
        """Solve (G + diag(r)) v = rhs matrix-free via chunked JVP/VJP."""
        derivatives = self._prepare(model, estimate, chunk_size)
        weights = estimate.weights
        device = estimate.samples.configurations.device
        apply, shift = self._metric(
            derivatives, weights, parallel, allow_zero=diag_regularization is not None
        )
        if diag_regularization is not None:
            reg = torch.as_tensor(diag_regularization, dtype=torch.float64, device=device)
            if reg.shape != (derivatives.n_parameters,):
                raise ValueError(
                    f"diag_regularization must have shape ({derivatives.n_parameters},)"
                )
            if not torch.isfinite(reg).all() or (reg < 0).any():
                raise ValueError("diag_regularization must be finite and nonnegative")
            total_reg = reg + shift
            if not bool((total_reg > 0).all()):
                raise ValueError("MatrixFreeSR requires strictly positive diagonal regularization")
        else:
            total_reg = shift
        target = target.to(torch.complex128 if target.is_complex() else torch.float64)
        if euclidean:
            root_w = weights.sqrt()
            alpha = parallel.sum_((root_w * target).sum())
            cotangent = root_w * target - weights * alpha
        else:
            mean_target = parallel.sum_((weights * target).sum())
            cotangent = weights * (target - mean_target)
        rhs = parallel.sum_(flatten(before_collective(derivatives.adjoint, cotangent)))

        return self._solve(apply, rhs, total_reg), rhs

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        if self.phase_scale == 1.0 or type(self) is not MatrixFreeSR:
            return None
        return self.direction_target(
            model,
            estimate,
            self._energy_target(estimate.centered_values),
            chunk_size=chunk_size,
            parallel=parallel,
        )

    def direction(
        self,
        model: nn.Module,
        estimate: _EnergyRows,
        gradient: Sequence[Tensor],
        *,
        chunk_size: int,
        parallel: SampleParallel,
    ) -> SolveResult:
        if self.phase_scale != 1.0:
            return self.direction_target(
                model,
                estimate,
                self._energy_target(estimate.centered_values),
                chunk_size=chunk_size,
                parallel=parallel,
            )[0]
        derivatives = self._prepare(model, estimate, chunk_size)
        apply, shift = self._metric(derivatives, estimate.weights, parallel)
        return self._solve(apply, flatten(gradient), shift)
