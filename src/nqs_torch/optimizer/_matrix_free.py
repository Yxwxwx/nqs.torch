"""Matrix-free stochastic reconfiguration and relative damping."""

from dataclasses import dataclass, replace
from typing import Literal

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch.gradient._log_derivatives import flatten

from ._qgt import diagonal_shift, operator_shift
from ._sr_common import _derivatives, _EnergySR
from .solver import (
    SolveResult,
    conjugate_gradient,
)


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

    def tangent_workspace(self, sizes, rows, samples, ranks):
        return "matrix_free", 0

    def propose_damping(
        self,
        model,
        estimate,
        *,
        step,
        state=None,
        chunk_size=128,
        parallel=None,
        num_probes=8,
        update_interval=10,
        seed=0,
    ):
        """Return a fixed-shift solver and a proposed Hutchinson cache for one MC update.

        Call with the number of committed updates. Save the returned mapping only
        after a successful update. Rank-local rows concatenate in process order.
        """
        from nqs_torch.distributed import SampleParallel

        if self.damping_mode != "relative":
            raise ValueError("propose_damping requires relative damping")
        if any(type(v) is not int or v < 1 for v in (num_probes, update_interval, chunk_size)):
            raise ValueError(
                "probe count, update interval and chunk size must be positive integers"
            )
        if type(step) is not int or step < 0 or type(seed) is not int:
            raise ValueError("expected a nonnegative integer step and integer seed")
        parallel = SampleParallel() if parallel is None else parallel
        weights = estimate.weights
        derivatives = _derivatives(model, estimate, chunk_size)
        counts = parallel.row_counts(len(weights), weights.device)
        count = sum(counts)
        if not count:
            raise ValueError("relative damping requires a nonempty global sample")
        signature = (num_probes, update_interval, chunk_size, seed, derivatives.n_parameters, count)
        previous = None
        refreshes = 0
        if state is not None and state["signature"] == signature:
            previous = diagonal_shift(state["scale"])
            refreshes = state["refreshes"]
            if type(refreshes) is not int or refreshes < 1 or state["step"] >= step:
                raise ValueError("invalid trace cache or uncommitted step")
        if previous is None or step % update_interval == 0:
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
        return replace(self, damping_mode="absolute", diag_shift=shift), dict(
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
        model,
        estimate,
        target,
        *,
        diag_regularization=None,
        chunk_size,
        parallel,
        euclidean=False,
    ):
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

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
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
