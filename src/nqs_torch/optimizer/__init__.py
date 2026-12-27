"""Natural-gradient directions independent of the parameter-update optimizer."""

from dataclasses import dataclass, field, replace
from itertools import accumulate
from math import isfinite
from operator import index
from typing import Literal

import torch

from nqs_torch._precision.failure import (
    NumericalSolverError,
    before_collective,
    coordinated,
    coordination_scope,
    optional_collective,
)
from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.wavefunction import log_derivative_factors, real_log_derivatives

from ._bounded_sgd import BoundedSGD
from ._diis import DIIS
from ._gram import (
    GramLayout,
    implicit_dual_solve,
    sharded_dense_gram,
    solve_shifted,
    symmetric_gram,
)
from ._ntk import factor_metadata, factored_minsr
from ._qgt import QGT, diagonal_shift, operator_shift
from ._rayleigh import RayleighMatrices
from .solver import (
    SolveResult,
    conjugate_gradient,
    lsmr,
    relative_norm,
    relative_residual,
)


def _derivatives(model, estimate, chunk_size):
    return LogDerivatives(model, estimate.samples.configurations, chunk_size=chunk_size)


def _require_workspace(work, budget, device, parallel):
    if budget == "auto":
        raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
    total = work + compute_operand_bytes()
    maximum = parallel.max_(torch.tensor(total, device=device, dtype=torch.int64)).item()
    if maximum > budget:
        raise MemoryError(
            f"dense log derivatives and solve require about {maximum} bytes; limit {budget}"
        )


@dataclass(frozen=True)
class _EnergySR:
    """Weight the phase velocity of a single-state energy target, leaving the QGT intact."""

    phase_scale: float = field(default=1.0, kw_only=True)

    damping_mode: Literal["absolute", "relative"] = field(default="absolute", kw_only=True)

    def __post_init__(self):
        if self.damping_mode not in ("absolute", "relative"):
            raise ValueError("damping_mode must be 'absolute' or 'relative'")
        if (
            isinstance(self.phase_scale, bool)
            or not isfinite(self.phase_scale)
            or self.phase_scale <= 0
        ):
            raise ValueError("phase_scale must be finite and positive")

    def _shift(self, qgt):
        return (
            qgt.relative_shift(self.diag_shift)
            if self.damping_mode == "relative"
            else self.diag_shift
        )

    def _energy_target(self, centered):
        if self.phase_scale == 1.0 or not centered.is_complex():
            return 2 * centered
        return torch.complex(2 * centered.real, (2 * self.phase_scale) * centered.imag)


@dataclass(frozen=True)
class SR(_EnergySR):
    """Build a dense global parameter metric and solve using a diagonal shift."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int = 1 << 28

    layer_groups: tuple[tuple[int, ...], ...] | None = field(default=None, kw_only=True)
    solver: Literal["lsmr"] | None = field(default=None, kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=100, kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        if self.solver not in (None, "lsmr"):
            raise ValueError("SR solver must be None or 'lsmr'")
        if not 0 < self.tolerance < 1 or index(self.max_steps) < 1:
            raise ValueError("SR requires 0 < tolerance < 1 and positive max_steps")
        if self.layer_groups is not None:
            groups = tuple(tuple(group) for group in self.layer_groups)
            flat = [i for group in groups for i in group]
            if (
                not groups
                or not all(groups)
                or any(type(i) is not int for i in flat)
                or sorted(flat) != list(range(len(flat)))
            ):
                raise ValueError("layer_groups must partition consecutive trainable tensor indices")
            object.__setattr__(self, "layer_groups", groups)

    def tangent_workspace(self, sizes, rows, samples, ranks):
        """Estimate the largest parameter block while the real design is live."""
        width = sum(sizes)
        work = 0
        groups = self.layer_groups
        if groups is not None:
            if sum(map(len, groups)) != len(sizes):
                raise ValueError("layer_groups must cover every trainable tensor")
            work = 64 * (rows + width)
            width = max(sum(sizes[i] for i in group) for group in groups)
            work += 8 * rows * width
        if self.solver == "lsmr":
            work += 8 * (18 * width + 6 * rows)
        elif groups is not None and width > samples * ranks:
            # A dual block retains its design, row exchange and a replicated Gram.
            shard = (width + ranks - 1) // ranks
            work += 8 * (rows * width + rows * ranks * shard) + 24 * (rows * ranks) ** 2
        else:
            work += 24 * width**2
        return "dense", work

    def _least_squares(self, qgt, target, budget, shift):
        if target is None:
            raise ValueError("LSMR requires an explicit Euclidean target")
        design = qgt.design
        _require_workspace(
            8 * (design.numel() + 18 * qgt.n_parameters + 6 * len(design)),
            budget,
            design.device,
            qgt.parallel,
        )
        return lsmr(
            design.mv,
            qgt.rhs_euclidean,
            target.to(torch.float64),
            diag_shift=shift,
            parallel=qgt.parallel,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
        )

    def _solve_groups(self, qgt, sizes, local_samples, rhs, target, budget, *, correction=None):
        """Solve independent diagonal blocks with one ridge per block."""
        groups = self.layer_groups
        if sum(map(len, groups)) != len(sizes) or not all(sizes):
            raise ValueError("layer_groups must cover all nonempty trainable tensors")
        parallel, design = qgt.parallel, qgt.design
        samples = sum(parallel.row_counts(local_samples, design.device))
        offsets = tuple(accumulate(sizes, initial=0))
        remaining = budget - design.numel() * 8 - 64 * (len(design) + len(rhs))
        if parallel.group is not None:
            remaining = -int(parallel.max_(design.new_tensor(-remaining, dtype=torch.int64)))
        out = before_collective(torch.empty_like, rhs)
        worst = 0.0
        iterations = 0
        for group in groups:
            width = sum(sizes[i] for i in group)
            work = 8 * len(design) * width
            if self.solver is None and width <= samples:
                work += 24 * width**2
            _require_workspace(work, remaining, design.device, parallel)
            sections = tuple(slice(offsets[i], offsets[i + 1]) for i in group)
            columns = before_collective(torch.cat, [design[:, part] for part in sections], 1)
            block_target = target
            if correction is not None:
                reference, scale = correction
                block_target = target - columns @ torch.cat([reference[part] for part in sections])
                columns.mul_(torch.cat([scale[part] for part in sections]))
            block = QGT.from_design(columns, parallel=parallel, complex_rows=False)
            shift = (
                block.relative_shift(self.diag_shift, local_samples)
                if self.damping_mode == "relative"
                else self.diag_shift
            )
            if self.solver == "lsmr":
                result = self._least_squares(block, block_target, remaining, shift)
            elif width <= samples:
                force = (
                    before_collective(torch.cat, [rhs[part] for part in sections])
                    if correction is None
                    else block.rhs_euclidean(block_target)
                )
                result = block.solve(force, diag_shift=shift, memory_budget_bytes=remaining)
            else:
                if target is None:
                    raise ValueError(
                        "sample-space layer_groups require an explicit Euclidean target"
                    )
                result = MinSR(shift, memory_budget_bytes=remaining).solve_target(
                    block, block_target, euclidean=True
                )
            start = 0
            for i, part in zip(group, sections, strict=True):
                out[part].copy_(result.direction[start : start + sizes[i]])
                start += sizes[i]
            iterations += result.iterations
            worst = max(worst, result.residual)
            del block, columns, result
        return SolveResult(out, worst, iterations)

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        return self._solve(model, estimate, gradient, chunk_size, parallel)[0]

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        if self.phase_scale == 1.0 or type(self) is not SR:
            return None
        return self._solve(model, estimate, None, chunk_size, parallel)

    def _solve(self, model, estimate, gradient, chunk_size, parallel):
        derivatives = _derivatives(model, estimate, chunk_size)
        p, b = derivatives.n_parameters, len(derivatives.x)
        _require_workspace(
            64 * b * p + (24 * p * p if self.layer_groups is None and self.solver is None else 0),
            self.memory_budget_bytes,
            derivatives.x.device,
            parallel,
        )
        qgt = QGT(before_collective(derivatives.jacobian), estimate.weights, parallel=parallel)
        rhs = (
            flatten(gradient)
            if self.phase_scale == 1.0
            else qgt.rhs(self._energy_target(estimate.centered_values))
        )
        if self.layer_groups is not None:
            target = qgt.realify(self._energy_target(estimate.centered_values))
            return self._solve_groups(
                qgt,
                tuple(v.numel() for v in derivatives.parameters),
                b,
                rhs,
                target,
                self.memory_budget_bytes,
            ), rhs
        if self.solver == "lsmr":
            target = qgt.realify(self._energy_target(estimate.centered_values))
            design = QGT.from_design(qgt.design, parallel=parallel, complex_rows=False)
            return self._least_squares(
                design, target, self.memory_budget_bytes, self._shift(qgt)
            ), rhs
        return qgt.solve(
            rhs,
            diag_shift=self._shift(qgt),
            memory_budget_bytes=self.memory_budget_bytes,
        ), rhs


@dataclass(frozen=True)
class MinSR(_EnergySR):
    """Dense sample-space SR, transposing row shards to columns across ranks."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int | Literal["auto"] = 1 << 28
    gram_storage: Literal["replicated", "sharded", "auto"] = field(
        default="replicated", kw_only=True
    )
    solver: Literal["cholesky", "cg", "auto", "refine32"] = field(default="cholesky", kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=200, kw_only=True)
    verify_blocked_residual: bool = field(default=False, kw_only=True)
    preconditioner: Literal["auto", "none", "jacobi", "nystrom"] = field(
        default="auto", kw_only=True
    )

    def __post_init__(self):
        super().__post_init__()
        if self.gram_storage not in ("replicated", "sharded", "auto"):
            raise ValueError("gram_storage must be 'replicated', 'sharded', or 'auto'")
        if self.solver not in ("cholesky", "cg", "auto", "refine32"):
            raise ValueError("solver must be 'cholesky', 'cg', 'auto', or 'refine32'")
        if self.solver == "refine32" and (
            self.gram_storage != "replicated" or self.preconditioner != "auto"
        ):
            raise ValueError(
                "refine32 requires gram_storage='replicated' and preconditioner='auto'"
            )
        if self.gram_storage == "sharded" and self.solver == "cholesky":
            raise ValueError("a sharded Gram needs solver='cg' or 'auto'")
        if self.preconditioner not in ("auto", "none", "jacobi", "nystrom"):
            raise ValueError("preconditioner must be 'auto', 'none', 'jacobi', or 'nystrom'")
        if not isinstance(self.verify_blocked_residual, bool):
            raise TypeError("verify_blocked_residual must be a boolean")
        if not 0 < self.tolerance < 1 or index(self.max_steps) < 1:
            raise ValueError("MinSR requires 0 < tolerance < 1 and positive max_steps")

    @property
    def _replicated_cholesky(self):
        return self.gram_storage == "replicated" and self.solver in ("cholesky", "refine32")

    @property
    def _replicated_tangent(self):
        return self._replicated_cholesky or (
            self.gram_storage == "replicated" and self.solver == self.preconditioner == "auto"
        )

    def tangent_workspace(self, sizes, rows, samples, ranks):
        """Allow a blocked or implicit solve when the planned design exceeds the budget."""
        if self.gram_storage == "sharded":
            return "bounded", 24 * rows**2 * ranks
        if self.gram_storage == "replicated" or self.solver == "cholesky":
            return "bounded", 24 * (rows * ranks) ** 2
        return "bounded", 0

    def _layout(self, counts, parallel, replicated_bytes, budget, *, device=None, components=1):
        sharded = self.gram_storage == "sharded"
        if sharded and parallel.size == 1:
            raise ValueError("a sharded MinSR Gram requires at least two ranks")
        global_rows = sum(counts)
        auto_large_cuda = (
            self.gram_storage == "auto"
            and self.solver == "auto"
            and parallel.size > 1
            and device is not None
            and device.type == "cuda"
            and global_rows * components >= 8192
        )
        sharded |= (
            self.gram_storage == "auto"
            and self.solver != "cholesky"
            and parallel.size > 1
            and (replicated_bytes > budget or auto_large_cuda)
        )
        if sharded:
            rows, extra = divmod(global_rows, parallel.size)
            counts = tuple(rows + (rank < extra) for rank in range(parallel.size))
        return GramLayout(counts, parallel, sharded)

    def _solve_replicated(self, gram, rhs, shift, parallel):
        gram.diagonal().add_(shift)
        with torch.profiler.record_function("vmc::sample_space_solve"):
            return solve_shifted(gram, rhs, parallel, self.solver, self.tolerance, self.max_steps)

    def _solve_gram(self, layout, matrix, rhs, shift, lift, force, *, preconditioner_budget=None):
        solver = self.solver
        if solver == "auto":
            solver = "cg" if layout.sharded else "cholesky"
        threshold = 0.9 * min(self.tolerance, 1e-6)

        def accepted(sample_residual):
            # Jᵀ times the sample residual equals the parameter-space
            # residual. Continue CG when its dual check alone is insufficient.
            return relative_norm(lift(sample_residual), force) <= threshold

        return layout.solve(
            matrix,
            rhs,
            shift,
            solver,
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            accept_residual=accepted,
            preconditioner=self.preconditioner,
            preconditioner_budget=preconditioner_budget,
        )

    def _check_primal(self, residual, *, reason="parameter equation"):
        limit = min(self.tolerance, 1e-6)
        if not 0 <= residual <= limit:
            raise NumericalSolverError(
                f"MinSR failed the primal residual check ({residual:.3e}, limit={limit:.3e}, "
                f"diag_shift={self.diag_shift}, check={reason})"
            )

    def solve(self, qgt, centered_energy, *, counts=None):
        """Solve the realified sample-space system and check the primal residual."""
        return self._solve_target_with_force(qgt, self._energy_target(centered_energy), counts)[0]

    def solve_target(
        self,
        qgt,
        target,
        *,
        diag_scale=0.0,
        diag_regularization=None,
        counts=None,
        euclidean=False,
    ):
        """Solve (G + diag(r)) v = rhs via the exact (whitened) dual system."""
        return self._solve_target_with_force(
            qgt,
            target,
            counts,
            diag_scale=diag_scale,
            diag_regularization=diag_regularization,
            euclidean=euclidean,
        )[0]

    def _solve_with_force(self, qgt, centered_energy, counts):
        return self._solve_target_with_force(qgt, self._energy_target(centered_energy), counts)

    def _solve_target_with_force(
        self, qgt, target, counts, *, diag_scale=0.0, diag_regularization=None, euclidean=False
    ):
        if qgt.parallel.group is not None and not coordinated():
            with coordination_scope(qgt.parallel, qgt.design.device):
                return self._solve_target_with_force(
                    qgt,
                    target,
                    counts,
                    diag_scale=diag_scale,
                    diag_regularization=diag_regularization,
                    euclidean=euclidean,
                )
        base_shift = self._shift(qgt)
        general_diag = diag_scale != 0.0 or diag_regularization is not None
        if general_diag:
            reg = qgt.regularization_diagonal(
                diag_shift=base_shift,
                diag_scale=diag_scale,
                diag_regularization=diag_regularization,
            )
            if not bool((reg > 0).all()):
                raise ValueError(
                    "whitened dual MinSR requires strictly positive diagonal regularization"
                )
            shift = 1.0
            inv_sqrt = reg.rsqrt()
        else:
            reg = None
            inv_sqrt = None
            shift = diagonal_shift(base_shift)
        rows, parallel = qgt.design, qgt.parallel
        if counts is None:
            counts = parallel.row_counts(len(rows), rows.device)
        global_rows = sum(counts)
        width = parallel.partition(qgt.n_parameters)[1]
        operand_bytes = rows.element_size() * (
            (3 if general_diag else 2) * rows.numel() + global_rows * width
        )
        compute_bytes = compute_operand_bytes()
        replicated = operand_bytes + 24 * global_rows**2 + compute_bytes
        budget = self.memory_budget_bytes
        if budget == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
        # All ranks need the same storage layout and collective tiling.
        if parallel.group is not None:
            replicated, neg_budget = parallel.max_(
                rows.new_tensor([replicated, -budget], dtype=torch.int64)
            ).tolist()
            budget = -neg_budget
        layout = self._layout(counts, parallel, replicated, budget, device=rows.device)
        row_bytes = rows.element_size() * global_rows
        retained = replicated
        if layout.sharded:
            local_retained = operand_bytes + row_bytes * (max(layout.counts) + 10) + compute_bytes
            retained = parallel.max_(rows.new_tensor(local_retained, dtype=torch.int64)).item()
        minimum = retained + (row_bytes if layout.sharded else 0)
        available_gram = budget - retained
        use_implicit_dual = False
        if minimum > budget:
            if self.gram_storage == "auto" and self.solver != "cholesky":
                implicit_bytes = (
                    rows.element_size()
                    * (
                        (3 if general_diag else 2) * rows.numel()
                        + 6 * len(rows)
                        + 4 * qgt.n_parameters
                    )
                    + compute_bytes
                )
                use_implicit_dual = (
                    parallel.max_(rows.new_tensor(implicit_bytes, dtype=torch.int64)).item()
                    <= budget
                )
            if not use_implicit_dual:
                raise MemoryError(
                    f"dense log derivatives and solve require about {minimum} bytes; limit {budget}"
                )

        def _local_rhs():
            whitened_rows = rows if inv_sqrt is None else rows * inv_sqrt
            epsilon = qgt.realify_euclidean(target) if euclidean else qgt.realify(target)
            return whitened_rows, epsilon, torch.mv(rows.T, epsilon)

        whitened, local_epsilon, local_force = before_collective(_local_rhs)
        rhs_force = parallel.sum_(local_force)

        def finish(local_coef, iterations, dual):
            vector = parallel.sum_(before_collective(torch.mv, whitened.T, local_coef))
            if inv_sqrt is not None:
                vector = vector * inv_sqrt

            def matvec(p):
                if reg is None:
                    return qgt.matvec(p, diag_shift=shift)
                return qgt.matvec(p, diag_regularization=reg)

            residual = relative_residual(matvec, vector, rhs_force)
            self._check_primal(residual)
            return SolveResult(vector, residual, iterations, dual), rhs_force

        if use_implicit_dual:
            threshold = 0.9 * min(self.tolerance, 1e-6)

            def accepted_local(sample_residual_local):
                def _local_mv():
                    if len(rows):
                        return torch.mv(rows.T, sample_residual_local)
                    return torch.zeros_like(rhs_force)

                lifted = parallel.sum_(before_collective(_local_mv))
                return relative_norm(lifted, rhs_force) <= threshold

            local_coef, iterations, dual = implicit_dual_solve(
                whitened,
                local_epsilon,
                shift,
                parallel,
                tolerance=self.tolerance,
                max_steps=self.max_steps,
                accept_local_residual=accepted_local,
            )
            return finish(local_coef, iterations, dual)
        epsilon = parallel.gather_vector(local_epsilon, counts, prepare=before_collective)
        column_shard = parallel.shard_columns(whitened, counts, prepare=before_collective)
        if layout.sharded:
            gram = before_collective(rows.new_zeros, layout.shape)
            tile = min(max(layout.counts), available_gram // row_bytes)
            sharded_dense_gram(
                gram,
                layout,
                column_shard,
                tile,
                n_parameters=qgt.n_parameters,
                available_bytes=available_gram,
            )
        else:
            gram = parallel.sum_(before_collective(symmetric_gram, column_shard))
        offset = sum(counts[: parallel.rank])

        def lift_residual(vector):
            local = vector[offset : offset + len(rows)]
            return parallel.sum_(before_collective(torch.mv, rows.T, local))

        if self._replicated_cholesky:
            coefficients, iterations = self._solve_replicated(gram, epsilon, shift, parallel)
            dual = None
        else:
            coefficients, iterations, dual = self._solve_gram(
                layout,
                gram,
                epsilon,
                shift,
                lift_residual,
                rhs_force,
                preconditioner_budget=available_gram,
            )
        del gram, column_shard
        return finish(coefficients[offset : offset + len(rows)], iterations, dual)

    def _factored(self, derivatives, estimate, gradient, parallel, *, target=None, euclidean=False):
        if self.memory_budget_bytes == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
        layout, metadata = optional_collective(
            log_derivative_factors,
            parallel,
            derivatives.x.device,
            derivatives.model,
            metadata=factor_metadata(
                derivatives.x, self.memory_budget_bytes, compute_operand_bytes()
            ),
        )
        if layout is None:
            return None
        return factored_minsr(
            derivatives,
            layout,
            metadata,
            estimate,
            gradient,
            self.diag_shift,
            parallel,
            policy=self,
            target=target,
            euclidean=euclidean,
        )

    def direction_target(
        self,
        model,
        estimate,
        target,
        *,
        diag_scale=0.0,
        diag_regularization=None,
        chunk_size,
        parallel,
        euclidean=False,
    ):
        """Solve the sample-space system for an explicit complex or real target."""
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self.direction_target(
                    model,
                    estimate,
                    target,
                    diag_scale=diag_scale,
                    diag_regularization=diag_regularization,
                    chunk_size=chunk_size,
                    parallel=parallel,
                    euclidean=euclidean,
                )
        derivatives = _derivatives(model, estimate, chunk_size)
        if diag_scale == 0.0 and diag_regularization is None:
            result = self._factored(
                derivatives, estimate, None, parallel, target=target, euclidean=euclidean
            )
            if result is not None:
                return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self._solve_target_with_force(
            qgt,
            target,
            counts,
            diag_scale=diag_scale,
            diag_regularization=diag_regularization,
            euclidean=euclidean,
        )

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        """Reuse the log derivatives for both the force and the MinSR direction."""
        if (
            getattr(self.direction, "__func__", None) is not MinSR.direction
            or getattr(self.solve, "__func__", None) is not MinSR.solve
        ):
            return None
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self._direction_with_force(
                    model, estimate, chunk_size=chunk_size, parallel=parallel
                )
        if self.phase_scale != 1.0:
            return self.direction_target(
                model,
                estimate,
                self._energy_target(estimate.centered_values),
                chunk_size=chunk_size,
                parallel=parallel,
            )
        derivatives = _derivatives(model, estimate, chunk_size)
        result = self._factored(derivatives, estimate, None, parallel)
        if result is not None:
            return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self._solve_with_force(qgt, estimate.centered_values, counts)

    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, estimate.samples.configurations.device):
                return self.direction(
                    model, estimate, gradient, chunk_size=chunk_size, parallel=parallel
                )
        standard = getattr(self.solve, "__func__", None) is MinSR.solve
        if standard and self.phase_scale != 1.0:
            return self.direction_target(
                model,
                estimate,
                self._energy_target(estimate.centered_values),
                chunk_size=chunk_size,
                parallel=parallel,
            )[0]
        derivatives = _derivatives(model, estimate, chunk_size)
        if standard:
            result = self._factored(derivatives, estimate, gradient, parallel)
            if result is not None:
                return result
        qgt, counts = self._dense_qgt(derivatives, estimate, parallel)
        return self.solve(qgt, estimate.centered_values, counts=counts)

    def _dense_qgt(self, derivatives, estimate, parallel):
        p, b = derivatives.n_parameters, len(derivatives.x)
        if (
            parallel.size == 1
            and self._replicated_cholesky
            and b
            and p
            and real_log_derivatives(derivatives.model) is True
        ):
            # Signed amplitudes can have complex logs with identically zero
            # phase tangents. Form one real Jacobian and center it in place.
            budget = self.memory_budget_bytes
            if budget == "auto":
                raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
            available = budget - compute_operand_bytes() - 8 * b * p
            derivatives.chunk_size = min(derivatives.chunk_size, max(1, available // (48 * p)))
            work = max(
                8 * b * p + 48 * min(b, derivatives.chunk_size) * p,
                24 * b * p + 24 * b * b + 16 * p + 8 * b,
            )
            _require_workspace(work, budget, derivatives.x.device, parallel)
            design = derivatives.jacobian(real_only=True)
            weights = estimate.weights
            design.sub_(design.T @ weights).mul_(weights.sqrt()[:, None])
            qgt = QGT.from_design(design, parallel=parallel, complex_rows=False)
            qgt.weights = weights
            return qgt, (b,)
        counts = parallel.row_counts(2 * b, derivatives.x.device)
        n = sum(counts)
        width = parallel.partition(p)[1]
        if self.memory_budget_bytes == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on MCState")
        operand_bytes = 96 * max(counts) // 2 * p + 8 * n * width
        layout = self._layout(
            counts,
            parallel,
            operand_bytes + 24 * n**2,
            self.memory_budget_bytes,
            device=derivatives.x.device,
        )
        gram_bytes = 8 * n * (max(layout.counts) + 11) if layout.sharded else 24 * n**2
        work = 96 * b * p + 8 * n * width + gram_bytes
        if parallel.size == 1 and self._replicated_cholesky and b and p:
            # Only the complex Jacobian survives between derivative chunks.
            # Centering and solving each use at most three B x P complex
            # buffers for the scalar-shift path, after jacrev has returned.
            jacobian_bytes = 16 * b * p
            available = self.memory_budget_bytes - compute_operand_bytes() - jacobian_bytes
            rows = max(1, available // (96 * p))
            derivatives.chunk_size = min(derivatives.chunk_size, rows)
            work = max(
                jacobian_bytes + 96 * min(b, derivatives.chunk_size) * p,
                3 * jacobian_bytes + 16 * p + 8 * b,
                3 * jacobian_bytes + gram_bytes,
            )
        if (
            self.gram_storage == "auto"
            and self.solver != "cholesky"
            and work + compute_operand_bytes() > self.memory_budget_bytes
        ):
            # Implicit dual fallback needs only row-sharded Jacobian/design + O(P) workspace.
            work = 96 * b * p + 64 * p
        _require_workspace(work, self.memory_budget_bytes, derivatives.x.device, parallel)
        jacobian = before_collective(derivatives.jacobian)
        # Signed real amplitudes can have complex logs but zero phase derivatives.
        # Above the tiled Gram threshold a single exact check avoids forming
        # three zero blocks. Keep the collective layout fixed on multiple ranks.
        if (
            parallel.size == 1
            and self._replicated_cholesky
            and b >= 512
            and not torch.count_nonzero(jacobian.imag)
        ):
            jacobian = jacobian.real
            counts = (b,)
        return QGT(jacobian, estimate.weights, parallel=parallel), counts


@dataclass(frozen=True)
class MatrixFreeSR(_EnergySR):
    """Chunked JVP/VJP SR with no B×P or P×P buffer, including across ranks."""

    diag_shift: float = 1e-3
    tolerance: float = 1e-6
    max_steps: int = 100
    linearization_budget_bytes: int = 128 << 20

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
        scale = previous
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
        derivatives = _derivatives(model, estimate, chunk_size)
        budget = self.linearization_budget_bytes - compute_operand_bytes()
        before_collective(derivatives.prepare, budget)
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
            total_reg = None
        target = target.to(torch.complex128 if target.is_complex() else torch.float64)
        if euclidean:
            root_w = weights.sqrt()
            alpha = parallel.sum_((root_w * target).sum())
            cotangent = root_w * target - weights * alpha
        else:
            mean_target = parallel.sum_((weights * target).sum())
            cotangent = weights * (target - mean_target)
        rhs = parallel.sum_(flatten(before_collective(derivatives.adjoint, cotangent)))

        def matvec(vector):
            return apply(vector) + (shift * vector if total_reg is None else total_reg * vector)

        check = 4 if device.type == "cuda" and self.max_steps >= 4 else 1
        return (
            conjugate_gradient(
                matvec,
                rhs,
                tolerance=self.tolerance,
                max_steps=self.max_steps,
                reuse_workspace=device.type == "cuda",
                check_every=check,
            ),
            rhs,
        )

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
        derivatives = _derivatives(model, estimate, chunk_size)
        budget = self.linearization_budget_bytes - compute_operand_bytes()
        before_collective(derivatives.prepare, budget)
        weights = estimate.weights
        device = estimate.samples.configurations.device

        apply, shift = self._metric(derivatives, weights, parallel)

        def matvec(vector):
            return apply(vector) + shift * vector

        check = 4 if device.type == "cuda" and self.max_steps >= 4 else 1
        return conjugate_gradient(
            matvec,
            flatten(gradient),
            tolerance=self.tolerance,
            max_steps=self.max_steps,
            reuse_workspace=device.type == "cuda",
            check_every=check,
        )


from ._adamsr import MARCH, AdamSR  # noqa: E402
from ._excited_solver import solve_natural_gradient  # noqa: E402

__all__ = [
    "MARCH",
    "AdamSR",
    "BoundedSGD",
    "DIIS",
    "RayleighMatrices",
    "MatrixFreeSR",
    "MinSR",
    "QGT",
    "SR",
    "solve_natural_gradient",
]
