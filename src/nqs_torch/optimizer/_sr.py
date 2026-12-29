"""Parameter-space stochastic reconfiguration, including layer groups."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Literal

import torch
from torch import Tensor, nn

from nqs_torch._precision.failure import before_collective
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._log_derivatives import flatten

from ._minsr import MinSR
from ._qgt import QGT
from ._sr_common import _derivatives, _EnergyRows, _EnergySR, _require_workspace
from .solver import (
    SolveResult,
    lsmr,
)


@dataclass(frozen=True)
class SR(_EnergySR):
    """Build a dense global parameter metric and solve using a diagonal shift."""

    diag_shift: float = 1e-3
    memory_budget_bytes: int | Literal["auto"] | None = None

    layer_groups: tuple[tuple[int, ...], ...] | None = field(default=None, kw_only=True)
    solver: Literal["lsmr"] | None = field(default=None, kw_only=True)
    tolerance: float = field(default=1e-8, kw_only=True)
    max_steps: int = field(default=100, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.solver not in (None, "lsmr"):
            raise ValueError("SR solver must be None or 'lsmr'")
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

    def tangent_workspace(
        self, sizes: Sequence[int], rows: int, samples: int, ranks: int
    ) -> tuple[str, int]:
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
        if groups is None or sum(map(len, groups)) != len(sizes) or not all(sizes):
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

    def direction(
        self,
        model: nn.Module,
        estimate: _EnergyRows,
        gradient: Sequence[Tensor],
        *,
        chunk_size: int,
        parallel: SampleParallel,
    ) -> SolveResult:
        return self._solve(model, estimate, gradient, chunk_size, parallel)[0]

    def _direction_with_force(self, model, estimate, *, chunk_size, parallel):
        if self.phase_scale == 1.0 or type(self) is not SR:
            return None
        return self._solve(model, estimate, None, chunk_size, parallel)

    def _solve(self, model, estimate, gradient, chunk_size, parallel):
        derivatives = _derivatives(model, estimate, chunk_size)
        p, b = derivatives.n_parameters, len(derivatives.x)
        budget = self._budget()
        _require_workspace(
            64 * b * p + (24 * p * p if self.layer_groups is None and self.solver is None else 0),
            budget,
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
                budget,
            ), rhs
        if self.solver == "lsmr":
            target = qgt.realify(self._energy_target(estimate.centered_values))
            design = QGT.from_design(qgt.design, parallel=parallel, complex_rows=False)
            return self._least_squares(design, target, budget, self._shift(qgt)), rhs
        return qgt.solve(
            rhs,
            diag_shift=self._shift(qgt),
            memory_budget_bytes=budget,
        ), rhs
