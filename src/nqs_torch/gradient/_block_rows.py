"""Exact block action and real-parameter derivatives on one frozen physical measure."""

from __future__ import annotations

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective, coordination_scope
from nqs_torch.hamiltonian._local_rows import split_constant
from nqs_torch.local_energy._one_hop import OneHop

from ._amplitude import (
    AmplitudeTangentOperator,
    parameter_jvp_functional,
    parameter_vjp_from_output,
)
from ._grassmann import Metric


class BlockRows:
    """Cache a fitting stencil, otherwise replay bounded tiles, never ket-by-parameter storage."""

    def __init__(self, h, state, batch, weights, omega, layout):
        self.h, offset = split_constant(h)
        self.shift = omega - offset
        self.layout, self.parallel = layout, state.parallel
        self.x = batch.configurations
        self.chunk = state._neighbor_chunk_size or state.chunk_size
        self.tile = state.chunk_size
        self.execution = state.execution
        self.workspace = state._neighbor_workspace
        self.plan = state._memory_plan
        self.cache = None
        self.stats = dict(edges=0, kets=0, forward_rows=0, jvp_rows=0, vjp_rows=0)
        self.paths = {}
        # One global scalar cancels from both the trace and the geometry.
        logw = weights.log() - batch.log_measure.detach().double()
        peak = self.parallel.max_(logw.amax() if len(logw) else weights.new_tensor(-torch.inf))
        self.weights = (0.5 * (logw - peak)).exp()

        def check_weights():
            if ((weights > 0) & (self.weights.square() == 0)).any():
                raise NumericalValueError("quadrature dynamic range exceeds FP64")

        before_collective(check_weights)
        self.scale = weights.new_zeros((1, state.n_states))

    def blocks(self):
        if self.cache is not None:
            yield self.cache
            return
        for x, w in zip(self.x.split(self.tile), self.weights.split(self.tile), strict=True):
            if len(x):
                block = OneHop.build(
                    self.h, x, w.square(), execution=self.execution, workspace=self.workspace
                )
                if len(x) == len(self.x):
                    self.cache = block
                yield block

    def _values(self, model, x):
        return model.amplitude(x, log_scale=self.scale)

    @torch.no_grad()
    def _forward(self):
        pieces, peaks = [], []
        model = self.layout.model
        for block in self.blocks():
            states = block.states
            self.stats["edges"] += len(block.values)
            self.stats["kets"] += len(states)
            self.stats["forward_rows"] += 2 * len(states)
            logs = torch.cat([model(x).real.double() for x in states.split(self.chunk)])
            if not model.has_amplitude and logs.isneginf().any():
                raise ValueError("wavefunction nodes need differentiable amplitudes")
            peak = logs.amax(0, keepdim=True)
            self.scale = torch.where(peak.isneginf(), 0.0, peak)
            amps = torch.cat([self._values(model, x) for x in states.split(self.chunk)])
            if amps.dtype not in (torch.float64, torch.complex128):
                raise TypeError("block amplitudes require float64 or complex128")
            pieces.append(block.apply(amps, self.shift))
            peaks.append(peak)
        if not pieces:
            return self.scale.new_empty((2, 0, self.scale.shape[1])), self.scale.new_full(
                self.scale.shape, -torch.inf
            )
        scale = torch.cat(peaks).amax(0, keepdim=True)
        safe = torch.where(scale.isneginf(), 0.0, scale)
        out = torch.cat([a * (p - safe).exp() for a, p in zip(pieces, peaks, strict=True)], 1)
        if not out.isfinite().all():
            raise NumericalValueError("nonfinite weighted amplitudes")
        return out, scale

    def forward(self):
        local, scale = before_collective(self._forward)
        info = self.parallel.max_(
            torch.cat((scale.flatten(), scale.new_tensor([local.is_complex()])))
        )
        self.scale = info[:-1].reshape_as(scale)
        if not self.scale.isfinite().all():
            raise NumericalValueError("unresolved rank, zero block column")
        return (
            local.to(torch.complex128 if info[-1] else torch.float64) * (scale - self.scale).exp()
        )

    def _inputs(self, physical):
        if not physical:
            for block in self.blocks():
                yield block, block.states
        elif len(self.x):
            yield None, self.x

    def push(self, vector, physical):
        parts = []
        for block, states in self._inputs(physical):
            self.stats["jvp_rows"] += len(states)
            values = torch.cat(
                [
                    parameter_jvp_functional(
                        lambda m, z=x: self._values(m, z), self.layout, vector, paths=self.paths
                    ).detach()
                    for x in states.split(self.chunk)
                ]
            )
            parts.append(
                values * self.weights[:, None]
                if block is None
                else block.apply(values, self.shift)[1]
            )
        return torch.cat(parts) if parts else self.scale.new_empty((0, self.scale.shape[1]))

    @torch.enable_grad()
    def pull(self, pair, physical=False):
        result = self.scale.new_zeros(self.layout.n_parameters)
        start = 0
        for block, states in self._inputs(physical):
            if block is None:
                cotangent = pair[0] * self.weights[:, None]
            else:
                stop = start + len(block.order)
                cotangent = block.pull(pair[:, start:stop], self.shift)
                start = stop
            self.stats["vjp_rows"] += len(states)
            for x, w in zip(states.split(self.chunk), cotangent.split(self.chunk), strict=True):
                value = self._values(self.layout.model, x)
                result.add_(parameter_vjp_from_output(value, self.layout, w))
        if not result.isfinite().all():
            raise NumericalValueError("nonfinite block VJP")
        return result

    def tangent(self, base, physical, metric: Metric, *, general_rhs):
        parallel = self.parallel

        def push(vector):
            with coordination_scope(parallel, base.device):
                local = before_collective(self.push, vector, physical)
                return metric.push(local.to(base.dtype))

        def pull(residual):
            with coordination_scope(parallel, base.device):
                local = metric.pull(residual.to(base.dtype))
                zeros = torch.zeros_like(local)
                pair = torch.stack((local, zeros) if physical else (zeros, local))
                return parallel.sum_(before_collective(self.pull, pair, physical))

        rows = base.numel() * (2 if base.is_complex() else 1)
        p = self.layout.n_parameters

        def design():
            # A reference construction for small designs. All ranks lift the
            # same global row, including ranks with no local observations.
            counts = parallel.row_counts(rows, base.device)
            first = sum(counts[: parallel.rank])
            matrix = base.real.new_empty((rows, p))
            unit = base.real.new_zeros(rows)
            for i in range(sum(counts)):
                j = i - first
                if 0 <= j < rows:
                    unit[j] = 1
                cotangent = (
                    torch.complex(unit[: rows // 2], unit[rows // 2 :])
                    if base.is_complex()
                    else unit
                )
                column = pull(cotangent.reshape_as(base))
                if 0 <= j < rows:
                    matrix[j] = column
                    unit[j] = 0
            return matrix

        return AmplitudeTangentOperator(
            layout=self.layout,
            parallel=parallel,
            device=base.device,
            jvp_fn=push,
            adjoint_fn=pull,
            design_fn=design,
            design_rows_local=rows,
            design_construction_peak_bytes=8 * (rows + 5) * p,
            residual_shape=tuple(base.shape),
            complex_residual=base.is_complex(),
            general_rhs=general_rhs,
            refine_primal=not general_rhs,
        )
