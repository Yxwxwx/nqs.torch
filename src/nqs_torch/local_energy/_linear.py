"""Replayable weighted identity and one-hop bra rows on a single physical state."""

from dataclasses import dataclass

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch._dispatch import validate_execution
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.hamiltonian._local_rows import configurations_for_rows, exact_rows, split_constant

from ._action import _coefficient_polar, _eval_family_polar_no_grad, _unpack_rows
from ._api import _unique_state_rows


@dataclass
class LinearBlock:
    """A frozen sparse map into two rows per center. Ket gauges cancel on every edge."""

    rows: slice
    states: torch.Tensor
    scales: torch.Tensor
    units: torch.Tensor
    centers: torch.Tensor
    bra: torch.Tensor
    ket: torch.Tensor
    weight: torch.Tensor
    values: torch.Tensor
    peak: torch.Tensor
    row_norm: torch.Tensor

    def apply(self, vector):
        f = self.weight * vector[self.centers]
        terms = self.values * vector[self.ket]
        a = terms.new_zeros(len(f)).index_add_(0, self.bra, terms)
        return torch.stack((f, a))

    def pullback(self, center, action):
        result = action.new_zeros(len(self.states))
        result.index_add_(0, self.centers, self.weight * center)
        return result.index_add_(0, self.ket, self.values.conj() * action[self.bra])


class LinearRows:
    """Generate bounded blocks for W psi and W (shift I - H) psi without storing all edges."""

    def __init__(self, h, state, x, weights, log_measure, shift):
        validate_execution(state.execution)
        h, offset = split_constant(h)
        self.shift = shift - offset
        self.model = state.model
        self.execution = state.execution
        self.device = x.device
        self.singleton = all(dim == 1 for dim in state.space.dims)
        self.chunk = state._neighbor_chunk_size or state.chunk_size
        x, self.dims = configurations_for_rows(h, x, self.execution)
        self.source = exact_rows(h, x, state.chunk_size, self.execution, is_nvidia(x.device))
        self.block_size = min(state.chunk_size, self.source.row_chunk)
        # The same ket can occur under different center measures. Keep raw order
        # for statistics and lift each unique center with its own frozen factor.
        self.x, self.inverse = _unique_state_rows(x, self.dims, self.execution)
        log_w = 0.5 * (weights.log() - log_measure)
        self.log_w = log_w.new_full((len(self.x),), -torch.inf)
        self.log_w.scatter_reduce_(0, self.inverse, log_w, reduce="amax")
        self.expand = (log_w - self.log_w[self.inverse]).masked_fill(weights == 0, -torch.inf).exp()
        self.workspace = state._neighbor_workspace

    @torch.no_grad()
    def block(self, rows, scale):
        x = self.x[rows]
        log_w = self.log_w[rows]
        diag, offsets, targets, values = _unpack_rows(self.source.evaluate(x), x.shape[1])
        if (
            self.workspace is not None
            and (len(x) + len(values)) * (32 * x.shape[1] + 256) > self.workspace
        ):
            raise MemoryError("one-hop row provider exceeded its declared connection workspace")
        states, indices = _unique_state_rows(torch.cat((x, targets)), self.dims, self.execution)
        centers = indices[: len(x)]
        ids = torch.arange(len(x), device=x.device)
        bra = torch.cat((ids, ids.repeat_interleave(offsets.diff(), output_size=len(values))))
        units, scales = _eval_family_polar_no_grad(self.model, states, self.chunk)
        units, scales = units[:, 0], scales[:, 0]
        if not self.model.has_amplitude and (units == 0).any():
            raise ValueError("a wavefunction node requires a differentiable amplitude method")
        complex_rows = units.is_complex() or values.is_complex() or diag.is_complex()
        dtype = torch.complex128 if complex_rows else torch.float64
        coeff = torch.cat((self.shift - diag.to(dtype), -values.to(dtype)))
        phase, magnitude = _coefficient_polar(coeff)
        row_norm = log_w.new_zeros(len(x)).index_add_(0, bra, coeff.abs()).amax()
        # Combine exponents before exponentiation. A node has no log magnitude,
        # but its raw derivative must still receive the physical edge weight.
        identity = log_w + scales[centers]
        edges = log_w[bra] + scales[indices] + magnitude
        peak = torch.maximum(
            identity.masked_fill(units[centers] == 0, -torch.inf).amax(),
            edges.masked_fill(units[indices] == 0, -torch.inf).amax(),
        )
        if scale is None:
            # A zero-only block contributes no value to the scale discovery pass.
            scale = torch.where(peak.isneginf(), 0.0, peak)
            identity = identity.masked_fill(units[centers] == 0, -torch.inf)
            edges = edges.masked_fill(units[indices] == 0, -torch.inf)
        elif self.model.has_amplitude:
            # At a node the forward value cannot set a gauge. Balance it by
            # the largest incident coefficient, without scaling J by psi.
            incident = scales.new_full(scales.shape, -torch.inf)
            incident.scatter_reduce_(0, centers, identity, reduce="amax")
            incident.scatter_reduce_(0, indices, edges, reduce="amax")
            node_scale = torch.where((units == 0) & incident.isfinite(), scale - incident, 0.0)
            scales = scales + node_scale
            identity = identity + node_scale[centers]
            edges = edges + node_scale[indices]
        weight = (identity - scale).exp()
        values = phase * (edges - scale).exp()
        if not (values.isfinite().all() & weight.isfinite().all()):
            raise NumericalValueError("weighted one-hop coefficients exceed numerical range")
        return LinearBlock(
            rows, states, scales, units, centers, bra, indices, weight, values, peak, row_norm
        )

    def blocks(self, scale=None):
        for start in range(0, len(self.x), self.block_size):
            yield self.block(slice(start, start + self.block_size), scale)

    def forward(self):
        pieces, peaks, norms = [], [], []
        kets = 0
        for block in self.blocks():
            pieces.append(block.apply(block.units))
            peaks.append(block.peak)
            norms.append(block.row_norm)
            kets += len(block.states)
        if not pieces:
            return self.log_w.new_empty((2, 0)), self.log_w.new_tensor([-torch.inf, 0, 0]), 0
        peak = torch.stack(peaks).amax()
        values = torch.cat(
            [part * (s - peak).exp() for s, part in zip(peaks, pieces, strict=True)], 1
        )
        values = torch.where(peak.isneginf(), 0.0, values)
        info = torch.stack((peak, torch.stack(norms).amax(), peak.new_tensor(values.is_complex())))
        return values[:, self.inverse] * self.expand, info, kets
