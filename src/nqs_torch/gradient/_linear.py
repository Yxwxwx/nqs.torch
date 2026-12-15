"""Bounded derivatives of physical rows, with the discrete map outside AD."""

from __future__ import annotations

import torch

from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.local_energy._action import _eval_family_scaled_grad

from ._amplitude import parameter_jacobian_rows, parameter_jvp_functional, parameter_vjp_from_output


def _amplitudes(model, block, indices):
    x = block.states[indices]
    return _eval_family_scaled_grad(model, x, block.scales[indices], len(x))[:, 0]


class LinearDerivatives:
    """Replay a sparse ket-to-center map in a fixed gauge. Outputs are (identity, action)."""

    def __init__(self, rows, layout, scale, dtype):
        self.rows, self.layout, self.scale, self.dtype = rows, layout, scale, dtype
        self.device = rows.device
        self.ad_paths = {}

    def _chunks(self, block, limit):
        return torch.arange(len(block.states), device=self.device).split(limit)

    @torch.enable_grad()
    def pullback(self, pair):
        raw = pair.new_zeros((2, len(self.rows.x)))
        raw.index_add_(1, self.rows.inverse, pair * self.rows.expand)
        result = self.scale.new_zeros(self.layout.n_parameters)
        for block in self.rows.blocks(self.scale):
            cotangent = block.pullback(*raw[:, block.rows].unbind())
            for indices in self._chunks(block, self.rows.chunk):
                amps = _amplitudes(self.layout.model, block, indices)
                expected = block.units[indices]
                if not torch.allclose(
                    amps.detach().to(torch.complex128),
                    expected.to(torch.complex128),
                    rtol=2e-8,
                    atol=2e-10,
                ):
                    raise ValueError("amplitude and forward disagree or model is not deterministic")
                result.add_(parameter_vjp_from_output(amps, self.layout, cotangent[indices]))
        if not result.isfinite().all():
            raise NumericalValueError("nonfinite physical row VJP")
        return result

    def push(self, vector):
        result = torch.empty((2, len(self.rows.x)), dtype=self.dtype, device=self.device)
        for block in self.rows.blocks(self.scale):
            derivatives = []
            for indices in self._chunks(block, self.rows.chunk):

                def evaluate(model, idx=indices, tile=block):
                    return _amplitudes(model, tile, idx)

                derivatives.append(
                    parameter_jvp_functional(
                        evaluate, self.layout, vector, paths=self.ad_paths
                    ).detach()
                )
            result[:, block.rows] = block.apply(torch.cat(derivatives).to(self.dtype))
        if not result.isfinite().all():
            raise NumericalValueError("nonfinite physical row JVP")
        return result[:, self.rows.inverse] * self.rows.expand

    @property
    def jacobian_chunk(self):
        # Limit the reverse-mode scratch independently of the forward batch.
        return min(self.rows.chunk, max(1, (8 << 20) // max(16, 16 * self.layout.n_parameters)))

    def design(self):
        p = self.layout.n_parameters
        result = torch.zeros((2, len(self.rows.x), p), device=self.device, dtype=self.dtype)
        for block in self.rows.blocks(self.scale):
            f, a = result[:, block.rows]
            for indices in self._chunks(block, self.jacobian_chunk):

                def evaluate(model, idx, tile=block):
                    return _amplitudes(model, tile, idx)

                jac = (
                    parameter_jacobian_rows(
                        lambda idx: evaluate(self.layout.model, idx),
                        indices,
                        self.layout,
                        chunk_size=len(indices),
                        functional_eval=evaluate,
                    )
                    .detach()
                    .to(self.dtype)
                )
                # Never expand to [edges, parameters]. Both the ket Jacobian
                # and the repeated-edge gather have a bounded leading dimension.
                first = indices[0]
                center = block.centers - first
                selected = (center >= 0) & (center < len(indices))
                f[selected] = block.weight[selected, None] * jac[center[selected]]
                ket = block.ket - first
                edges = torch.where((ket >= 0) & (ket < len(indices)))[0]
                for part in edges.split(self.jacobian_chunk):
                    a.index_add_(0, block.bra[part], block.values[part, None] * jac[ket[part]])
        if not result.isfinite().all():
            raise NumericalValueError("nonfinite physical row design")
        return result[:, self.rows.inverse] * self.rows.expand[None, :, None]
