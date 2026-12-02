"""Compose ordinary log wavefunctions while preserving derivatives at genuine nodes."""

import torch
from torch import nn

from nqs_torch._wavefunction import wavefunction_values

from .autoregressive import _require


class ProductWavefunction(nn.Module):
    """Multiply amplitudes in the same ordered physical space, adding their raw logs."""

    sample_log_reuse = False

    def __init__(self, *factors):
        super().__init__()
        if not factors or not all(isinstance(factor, nn.Module) for factor in factors):
            raise TypeError("supply one or more PyTorch module factors")
        spaces = [factor.space for factor in factors if getattr(factor, "space", None) is not None]
        if spaces:
            self.space = spaces[0]
            for other in spaces[1:]:
                if (other.charges, other.axes, other.target, other.legacy_parity) != (
                    self.space.charges,
                    self.space.axes,
                    self.space.target,
                    self.space.legacy_parity,
                ):
                    raise ValueError("factors must have the same ordered basis and sector")
        self.factors = nn.ModuleList(factors)

    def forward(self, x):
        return sum(wavefunction_values(f, x) for f in self.factors)

    def amplitude(self, x, *, log_scale):
        """Scale each factor independently and preserve finite-factor and exact-node tangents."""
        product = 1
        total = -log_scale
        for factor in self.factors:
            amplitude = getattr(factor, "amplitude", None)
            if amplitude is None:
                log = wavefunction_values(factor, x)
                _require(log.isfinite().all(), "a factor with nodes must implement amplitude")
                shift = log.real.detach()
                value = (log - shift).exp()
            else:
                with torch.no_grad():
                    logabs = wavefunction_values(factor, x).real
                    shift = torch.where(logabs.isfinite(), logabs, 0.0)
                value = amplitude(x, log_scale=shift)
            total = total + shift
            product = product * value
        return product * total.exp()
