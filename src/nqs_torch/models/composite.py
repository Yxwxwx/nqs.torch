"""Compose ordinary log wavefunctions while preserving derivatives at genuine nodes."""

from typing import cast

import torch
from torch import nn

from nqs_torch._module_guards import has_plain_forward
from nqs_torch._wavefunction import (
    _require,
    scale_amplitude,
    scaled_wavefunction,
    wavefunction_values,
)
from nqs_torch.hilbert import Space
from nqs_torch.wavefunction import PreparedNeighbors, prepare_neighbors


class ProductWavefunction(nn.Module):
    """Multiply amplitudes in the same ordered physical space, adding their raw logs."""

    sample_log_reuse = False

    amplitude_supports_row_scale = True

    space: Space | None = None
    factors: nn.ModuleList

    def __init__(self, *factors: nn.Module) -> None:
        super().__init__()
        if not factors or not all(isinstance(factor, nn.Module) for factor in factors):
            raise TypeError("supply one or more PyTorch module factors")
        spaces: list[Space] = [
            space for factor in factors if (space := getattr(factor, "space", None)) is not None
        ]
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

    @staticmethod
    def _combine(values):
        # Each product has at least one tensor-valued factor.
        logs = cast(torch.Tensor, sum(values))
        if logs.is_complex():
            return torch.complex(logs.real, torch.where(logs.real.isneginf(), 0.0, logs.imag))
        return logs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the log amplitudes and resolve phases at exact nodes."""
        return self._combine(wavefunction_values(f, x) for f in self.factors)

    def precision_components(self) -> dict[str, None]:
        """Resolve each factor's independent compute capability."""
        if type(self) is ProductWavefunction and has_plain_forward(self):
            return {f"factors.{i}": None for i in range(len(self.factors))}
        return {}

    def prepare_neighbors(self, x: torch.Tensor, *, n_neighbors: int) -> PreparedNeighbors | None:
        """Reuse any factor with a prepared neighbor evaluator."""
        if type(self) is not ProductWavefunction or not has_plain_forward(self):
            return None
        plans = [
            prepare_neighbors(f, x, n_neighbors=n_neighbors) if has_plain_forward(f) else None
            for f in self.factors
        ]
        if all(p is None for p in plans):
            return None

        def combine(parent, states):
            return self._combine(
                wavefunction_values(f, states)
                if p is None
                else (p.logpsi if parent is None else p.evaluate(parent, states))
                for f, p in zip(self.factors, plans, strict=True)
            )

        return PreparedNeighbors(combine(None, x), combine)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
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
                    # no_grad alone leaves forward AD active. Freeze the gauge for both AD modes.
                    logabs = wavefunction_values(factor, x).real.detach()
                    shift = torch.where(logabs.isfinite(), logabs, 0.0)
                value = scaled_wavefunction(factor, x, shift)
            total = total + shift
            product = product * value
        return scale_amplitude(product, total)
