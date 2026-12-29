"""Positive real restricted Boltzmann wavefunction."""

from operator import index
from typing import SupportsIndex

import torch
from torch import nn

from nqs_torch.hilbert import Space

from ._ops._occupation import visible_bits, visible_features


class RBM(nn.Module):
    """Real log amplitude on binary sites or interleaved SZ occupations."""

    hidden: nn.Linear
    visible_bias: nn.Parameter | None

    def __init__(
        self,
        space: Space,
        alpha: SupportsIndex = 1,
        *,
        encoding: str = "binary",
        use_visible_bias: bool = True,
        use_hidden_bias: bool = True,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.space = space
        alpha = index(alpha)
        if alpha < 1:
            raise ValueError("alpha must be positive")
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("RBM uses real float32 or float64 parameters")
        self._sites = len(space.dims)
        self._bits = visible_bits(space, encoding)
        width = self._sites * self._bits
        self.hidden = nn.Linear(width, alpha * width, use_hidden_bias, dtype=dtype, device=device)
        self.visible_bias = (
            nn.Parameter(torch.zeros(width, dtype=dtype, device=device))
            if use_visible_bias
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return a real [B] log amplitude using stable log(2 cosh)."""
        visible = visible_features(x, self._sites, self._bits, self.hidden.weight.dtype)
        field = self.hidden(visible)
        result = torch.logaddexp(field, -field).sum(dim=-1)
        return result if self.visible_bias is None else result + visible @ self.visible_bias
