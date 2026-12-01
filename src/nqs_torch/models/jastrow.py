"""Positive Jastrow wavefunction with independent pair correlations."""

import torch
from torch import nn

from ._ops._occupation import visible_bits, visible_features


class Jastrow(nn.Module):
    """Each trainable coupling multiplies one unordered off-diagonal pair."""

    def __init__(
        self,
        space,
        *,
        encoding="binary",
        use_visible_bias=False,
        dtype=torch.float64,
        device=None,
    ):
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Jastrow uses real float32 or float64 parameters")
        self._sites = len(space.dims)
        self._bits = visible_bits(space, encoding)
        width = self._sites * self._bits
        pairs = torch.triu_indices(width, width, offset=1, device=device)
        self.register_buffer("_pairs", pairs, persistent=False)
        self.couplings = nn.Parameter(torch.zeros(pairs.shape[1], dtype=dtype, device=device))
        self.visible_bias = (
            nn.Parameter(torch.zeros(width, dtype=dtype, device=device))
            if use_visible_bias
            else None
        )

    def forward(self, x):
        """Return a real [B] log amplitude in the selected occupation encoding."""
        visible = visible_features(x, self._sites, self._bits, self.couplings.dtype)
        left, right = self._pairs.unbind()
        result = (visible[:, left] * visible[:, right]) @ self.couplings
        return result if self.visible_bias is None else result + visible @ self.visible_bias
