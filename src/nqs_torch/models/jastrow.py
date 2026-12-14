"""Positive Jastrow wavefunction with independent pair correlations."""

import torch
from torch import nn

from nqs_torch.wavefunction import PreparedNeighbors

from ._ops._neighbors import sparse_changes, supports_cpu_neighbors
from ._ops._occupation import visible_bits, visible_features


class Jastrow(nn.Module):
    """Each trainable coupling multiplies one unordered off-diagonal pair."""

    _pairs: torch.Tensor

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
        self.space = space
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
        if not torch.is_grad_enabled() and type(self) is Jastrow:
            prepared = self._quadratic(x)
            if prepared is not None:
                return prepared(x)
        visible = visible_features(x, self._sites, self._bits, self.couplings.dtype)
        left, right = self._pairs.unbind()
        result = (visible[:, left] * visible[:, right]) @ self.couplings
        return result if self.visible_bias is None else result + visible @ self.visible_bias

    def prepare_metropolis(self, x):
        """Reuse pair couplings without expanding all pairs per chain and proposal."""
        if type(self) is not Jastrow:
            return None
        prepared = self._quadratic(x)
        if prepared is None:
            return None
        return lambda current, logs, proposed: prepared(proposed)

    def _quadratic(self, x):
        width = self._sites * self._bits
        if (
            not x.is_cuda
            or self.couplings.dtype != torch.float64
            or not 32 <= width <= 1024
            or len(x) < max(64, width // 2)
        ):
            return None
        # The strictly upper triangle counts each pair once. Use an absolute
        # quadratic form so long trajectories cannot accumulate log-ratio drift.
        matrix = self.couplings.new_zeros((width, width))
        left, right = self._pairs.unbind()
        matrix[left, right] = self.couplings

        def evaluate(proposed):
            visible = visible_features(proposed, self._sites, self._bits, matrix.dtype)
            result = ((visible @ matrix) * visible).sum(1)
            return result if self.visible_bias is None else result + visible @ self.visible_bias

        return evaluate

    def prepare_neighbors(self, x, *, n_neighbors):
        """Cache the symmetric pair field for short CPU occupation changes."""
        # For small pair sums, ordinary forward and configuration deduplication win.
        if (
            type(self) is not Jastrow
            or n_neighbors * self.couplings.numel() < 1 << 16
            or not supports_cpu_neighbors(
                self, x, self.couplings, minimum_neighbors=8 * len(x), n_neighbors=n_neighbors
            )
        ):
            return None
        visible = visible_features(x, self._sites, self._bits, self.couplings.dtype)
        width = visible.shape[1]
        if 8 * (width**2 + len(x) * width) > 64 << 20:
            return None
        left, right = self._pairs
        coupling = self.couplings.new_zeros((width, width))
        coupling[left, right] = coupling[right, left] = self.couplings
        field = visible @ coupling
        logs = (visible * field).sum(1) * 0.5
        if self.visible_bias is not None:
            logs = logs + visible @ self.visible_bias
            field = field + self.visible_bias
        if not torch.isfinite(logs).all():
            return None

        def evaluate(parent, states):
            indices, change, counts = sparse_changes(x[parent], states, self._bits)
            change = change.to(field.dtype)
            linear = (change * field[parent[:, None], indices]).sum(1)
            pair = coupling[indices[:, :, None], indices[:, None, :]]
            quadratic = (pair * change[:, :, None] * change[:, None, :]).sum(dim=(1, 2))
            result = logs[parent] + linear + 0.5 * quadratic
            fallback = (counts > 4) | ~torch.isfinite(result)
            if fallback.any():
                result[fallback] = self(states[fallback])
            return result

        return PreparedNeighbors(logs, evaluate)
