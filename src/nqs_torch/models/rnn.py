"""Causal gated recurrent wavefunctions with batch-local hidden state."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nqs_torch.hilbert import Space
from nqs_torch.wavefunction import RecurrentKernel

from ._ops import _Factory
from .autoregressive import Autoregressive


class _GRUDecoder(nn.Module):
    def __init__(
        self, dim: int, width: int, device: torch.device | str | None, joint: bool
    ) -> None:
        super().__init__()
        self.width: int = width
        factory: _Factory = {"device": device, "dtype": torch.float64}
        self.tokens: nn.Embedding = nn.Embedding(dim + 1, width, **factory)
        self.cell: nn.GRU = nn.GRU(width, width, batch_first=True, **factory)
        self.dim: int = dim
        self.head: nn.Linear = nn.Linear(width, 2 * dim if joint else dim, **factory)

    def _sequence(self, tokens):
        x = self.tokens(tokens)
        if not len(tokens):
            return x
        if torch._C._are_functorch_transforms_active() or (
            torch.is_grad_enabled() and not self.training
        ):
            # cuDNN lacks batching and forward-AD rules. Keep the PyTorch gate order.
            cell = self.cell
            gates = F.linear(x, getattr(cell, "weight_ih_l0"), getattr(cell, "bias_ih_l0"))
            h = x.new_zeros((len(x), self.width))
            states = []
            for a in gates.unbind(1):
                r, z, n = a.chunk(3, -1)
                rh, zh, nh = F.linear(
                    h, getattr(cell, "weight_hh_l0"), getattr(cell, "bias_hh_l0")
                ).chunk(3, -1)
                h = torch.lerp(torch.tanh(n + torch.sigmoid(r + rh) * nh), h, torch.sigmoid(z + zh))
                states.append(h)
            return torch.stack(states, 1)
        return self.cell(x)[0]

    def forward(self, tokens, *, target=None):
        y = self.head(self._sequence(tokens))
        logits = y[..., : self.dim]
        if target is None:
            return logits
        # Hibat-Allah et al., Appendix A. Evaluate only the selected local phases.
        phase = y[..., self.dim :].gather(-1, target[..., None]).squeeze(-1)
        return logits, torch.pi * F.softsign(phase).sum(1)

    def step(self, token, state, *, site):
        previous = state[0].unsqueeze(0) if state else None
        out, h = self.cell(self.tokens(token[:, None]), previous)
        return self.head(out[:, 0])[:, : self.dim], (h[0],)

    def prepare_recurrent(self):
        return RecurrentKernel(self.step, self.width * 8, self.width * 8 * 24)


class RNN(Autoregressive[_GRUDecoder, Space]):
    """GRU Born conditionals with a shared causal phase or a custom phase module."""

    def __init__(
        self,
        space: Space,
        *,
        hidden_size: int = 64,
        complex_phase: bool = True,
        phase_model: Callable[[Tensor], Tensor] | None = None,
        device: str | torch.device | None = None,
        execution: str = "auto",
    ) -> None:
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        joint = complex_phase and phase_model is None
        decoder = _GRUDecoder(max(space.dims), hidden_size, device, joint)
        super().__init__(space, decoder, phase_model, execution=execution)
        self._joint = joint
        self.sample_log_reuse: bool = type(self) is RNN and phase_model is None

    def finalize_autoregressive(self, x: Tensor, *, log_probability: Tensor) -> Tensor | None:
        if self._joint:
            return None
        return super().finalize_autoregressive(x, log_probability=log_probability)

    def forward(self, x: Tensor) -> Tensor:
        if not self._joint:
            return super().forward(x)
        return self._joint_log_psi(x)
