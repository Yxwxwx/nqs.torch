"""Autoregressive MPS initialization and bounded-degree recurrent updates."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import isfinite, sqrt
from operator import index
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nqs_torch._quimb._mps import canonical_banks
from nqs_torch.hilbert import Space
from nqs_torch.wavefunction import RecurrentKernel

from .autoregressive import Autoregressive

if TYPE_CHECKING:
    from nqs_torch._quimb import MatrixProductState


class _Site(nn.Module):
    """One GEMM for all parents and successors, including the affine offset."""

    def __init__(self, bank, dim, extra):
        super().__init__()
        self.dim: int = dim
        self.width = bank.shape[1] // dim
        self.complex_values = bank.is_complex()
        weights = F.pad(bank, (0, 0, 0, extra + 1))
        self.weight = nn.Parameter(torch.view_as_real(weights) if self.complex_values else weights)
        self.metric = nn.Parameter(bank.real.new_ones(self.width))

    def forward(self, inputs):
        w = torch.view_as_complex(self.weight) if self.complex_values else self.weight
        h = torch.addmm(w[-1], inputs, w[:-1]).reshape(len(inputs), self.dim, self.width)
        # Evaluate the RMS in scaled coordinates. A zero branch has exactly zero mass.
        peak = h.detach().abs().amax((1, 2), keepdim=True)
        u = h / torch.where(peak == 0, 1.0, peak)
        squared = u.abs().square()
        norm2 = squared.mean((1, 2), keepdim=True)
        hidden = u * torch.where(norm2 == 0, 1.0, norm2).rsqrt()
        # Scale each output separately: tiny amplitudes can be representable
        # while their squared norms underflow to zero.
        weighted = h * self.metric
        scale = weighted.detach().abs().amax(-1)
        zero = scale == 0
        safe = scale.masked_fill(zero, 1.0)
        mass = (weighted / safe[..., None]).abs().square().sum(-1)
        logits = (mass.masked_fill(zero, 1.0).log() + 2 * safe.log()).masked_fill(zero, -torch.inf)
        return logits, hidden


class _GraphDecoder(nn.Module):
    def __init__(
        self, banks: Sequence[Tensor], dims: Sequence[int], edges: Iterable[tuple[int, int]]
    ) -> None:
        super().__init__()
        self.dim: int = max(dims)
        widths = [b.shape[1] // d for b, d in zip(banks, dims, strict=True)]
        self.sites: nn.ModuleList = nn.ModuleList()
        self.live: list[tuple[int, ...]] = []
        self.parents: list[tuple[int, ...]] = []
        self.phase: nn.ParameterList = nn.ParameterList()
        self.edges: tuple[tuple[int, int], ...] = tuple(
            sorted((index(a), index(b)) for a, b in edges)
        )
        if len(set(self.edges)) != len(self.edges) or any(
            not 0 <= a < b - 1 < len(dims) - 1 for a, b in self.edges
        ):
            raise ValueError(
                "extra edges must be distinct forward links skipping at least one site"
            )
        # After site i, retain only earlier selected vectors with unconsumed edges.
        active = ()
        size = 0
        for i, (bank, d) in enumerate(zip(banks, dims, strict=True)):
            sources = tuple(a for a, b in self.edges if b == i)
            self.parents.append(tuple(active.index(a) for a in sources))
            self.sites.append(_Site(bank, d, sum(widths[a] for a in sources)))
            phase = bank.real.new_zeros((widths[i] + 1, 2))
            # Prefix phases are initially trivial. The final scalar carries the MPS phase.
            phase[0 if i == len(dims) - 1 else -1, 0] = 1.0
            self.phase.append(nn.Parameter(phase))
            incoming = (*active, i - 1) if i else ()
            active = tuple(a for a in incoming if any(j == a and b > i for j, b in self.edges))
            self.live.append(tuple(incoming.index(a) for a in active))
            size = max(size, d * widths[i] + sum(widths[a] for a in active))
        self.state_bytes: int = banks[0].element_size() * size

    def step(self, token, state, *, site):
        if site:
            previous, *saved = state
            rows = torch.arange(len(token), device=token.device)
            h = previous[rows, token]
            inputs = (
                torch.cat([h, *(saved[k] for k in self.parents[site])], 1)
                if self.parents[site]
                else h
            )
            saved.append(h)
        else:
            saved = []
            inputs = token.new_ones(
                (len(token), 1),
                dtype=torch.complex128 if self.sites[0].complex_values else torch.float64,
            )
        logits, hidden = self.sites[site](inputs)
        return F.pad(logits, (0, self.dim - logits.shape[1]), value=-torch.inf), (
            hidden,
            *(saved[k] for k in self.live[site]),
        )

    def prepare_recurrent(self):
        return RecurrentKernel(self.step, self.state_bytes, 16 * self.state_bytes)

    def forward(self, tokens, *, target=None):
        logits, angles = [], []
        state = ()
        rows = torch.arange(len(tokens), device=tokens.device)
        for i, t in enumerate(tokens.unbind(1)):
            values, state = self.step(t, state, site=i)
            logits.append(values)
            if target is not None:
                chosen = state[0][rows, target[:, i]]
                w = torch.view_as_complex(self.phase[i])
                z = (chosen * w[:-1]).sum(-1) + w[-1]
                angles.append(z.angle())
        scores = torch.stack(logits, 1)
        return scores if target is None else (scores, torch.stack(angles, 1).sum(1))


class MPSRNN(Autoregressive[_GraphDecoder, Space]):
    """Li et al. matrix-edge graph RNN seeded by a right-canonical quimb MPS.

    Extra (source, destination) edges start at zero. Masks renormalize each
    conditional, so a sector-pure seed preserves its original normalized state.
    Optional init_noise perturbs canonical rows once, before adding graph edges.
    It sets the RMS norm per row, independent of the physical and bond dimensions.
    """

    def __init__(
        self,
        space: Space,
        mps: MatrixProductState,
        *,
        edges: Iterable[tuple[int, int]] = (),
        init_noise: float = 0.0,
        device: str | torch.device | None = None,
        execution: str = "auto",
    ) -> None:
        if isinstance(init_noise, bool) or not isfinite(init_noise) or init_noise < 0:
            raise ValueError("init_noise must be finite and nonnegative")
        banks = canonical_banks(mps, space.dims, device)
        if init_noise:
            for bank in banks:
                bank.add_(torch.randn_like(bank), alpha=init_noise / sqrt(bank.shape[1]))
        super().__init__(space, _GraphDecoder(banks, space.dims, edges), execution=execution)
        self.sample_log_reuse: bool = type(self) is MPSRNN

    def checkpoint_identity(self) -> dict[str, tuple[tuple[int, int], ...]]:
        return {"edges": self.amplitude_model.edges}

    def finalize_autoregressive(self, x: Tensor, *, log_probability: Tensor) -> Tensor | None:
        return None

    def forward(self, x: Tensor) -> Tensor:
        return self._joint_log_psi(x, allow_nodes=True)
