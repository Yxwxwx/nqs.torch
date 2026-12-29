"""Configuration-dependent tensor backflow, following Du, Chen and Chan."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from typing import TYPE_CHECKING, TypedDict, Unpack

import torch
from torch import nn
from torch.nn import functional as F

from nqs_torch._module_guards import has_plain_tree
from nqs_torch._quimb._mps import MPSContraction
from nqs_torch.hilbert import Space

from ._ops import _Factory
from .tensor_network import TensorNetworkWavefunction

if TYPE_CHECKING:
    from nqs_torch._quimb import TensorNetwork

    from .tensor_network import _SiteBasis

    class _NetworkOptions(TypedDict, total=False):
        site_basis: _SiteBasis | None
        trainable: bool
        dtype: torch.dtype
        device: torch.device | str | None
        optimize: str
        boundary_chi: int | None
        memory_budget_bytes: int


class _Heads(nn.Module):
    """Group equal-sized independent output maps into one batched GEMM."""

    def __init__(self, n, width, size, factory):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, width, size, **factory))
        self.bias = nn.Parameter(torch.zeros(n, 1, size, **factory))
        nn.init.normal_(self.weight, std=0.005)

    def forward(self, h):
        return torch.baddbmm(self.bias, h, self.weight)


class _TensorBackflow(nn.Module):
    def __init__(
        self, dims: Sequence[int], sizes: Sequence[int], width: int, device: torch.device
    ) -> None:
        super().__init__()
        if width < 1:
            raise ValueError("hidden_size must be positive")
        factory: _Factory = {"device": device, "dtype": torch.float64}
        self.embed: nn.Embedding = nn.Embedding(max(dims), 16, **factory)
        self.qkv: nn.Linear = nn.Linear(16, 48, bias=False, **factory)
        self.output: nn.Linear = nn.Linear(16, 16, bias=False, **factory)
        self.norm: nn.LayerNorm = nn.LayerNorm(16, **factory)
        groups = defaultdict(list)
        for i, size in enumerate(sizes):
            groups[size].append(i)
        self.width: int = width
        self.sites: tuple[tuple[int, ...], ...] = tuple(tuple(g) for g in groups.values())
        self.input: nn.Linear = nn.Linear(16 * len(dims), width * len(sizes), **factory)
        nn.init.normal_(self.input.weight, std=0.005)
        nn.init.zeros_(self.input.bias)
        self.heads: nn.ModuleList = nn.ModuleList(
            _Heads(len(g), width, size, factory) for size, g in groups.items()
        )
        self.compress_tokens: bool = 2 * max(dims) <= len(dims)
        tokens = max(dims) if self.compress_tokens else len(dims)
        self.row_bytes: int = 8 * (16 * tokens**2 + 256 * len(dims) + 6 * width * len(sizes))

    def forward(self, x):
        # Without positional embeddings, equal IDs have identical Q, K, V.
        # Group their softmax terms exactly, then restore the site order.
        count = None
        if self.compress_tokens:
            ids = torch.arange(self.embed.num_embeddings, device=x.device)
            features = self.embed(ids)[None]
            count = (x[..., None] == ids).sum(1).to(features.dtype)
        else:
            features = self.embed(x)
        q, k, v = self.qkv(features).unflatten(-1, (3, 4, 4)).permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q * 0.5) @ k.transpose(-1, -2)
        if count is not None:
            scores = scores + count.log()[:, None, None, :]
        attended = scores.softmax(-1) @ v
        y = self.norm(features + self.output(attended.transpose(1, 2).flatten(2)))
        if self.compress_tokens:
            y = y.gather(1, x[..., None].expand(-1, -1, y.shape[-1]))
        hidden = F.leaky_relu(self.input(y.flatten(1)))
        groups = hidden.view(len(x), -1, self.width).transpose(0, 1)
        out = {}
        start = 0
        for sites, head in zip(self.sites, self.heads, strict=True):
            batch = head(groups[start : start + len(sites)])
            out.update(zip(sites, batch.unbind(0), strict=True))
            start += len(sites)
        return tuple(out[i] for i in range(len(out)))


class NeuralTensorNetwork(TensorNetworkWavefunction):
    """Add a per-configuration correction to each quimb tensor before contraction.

    A custom correction module returns one [batch, size] array per tensor
    in quimb pack order. Sparse sizes count stored elements in sorted blocks.
    """

    _conditioned = True

    def __init__(
        self,
        space: Space,
        tn: TensorNetwork,
        *,
        site_inds: Iterable[Hashable],
        hidden_size: int = 16,
        correction: nn.Module | None = None,
        **kwargs: Unpack[_NetworkOptions],
    ) -> None:
        super().__init__(space, tn, site_inds=site_inds, **kwargs)
        arrays = self._arrays()
        self.tensor_sizes: tuple[int, ...] = tuple(
            sum(v.numel() for v in a.values()) if isinstance(a, dict) else a.numel() for a in arrays
        )
        device = getattr(self, self._leaves[0][0]).device
        self.correction: nn.Module = (
            correction
            if correction is not None
            else _TensorBackflow(space.dims, self.tensor_sizes, hidden_size, device)
        )
        workspace = getattr(self.correction, "row_bytes", 0)
        if not isinstance(workspace, int) or workspace < 0:
            raise ValueError("correction row_bytes must be a nonnegative integer")
        self._extra_row_bytes = 64 * sum(self.tensor_sizes) + workspace

    def real_log_derivatives(self) -> bool:
        return (
            type(self) is NeuralTensorNetwork
            and not self._complex
            and type(self.correction) is _TensorBackflow
            and has_plain_tree(self)
        )

    def _deltas(self, states):
        deltas = self.correction(states)
        if len(deltas) != len(self.tensor_sizes) or any(
            delta.shape != (len(states), size)
            or delta.device != states.device
            or delta.dtype not in (torch.float64, torch.complex128)
            for delta, size in zip(deltas, self.tensor_sizes, strict=True)
        ):
            raise ValueError("correction must supply one same-device [B,size] tensor per site")
        if any(delta.is_complex() for delta in deltas) and not self._complex:
            raise ValueError("complex corrections require a complex tensor network")
        return deltas

    def _contract(self, arrays, states):
        deltas = self._deltas(states)
        plan = self._plan
        assert not isinstance(plan, MPSContraction)
        return plan(arrays, states, self._exponent, deltas)
