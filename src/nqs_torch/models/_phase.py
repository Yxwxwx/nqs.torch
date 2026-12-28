"""Composable full-configuration phase modules for autoregressive and general wavefunctions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import index
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

from nqs_torch._wavefunction import _require

_ACTIVATIONS = {
    "tanh": torch.tanh,
    "gelu": F.gelu,
    "relu": F.relu,
    "silu": F.silu,
}


class MLPPhase(nn.Module):
    """Deterministic full-configuration MLP phase network ``int64[B, L] -> real[B]``.

    Designed as a general ``phase_model`` for ``Autoregressive`` / ``Transformer``
    wavefunctions (or any custom ansatz) when 1-body additive phases cannot capture
    many-body fermionic sign structure.

    Notes
    -----
    - ``init_output_weight_scale`` sets the standard deviation of the output linear
      layer weights to ``init_output_weight_scale / sqrt(last_hidden_width)``; it is
      an output weight scale, not the exact standard deviation of ``phi(x)``.
    - Uses deterministic per-configuration per-site one-hot encoding without dropout
      or batch-dependent normalization, so it is compatible with ``vmap``/JVP/VJP,
      heterogeneous ``local_dims``, and empty batches.
    - Does not enforce total spin ``S`` symmetry; attaching an arbitrary phase to a
      spin-adapted amplitude does not preserve ``SU(2)`` spin purity.
    """

    _dims: torch.Tensor
    _labels: torch.Tensor
    encoding: str = "per_site_one_hot"

    def __init__(
        self,
        local_dims: Sequence[int],
        *,
        hidden_sizes: Sequence[int] = (16,),
        activation: Literal["tanh", "gelu", "relu", "silu"] = "tanh",
        init_output_weight_scale: float = math.pi,
        init_output_bias_range: float = math.pi,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        dims = tuple(index(d) for d in local_dims)
        if not dims or any(d < 1 for d in dims):
            raise ValueError("local_dims must be a non-empty sequence of positive integers")
        hiddens = tuple(index(h) for h in hidden_sizes)
        if not hiddens or any(h < 1 for h in hiddens):
            raise ValueError("hidden_sizes must be a non-empty sequence of positive integers")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(_ACTIVATIONS)}, got {activation!r}")
        weight_scale = float(init_output_weight_scale)
        bias_range = float(init_output_bias_range)
        if not math.isfinite(weight_scale) or weight_scale < 0.0:
            raise ValueError("init_output_weight_scale must be finite and nonnegative")
        if not math.isfinite(bias_range) or bias_range < 0.0:
            raise ValueError("init_output_bias_range must be finite and nonnegative")
        if not dtype.is_floating_point or dtype.is_complex:
            raise TypeError("MLPPhase dtype must be a real floating-point dtype")

        self.local_dims: tuple[int, ...] = dims
        self.n_sites: int = len(dims)
        self.input_dim: int = sum(dims)
        self.hidden_sizes: tuple[int, ...] = hiddens
        self.activation_name: str = activation
        self._activation = _ACTIVATIONS[activation]
        self.init_output_weight_scale: float = weight_scale
        self.init_output_bias_range: float = bias_range
        self.register_buffer("_dims", torch.tensor(dims, device=device), persistent=False)
        self._uniform = all(d == dims[0] for d in dims)
        self.register_buffer("_labels", torch.arange(max(dims), device=device), persistent=False)

        factory: dict[str, Any] = {"dtype": dtype}
        if device is not None:
            factory["device"] = device

        layers: list[nn.Linear] = []
        in_features = self.input_dim
        for width in hiddens:
            layers.append(nn.Linear(in_features, width, **factory))
            in_features = width
        self.hidden_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(in_features, 1, **factory)

        # Match the verified O(pi) output initialization scale without extra RNG draws.
        if weight_scale > 0.0:
            nn.init.normal_(
                self.output_layer.weight, mean=0.0, std=weight_scale / math.sqrt(in_features)
            )
        else:
            nn.init.zeros_(self.output_layer.weight)
        if bias_range > 0.0:
            nn.init.uniform_(self.output_layer.bias, -bias_range, bias_range)
        else:
            nn.init.zeros_(self.output_layer.bias)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.n_sites:
            raise ValueError(f"expected configurations of shape [B, {self.n_sites}], got {x.shape}")
        if x.dtype != torch.int64:
            if x.is_floating_point() or x.is_complex():
                raise TypeError("MLPPhase expects integer configurations int64[B, L]")
            x = x.to(torch.int64)
        out_dtype = self.output_layer.weight.dtype
        if len(x) == 0:
            return torch.empty((0, self.input_dim), dtype=out_dtype, device=x.device)
        _require(
            ((x >= 0) & (x < self._dims)).all(),
            "configuration contains local state ID outside local_dims",
        )
        # one_hot uses scatter_ without a batching rule under vmap.
        if self._uniform:
            return (x[..., None] == self._labels).flatten(1).to(out_dtype)
        parts = [x[:, j, None] == self._labels[:d] for j, d in enumerate(self.local_dims)]
        return torch.cat(parts, dim=1).to(out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._encode(x)
        for layer in self.hidden_layers:
            h = self._activation(layer(h))
        return self.output_layer(h).squeeze(-1)

    def _memory_forward_workspace(self, sites: int) -> int:
        """Per-row byte estimate for one-hot encoding, hidden activations, output, and AD."""
        _ = sites
        elem = self.output_layer.weight.element_size()
        return elem * (2 * self.input_dim + 4 * sum(self.hidden_sizes) + 4)

    def checkpoint_identity(self) -> dict[str, Any]:
        """Return semantic architecture identity beyond parameter tensor shapes."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "encoding": self.encoding,
            "local_dims": list(self.local_dims),
            "hidden_sizes": list(self.hidden_sizes),
            "activation": self.activation_name,
            "init_output_weight_scale": float(self.init_output_weight_scale),
            "init_output_bias_range": float(self.init_output_bias_range),
            "dtype": str(self.output_layer.weight.dtype),
        }


@torch.no_grad()
def phase_spread_diagnostics(phase_model: nn.Module, probe_x: torch.Tensor) -> dict[str, float]:
    """Measure phase spread and circular dispersion ``D_phi = 1 - |E[exp(i phi)]|^2`` on a probe batch.

    Uses only the supplied ED-independent probe configurations ``probe_x``.
    """
    phi = phase_model(probe_x).to(torch.float64)
    if phi.ndim != 1 or len(phi) == 0:
        raise ValueError("probe_x must yield a non-empty 1D real phase tensor")
    if not bool(torch.isfinite(phi).all().item()):
        raise ValueError("phase_model produced nonfinite phases on probe_x")
    z = torch.polar(torch.ones_like(phi), phi)
    mean_r = float(z.mean().abs().item())
    d_phi = float(max(0.0, 1.0 - mean_r * mean_r))
    phi_std = float(phi.std(unbiased=False).item())
    # Pairwise phase differences (wrapped to [-pi, pi]) on up to 512 probe samples
    sub = phi[: min(len(phi), 512)]
    diff = sub[:, None] - sub[None, :]
    wrapped = torch.atan2(torch.sin(diff), torch.cos(diff))
    if len(sub) > 1:
        iu = torch.triu_indices(len(sub), len(sub), offset=1, device=phi.device)
        pair_raw_std = float(diff[iu[0], iu[1]].std(unbiased=False).item())
        pair_wrapped_abs_mean = float(wrapped[iu[0], iu[1]].abs().mean().item())
    else:
        pair_raw_std = 0.0
        pair_wrapped_abs_mean = 0.0
    return {
        "n_probes": float(len(phi)),
        "phase_std": phi_std,
        "phase_min": float(phi.min().item()),
        "phase_max": float(phi.max().item()),
        "pairwise_diff_std": pair_raw_std,
        "pairwise_wrapped_abs_mean": pair_wrapped_abs_mean,
        "mean_resultant_length": mean_r,
        "circular_dispersion_D_phi": d_phi,
    }
