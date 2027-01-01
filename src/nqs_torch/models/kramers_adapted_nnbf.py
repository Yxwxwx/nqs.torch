"""Odd-electron Kramers families on adjacent spinors."""

from collections.abc import Sequence
from math import isfinite, prod
from operator import index
from typing import Literal, cast

import torch
from torch import nn

from nqs_torch._dispatch import use_triton_cofactors
from nqs_torch._wavefunction import amplitude_from_logs, log_scale_axes, scale_amplitude
from nqs_torch.hilbert import Space
from nqs_torch.kramers import _check_space, _partner, time_reverse
from nqs_torch.memory import _inference_budget

from ._ops._determinant import determinant_sum, signed_log, tile_capacity
from ._ops._occupation import check_shape, occupied_rows


def _check_module(module: nn.Module) -> None:
    if any(
        isinstance(m, (nn.modules.dropout._DropoutNd, nn.modules.batchnorm._BatchNorm))
        for m in module.modules()
    ):
        raise ValueError("Kramers orbitals must be deterministic and batch independent")
    if any(p.requires_grad and not p.is_floating_point() for p in module.parameters()):
        raise TypeError("Kramers models require real floating-point parameters")


class KramersPairedStates(nn.Module):
    """Interleave K representative states with their exact time reverses.

    Supply a [B,K] module or a sequence of K scalar modules. Each raw amplitude
    provider takes precedence over forward. For forward-only modules explicitly
    select 'amplitude' or 'log'. Log-only derivatives require nonzero amplitudes.
    All modules must act independently on each row.
    """

    real_amplitudes = False
    amplitude_supports_matrix_scale = True
    kramers_paired = True

    def __init__(
        self,
        space: Space,
        representatives: nn.Module | Sequence[nn.Module],
        *,
        n_pairs: int | None = None,
        forward_returns: Literal["amplitude", "log"] | None = None,
    ) -> None:
        super().__init__()
        self.space = space
        shared = isinstance(representatives, nn.Module)
        self.representatives = nn.ModuleList([representatives] if shared else representatives)
        if not self.representatives:
            raise ValueError("provide at least one representative")
        count = getattr(representatives, "n_states", 1) if shared else len(self.representatives)
        pairs = count if n_pairs is None else n_pairs
        _check_space(space, pairs)
        self.n_pairs = index(pairs)
        if not shared and self.n_pairs != count:
            raise ValueError("expected one module per representative")
        self.n_states = 2 * self.n_pairs
        self.forward_returns = forward_returns
        if forward_returns not in ("amplitude", "log", None):
            raise ValueError("forward_returns must be 'amplitude' or 'log'")
        for module in self.representatives:
            if forward_returns is None and not callable(getattr(module, "amplitude", None)):
                raise ValueError("set forward_returns for representatives without amplitude")
            _check_module(module)

    @property
    def supports_nodal_amplitude(self) -> bool:
        """Whether all representatives supply raw derivatives at a node."""
        return self.forward_returns == "amplitude" or all(
            callable(getattr(module, "amplitude", None)) for module in self.representatives
        )

    def checkpoint_identity(self) -> dict[str, object]:
        """Distinguish raw and log representatives with identical tensor schemas."""
        return dict(n_pairs=self.n_pairs, forward_returns=self.forward_returns)

    def _columns(self, x, scale):
        check_shape(x, len(self.space.dims))
        tx, sign = time_reverse(x)
        rows = torch.cat((x, tx))
        width = self.n_pairs if len(self.representatives) == 1 else 1
        parts = []
        for i, module in enumerate(self.representatives):
            raw = getattr(module, "amplitude", None)
            shift = None if scale is None else scale[:, i * width : (i + 1) * width]
            if raw is None:
                values = module(rows)
            elif shift is not None and getattr(module, "amplitude_supports_matrix_scale", False):
                values = raw(rows, log_scale=shift)
                shift = None
            elif (
                shift is not None
                and width == 1
                and getattr(module, "amplitude_supports_row_scale", False)
            ):
                values = raw(rows, log_scale=shift[:, 0])
                shift = None
            else:
                values = raw(rows, log_scale=0.0)
            if values.ndim == 1 and width == 1:
                values = values[:, None]
            if values.shape != (len(rows), width) or values.device != x.device:
                raise ValueError(
                    "representatives must return one column per pair on the input device"
                )
            if raw is None and self.forward_returns == "log":
                if shift is not None:
                    values = amplitude_from_logs(values, shift)
            elif scale is None:
                values = signed_log(values, 0.0)
            elif shift is not None:
                values = scale_amplitude(values, -shift)
            parts.append(values)
        a, b = torch.cat(parts, 1).to(torch.complex128).chunk(2)
        if scale is None:
            # Transform only the phase. A nonzero log-only row may lie below exp's range.
            phase = (-sign[:, None] * (-1j * b.imag).exp()).angle()
            b = torch.complex(b.real, phase.masked_fill(b.real.isneginf(), 0.0))
            a = torch.complex(a.real, a.imag.masked_fill(a.real.isneginf(), 0.0))
        else:
            b = -sign[:, None] * b.conj()
        return torch.stack((a, b), -1).flatten(1)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate both orientations in one call per module, in the requested column gauges."""
        scale = log_scale_axes(log_scale, len(x), self.n_states, x.device).expand(
            len(x), self.n_states
        )
        return self._columns(x, torch.cat((scale[:, ::2], scale[:, 1::2])))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return physical complex log amplitudes in adjacent order."""
        return self._columns(x, None)


def _bounded_components(tensor: torch.Tensor) -> torch.Tensor:
    # Leave room in FP64 for three orbital factors, a coefficient and summation.
    a = torch.view_as_real(tensor.detach()).abs()
    return ((a == 0) | ((a >= 1.0e-64) & (a <= 1.0e64))).all()


class KramersAdaptedNNBF(nn.Module):
    """Paired core backflow with K open spinors per determinant group.

    Custom networks map real pair-invariant features [B,L] to complex orbital
    corrections [B,R,L,m+K] or real and imaginary components [...,2]. They
    must be deterministic, with no interactions between rows. The trainable
    offset accepts a complex table [R,L,m+K]. A coefficient acts on a
    representative determinant and its conjugate on the partner.
    Set accelerate_cofactors to use the measured complex128 Triton backward
    path on supported GPUs. Other shapes keep the portable implementation.
    """

    real_amplitudes = False
    amplitude_supports_matrix_scale = True
    kramers_paired = True
    modes: torch.Tensor
    coefficients: torch.Tensor

    def __init__(
        self,
        space: Space,
        *,
        n_pairs: int,
        hidden_sizes: Sequence[int] = (32,),
        n_orbital_sets: int = 1,
        orbital_net: nn.Module | None = None,
        orbitals: torch.Tensor | None = None,
        coefficients: torch.Tensor | None = None,
        trainable_coefficients: bool = False,
        accelerate_cofactors: bool = False,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        memory_budget_bytes: int | None = None,
    ) -> None:
        super().__init__()
        self.n_electrons = _check_space(space, n_pairs)
        self.space = space
        self.n_pairs = index(n_pairs)
        self.n_states = 2 * self.n_pairs
        self.n_orbital_sets = r = index(n_orbital_sets)
        self.accelerate_cofactors = accelerate_cofactors
        if r < 1 or dtype not in (torch.float64, torch.float32):
            raise ValueError("use positive n_orbital_sets and real float64 or float32 parameters")
        self.memory_budget_bytes = (
            None if memory_budget_bytes is None else index(memory_budget_bytes)
        )
        self.core_pairs = m = self.n_electrons // 2
        sites = len(space.dims)
        shape = (r, sites, m + self.n_pairs)
        self.register_buffer("modes", torch.arange(sites, device=device), persistent=False)
        self._builtin = orbital_net is None
        if orbital_net is None:
            widths = (sites, *map(index, hidden_sizes), 2 * prod(shape))
            if min(widths) < 1:
                raise ValueError("hidden sizes must be positive")
            layers: list[nn.Module] = []
            for i, (left, right) in enumerate(zip(widths, widths[1:])):
                if i:
                    layers.append(nn.Tanh())
                layers.append(nn.Linear(left, right, dtype=dtype, device=device))
            orbital_net = nn.Sequential(*layers, nn.Unflatten(-1, (*shape, 2)))
        _check_module(orbital_net)
        self.orbital_net = orbital_net
        offset = torch.zeros(*shape, 2, dtype=dtype, device=device)
        if orbitals is not None:
            if orbitals.shape != shape or not torch.isfinite(orbitals).all():
                raise ValueError(f"expected finite initial orbitals of shape {shape}")
            torch.view_as_complex(offset).copy_(orbitals.detach())
        elif self._builtin:
            offset.normal_(std=0.25)
            for j in range(min(sites // 2, m + self.n_pairs)):
                offset[:, 2 * j, j, 0] += 0.65
        self.offset = nn.Parameter(offset)
        coeff = torch.zeros(r, self.n_pairs, 2, dtype=dtype, device=device)
        coeff[..., 0] = 1
        if coefficients is not None:
            if coefficients.shape != coeff.shape[:2] or not torch.isfinite(coefficients).all():
                raise ValueError("expected finite coefficients [n_orbital_sets,n_pairs]")
            torch.view_as_complex(coeff).copy_(coefficients.detach())
        if trainable_coefficients:
            self.coefficients = nn.Parameter(coeff)
        else:
            self.register_buffer("coefficients", coeff)

    @torch.no_grad()
    def initialize_holes(self, noise: float = 0.06) -> None:
        """Seed distinct frontier holes plus dense noise, before starting a run."""
        occupied = self.core_pairs + 1
        if self.n_pairs > occupied or self.n_pairs != self.n_orbital_sets or not self._builtin:
            raise ValueError("hole initialization requires the built-in network, R=K<=m+1")
        if not isfinite(noise) or noise <= 0:
            raise ValueError("noise must be finite and positive")
        self.offset.normal_(std=noise)
        layer = cast(nn.Sequential, self.orbital_net)[-2]
        for p in layer.parameters():
            p.mul_(noise)
        for i in range(self.n_pairs):
            hole = occupied - 1 - i
            for j, p in enumerate(p for p in range(occupied) if p != hole):
                self.offset[i, 2 * p, j, 0] += 1
            self.offset[i, 2 * hole, self.core_pairs + i, 0] += 1

    def _occupied(self, x):
        a, b = x[:, ::2], x[:, 1::2]
        d = a - b
        sigma = d.gather(1, d.abs().argmax(1, keepdim=True))
        z = torch.cat((a + b - 1, d * sigma), 1).to(self.offset.dtype)
        delta = self.orbital_net(z)
        if delta.is_complex():
            delta = torch.view_as_real(delta.resolve_conj())
        if (
            delta.shape != (len(x), *self.offset.shape)
            or delta.dtype != self.offset.dtype
            or delta.device != x.device
        ):
            raise ValueError(
                "orbital_net must match [B,R,L,m+K] complex or [...,2] real, dtype and device"
            )
        table = torch.view_as_complex(self.offset + (delta * 0.32 if self._builtin else delta))
        columns = torch.stack((table, _partner(table.mT).mT), -1).flatten(-2)
        occ = occupied_rows(x, self.modes, 1, self.n_electrons)
        return columns.gather(
            2, occ[:, None, :, None].expand(-1, self.n_orbital_sets, -1, columns.shape[-1])
        )

    def _tile(self, x, scale):
        block = self._occupied(x)
        n = self.n_electrons
        core, heads = block.split((n - 1, self.n_states), -1)
        c = torch.view_as_complex(self.coefficients)
        weights = torch.stack((c, c.conj()), -1).flatten(1)
        if (
            n == 3
            and block.dtype == torch.complex128
            and not torch._C._are_functorch_transforms_active()
            and not torch.compiler.is_compiling()
        ):
            # Every open spinor uses the same unconjugated cofactor vector.
            # Extreme scales and transformed Jacobians use the polar path below.
            bounded = _bounded_components(block) & _bounded_components(c)
            if scale is not None:
                bounded = bounded & (scale.abs() <= 350).all()
            if bounded:
                cofactor = torch.linalg.cross(core[..., 0], core[..., 1], dim=-1)
                terms = (cofactor[..., None] * heads).sum(-2)
                values = (terms * weights).sum(1)
                return signed_log(values, 0.0) if scale is None else scale_amplitude(values, -scale)
        matrices = torch.cat(
            (core[:, :, None].expand(-1, -1, self.n_states, -1, -1), heads.mT[..., None]), -1
        )
        matrices = matrices.transpose(1, 2).reshape(-1, self.n_orbital_sets, n, n)
        accelerator = None
        if (
            self.accelerate_cofactors
            and n in (5, 7)
            and torch.is_grad_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and use_triton_cofactors(matrices, weights, "auto")
        ):
            from nqs_torch._kernels.triton.models.cofactors import complex_cofactors

            accelerator = complex_cofactors
        v = determinant_sum(
            matrices, weights.T.repeat(len(x), 1), log_scale=scale, accelerator=accelerator
        )
        return v.reshape(len(x), self.n_states)

    def _evaluate(self, x, scale):
        check_shape(x, len(self.space.dims))
        if not len(x):
            return torch.view_as_complex(self.offset).new_empty(0, self.n_states)
        budget = self.memory_budget_bytes
        if (available := _inference_budget.get()) is not None:
            budget = min(budget, available) if budget is not None else available
        count = tile_capacity(self.n_electrons, 256 << 20 if budget is None else budget)
        size = count // (self.n_states * self.n_orbital_sets)
        if not size:
            raise MemoryError("Kramers determinant workspace cannot fit one row")
        if scale is not None:
            scale = (
                log_scale_axes(scale, len(x), self.n_states, x.device)
                .to(self.offset.dtype)
                .expand(len(x), self.n_states)
            )
        if len(x) <= size:
            return self._tile(x, scale)
        return torch.cat(
            [
                self._tile(x[i : i + size], None if scale is None else scale[i : i + size])
                for i in range(0, len(x), size)
            ]
        )

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Return scaled amplitudes with polynomial first derivatives even at nodes."""
        return self._evaluate(x, log_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return complex log amplitudes, using zero phase at exact nodes."""
        return self._evaluate(x, None)
