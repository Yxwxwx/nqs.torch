"""Single and weighted sums of Slater determinants in the ordered Fock basis."""

from operator import index
from typing import SupportsIndex

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import nn

from nqs_torch._dispatch import validate_execution
from nqs_torch.hilbert import Space
from nqs_torch.linalg import slogdet
from nqs_torch.wavefunction import PreparedNeighbors

from ._ops._determinant import determinant_sum
from ._ops._multi_slater import multislater
from ._ops._neighbors import sparse_changes, supports_cpu_neighbors
from ._ops._occupation import occupied_rows


def _parameters(value, shape, complex_enabled, dtype, device, initialize):
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("Slater models use real float32 or float64 parameters")
    if value is None:
        real = torch.empty(shape, dtype=dtype, device=device)
        initialize(real)
        imaginary = torch.zeros_like(real) if complex_enabled else None
    else:
        # Convert Python sequences through their inferred NumPy precision so
        # float64 initialization does not first round through torch's default dtype.
        if not isinstance(value, torch.Tensor):
            value = np.asarray(value)
        value = torch.as_tensor(value, device=device).detach()
        if value.shape != shape:
            raise ValueError(f"initial tensor must have shape {shape}, got {tuple(value.shape)}")
        if value.is_complex() and not complex_enabled:
            raise ValueError("complex initialization requires enabling complex parameters")
        real = value.real.to(dtype).clone()
        imaginary = None
        if complex_enabled:
            imaginary = (
                value.imag.to(dtype).clone() if value.is_complex() else torch.zeros_like(real)
            )
    return nn.Parameter(real), None if imaginary is None else nn.Parameter(imaginary)


def _spectral_input(real, imaginary):
    return torch.complex(real, imaginary) if imaginary is not None else real


def _orthogonal(orbitals):
    if orbitals.shape[-1]:
        for matrix in orbitals.reshape(-1, *orbitals.shape[-2:]):
            nn.init.orthogonal_(matrix)


class Slater(nn.Module):
    """A trainable determinant with [spin orbitals, electrons] orbital columns."""

    _modes: torch.Tensor
    n_electrons: int
    execution: str
    orbitals: nn.Parameter
    orbitals_imag: nn.Parameter | None

    amplitude_supports_row_scale = True

    def __init__(
        self,
        space: Space,
        *,
        orbitals: torch.Tensor | ArrayLike | None = None,
        complex_orbitals: bool = False,
        execution: str = "auto",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.space = space
        validate_execution(execution)
        self.execution = execution
        self._bits, self.n_electrons, _ = space.fermion_layout
        modes = self._bits * len(space.dims)
        self.orbitals, self.orbitals_imag = _parameters(
            orbitals, (modes, self.n_electrons), complex_orbitals, dtype, device, _orthogonal
        )
        self.register_buffer(
            "_modes", torch.arange(modes, device=self.orbitals.device), persistent=False
        )

    def _occupied_matrix(self, x):
        rows = occupied_rows(x, self._modes, self._bits, self.n_electrons)
        orbitals = _spectral_input(self.orbitals, self.orbitals_imag)
        return orbitals[rows]

    @property
    def real_amplitudes(self) -> bool:
        return self.orbitals_imag is None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [B] complex log amplitude in ascending spin-orbital order."""
        # A single nonzero log determinant has an LU-based differential.
        factor = torch.linalg.slogdet if self.execution == "torch" else slogdet
        phase, logabs = factor(self._occupied_matrix(x))
        return torch.complex(logabs, torch.where(phase == 0, 0.0, phase.angle()))

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate scaled amplitudes, including their derivatives at nodes."""
        matrix = self._occupied_matrix(x).unsqueeze(1)
        return determinant_sum(
            matrix, matrix.new_ones(1), log_scale=log_scale, execution=self.execution
        )

    def prepare_neighbors(self, x: torch.Tensor, *, n_neighbors: int) -> PreparedNeighbors | None:
        """Reuse fixed-within-call orbitals for rank-one and rank-two row changes."""
        order = self.n_electrons
        width = len(self._modes)
        if (
            type(self) is not Slater
            or order < 2
            or 16 * len(x) * width * order > 64 << 20
            or not supports_cpu_neighbors(
                self, x, self.orbitals, minimum_neighbors=8 * len(x), n_neighbors=n_neighbors
            )
        ):
            return None
        orbitals = _spectral_input(self.orbitals, self.orbitals_imag)
        occupied = occupied_rows(x, self._modes, self._bits, order)
        center = orbitals[occupied]
        inverse, info = torch.linalg.inv_ex(center)
        condition = center.abs().sum(2).amax(1) * inverse.abs().sum(2).amax(1)
        if not ((info == 0) & (condition <= 1e4)).all():
            return None
        sign, logabs = torch.linalg.slogdet(center)
        logs = torch.complex(logabs, sign.angle())
        rotations = orbitals @ inverse
        positions = torch.searchsorted(occupied, self._modes.expand(len(x), -1).contiguous())

        def evaluate(parent, states):
            indices, change, counts = sparse_changes(x[parent], states, self._bits)
            removed = torch.where(change < 0, indices, width).topk(2, largest=False).values
            added = torch.where(change > 0, indices, width).topk(2, largest=False).values
            old = positions[parent[:, None], removed % width].clamp_max(order - 1)
            new = positions[parent[:, None], added % width]
            # Unchanged orbitals keep their relative order; account for the removed
            # orbitals and the ordinal of each insertion in the new sorted basis.
            new = new - (removed[:, None, :] < added[:, :, None]).sum(2)
            parity = old + new
            double = counts == 4
            swapped = (parity[:, 0] + double * (parity[:, 1] + 1)) & 1
            row = parent[:, None]
            block = rotations[row[:, :, None], (added % width)[:, :, None], old[:, None, :]]
            diagonal = block[:, 0, 0] * block[:, 1, 1]
            cross = block[:, 0, 1] * block[:, 1, 0]
            ratio = torch.where(double, diagonal - cross, block[:, 0, 0])
            scale = torch.where(double, diagonal.abs() + cross.abs(), ratio.abs()).clamp_min(1)
            fallback = (
                ((counts != 2) & ~double) | ~torch.isfinite(ratio) | (ratio.abs() <= 1e-8 * scale)
            )
            ratio = ratio * sign[parent] * (1 - 2 * swapped)
            result = torch.complex(logabs[parent] + ratio.abs().log(), ratio.angle())
            if fallback.any():
                result[fallback] = self(states[fallback])
            return result

        return PreparedNeighbors(logs, evaluate)


class MultiSlater(nn.Module):
    """A trainable weighted sum of determinants and independent orbital sets."""

    _modes: torch.Tensor
    n_electrons: int
    execution: str
    orbitals: nn.Parameter
    orbitals_imag: nn.Parameter | None
    coefficients: nn.Parameter
    coefficients_imag: nn.Parameter | None

    amplitude_supports_row_scale = True

    def __init__(
        self,
        space: Space,
        n_determinants: SupportsIndex = 2,
        *,
        orbitals: torch.Tensor | ArrayLike | None = None,
        coefficients: torch.Tensor | ArrayLike | None = None,
        complex_orbitals: bool = False,
        complex_coefficients: bool = False,
        determinant_chunk_size: SupportsIndex | None = None,
        memory_budget_bytes: SupportsIndex = 256 << 20,
        execution: str = "auto",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.space = space
        validate_execution(execution)
        self.execution = execution
        n_determinants = index(n_determinants)
        if n_determinants < 1:
            raise ValueError("n_determinants must be positive")
        self._operator_budget = index(memory_budget_bytes)
        self._term_cap = (
            n_determinants if determinant_chunk_size is None else index(determinant_chunk_size)
        )
        if min(self._operator_budget, self._term_cap) < 1:
            raise ValueError("determinant_chunk_size and memory_budget_bytes must be positive")
        self._bits, self.n_electrons, _ = space.fermion_layout
        modes = self._bits * len(space.dims)
        self.orbitals, self.orbitals_imag = _parameters(
            orbitals,
            (n_determinants, modes, self.n_electrons),
            complex_orbitals,
            dtype,
            device,
            _orthogonal,
        )
        self.coefficients, self.coefficients_imag = _parameters(
            coefficients,
            (n_determinants,),
            complex_coefficients,
            dtype,
            self.orbitals.device,
            nn.init.ones_,
        )
        self.register_buffer(
            "_modes", torch.arange(modes, device=self.orbitals.device), persistent=False
        )

    def _evaluate(self, x, log_scale):
        rows = occupied_rows(x, self._modes, self._bits, self.n_electrons)
        orbitals = _spectral_input(self.orbitals, self.orbitals_imag)
        coefficients = _spectral_input(self.coefficients, self.coefficients_imag)
        return multislater(
            orbitals,
            coefficients,
            rows,
            log_scale,
            self._term_cap,
            self._operator_budget,
            self.execution,
        )

    @property
    def real_amplitudes(self) -> bool:
        return self.orbitals_imag is None and self.coefficients_imag is None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [B] complex log amplitude, with real part -inf at a node."""
        return self._evaluate(x, None)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate the differentiable scaled sum, including singular terms."""
        return self._evaluate(x, log_scale)
