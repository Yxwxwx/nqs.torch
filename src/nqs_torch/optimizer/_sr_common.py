"""Energy targets and workspace limits shared by stochastic reconfiguration solvers."""

from dataclasses import dataclass, field
from math import isfinite
from operator import index
from typing import TYPE_CHECKING, Literal, Protocol

import torch

from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch.gradient._log_derivatives import LogDerivatives

if TYPE_CHECKING:
    from nqs_torch.sampler import SampleBatch


class _WeightedRows(Protocol):
    @property
    def samples(self) -> "SampleBatch": ...

    @property
    def weights(self) -> torch.Tensor: ...


class _EnergyRows(_WeightedRows, Protocol):
    @property
    def centered_values(self) -> torch.Tensor: ...


def _derivatives(model, estimate, chunk_size):
    return LogDerivatives(model, estimate.samples.configurations, chunk_size=chunk_size)


def _require_workspace(work, budget, device, parallel):
    total = work + compute_operand_bytes()
    maximum = parallel.max_(torch.tensor(total, device=device, dtype=torch.int64)).item()
    if maximum > budget:
        raise MemoryError(
            f"dense log derivatives and solve require about {maximum} bytes; limit {budget}"
        )


@dataclass(frozen=True)
class _EnergySR:
    """Weight the phase velocity of a single-state energy target, leaving the QGT intact."""

    if TYPE_CHECKING:
        diag_shift: float
        memory_budget_bytes: int | Literal["auto"] | None = field(init=False)
        tolerance: float = field(init=False)
        max_steps: int = field(init=False)

    phase_scale: float = field(default=1.0, kw_only=True)

    damping_mode: Literal["absolute", "relative"] = field(default="absolute", kw_only=True)

    def __post_init__(self) -> None:
        if not 0 < self.tolerance < 1 or index(self.max_steps) < 1:
            raise ValueError(
                f"{type(self).__name__} requires 0 < tolerance < 1 and positive max_steps"
            )
        if self.damping_mode not in ("absolute", "relative"):
            raise ValueError("damping_mode must be 'absolute' or 'relative'")
        if (
            isinstance(self.phase_scale, bool)
            or not isfinite(self.phase_scale)
            or self.phase_scale <= 0
        ):
            raise ValueError("phase_scale must be finite and positive")

    def _shift(self, qgt):
        return (
            qgt.relative_shift(self.diag_shift)
            if self.damping_mode == "relative"
            else self.diag_shift
        )

    def _budget(self, available=None):
        """Inherit the active plan, retaining the standalone 256 MiB default."""
        cap = self.memory_budget_bytes
        if available is not None:
            return available if cap in (None, "auto") else min(cap, available)
        if cap == "auto":
            raise ValueError("memory_budget_bytes='auto' requires a MemoryPolicy on the state")
        return 1 << 28 if cap is None else cap

    def _energy_target(self, centered):
        if self.phase_scale == 1.0 or not centered.is_complex():
            return 2 * centered
        return torch.complex(2 * centered.real, (2 * self.phase_scale) * centered.imag)
