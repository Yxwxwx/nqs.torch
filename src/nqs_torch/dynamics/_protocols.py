"""Core protocols, active-parameter layout, and exception contracts for dynamics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Callable, Literal, Protocol

import torch

from nqs_torch._precision.failure import NumericalFailure
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import trainable_parameters
from nqs_torch.optimizer.solver import SolveResult


class TDVPContractError(ValueError):
    """Raised when an unsupported or mathematically inconsistent TDVP combination is requested."""


class LowESSError(NumericalFailure):
    """Raised when step-local importance reweighting drops below the configured ESS threshold."""

    def __init__(self, message: str, *, ess_fraction: float, threshold: float):
        super().__init__(message)
        self.ess_fraction = ess_fraction
        self.threshold = threshold


class StepRejectedError(NumericalFailure):
    """Raised when an adaptive integrator cannot accept a step within min_dt / max_rejections."""


class TangentMap(Protocol):
    """Normalized, centered, realified tangent operator for a frozen stage state."""

    n_parameters: int
    device: torch.device
    parallel: SampleParallel

    def jvp(self, velocity: torch.Tensor) -> torch.Tensor: ...

    def adjoint(self, target: torch.Tensor) -> torch.Tensor: ...

    def metric_matvec(self, velocity: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class TangentProblem:
    """Linear least-squares problem at one frozen stage (theta_i, t_i)."""

    tangent: Any
    target: torch.Tensor
    propagation: Literal["real", "imag"]
    energy: torch.Tensor
    variance: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RHSResult:
    """Parameter velocity and diagnostics returned by one EvolutionRHS evaluation."""

    velocity: torch.Tensor
    diagnostics: dict[str, Any]
    raw_metric_matvec: Callable[[torch.Tensor], torch.Tensor] | None = None
    normalized_state: torch.Tensor | None = None
    stage_observables: dict[str, Any] | None = None
    velocity_finite: bool | None = None


class EvolutionRHS(Protocol):
    """Evaluate parameter velocity dtheta/dt at (time, parameters, context)."""

    def evaluate(
        self,
        time: float,
        parameters: torch.Tensor,
        context: dict[str, Any],
        /,
    ) -> RHSResult: ...


class TangentSolver(Protocol):
    """Solve a stage TangentProblem for the flat real parameter velocity."""

    def solve(self, problem: TangentProblem, /) -> tuple[SolveResult, torch.Tensor]: ...


@dataclass(frozen=True)
class ParameterSnapshot:
    """Detached copy of active parameters and model buffers for transactional rollback."""

    active: tuple[torch.Tensor, ...]
    buffers: tuple[torch.Tensor, ...]


class ActiveParameterLayout:
    """Ordered active-parameter coordinate map supporting frozen subsets and safe binding."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        trainable_parameters(model)  # Validates real floating-point active parameters.
        named_active = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if not named_active:
            raise ValueError("TDVP requires at least one trainable parameter (requires_grad=True)")
        self.names: tuple[str, ...] = tuple(name for name, _ in named_active)
        self.parameters: tuple[torch.nn.Parameter, ...] = tuple(p for _, p in named_active)
        self.sizes: tuple[int, ...] = tuple(p.numel() for p in self.parameters)
        self.n_parameters: int = sum(self.sizes)
        self.device: torch.device = self.parameters[0].device
        if any(p.device != self.device for p in self.parameters[1:]):
            raise ValueError("all active TDVP parameters must reside on the same device")
        self.entries: tuple[tuple[str, tuple[int, ...], str], ...] = tuple(
            (name, tuple(p.shape), str(p.dtype)) for name, p in named_active
        )
        self.all_parameter_names: tuple[str, ...] = tuple(
            name for name, _ in model.named_parameters()
        )
        self.frozen_names: tuple[str, ...] = tuple(
            name for name, p in model.named_parameters() if not p.requires_grad
        )
        payload = {
            "active": [[n, list(s), d] for n, s, d in self.entries],
            "all": list(self.all_parameter_names),
        }
        self.fingerprint: str = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def verify(self, model: torch.nn.Module | None = None) -> None:
        """Ensure the model's active parameter set has not silently mutated."""
        target = self.model if model is None else model
        current = tuple(
            (name, tuple(p.shape), str(p.dtype))
            for name, p in target.named_parameters()
            if p.requires_grad
        )
        if current != self.entries:
            raise RuntimeError(
                "active parameter layout changed during evolution; rebuild TDVP after "
                "modifying requires_grad or model structure"
            )

    @torch.no_grad()
    def flatten(self) -> torch.Tensor:
        """Return a detached FP64 flat vector of active parameter values."""
        return torch.cat([p.detach().reshape(-1).to(torch.float64) for p in self.parameters])

    @torch.no_grad()
    def bind(self, vector: torch.Tensor) -> None:
        """Copy flat active parameter values into the model without using .data."""
        if vector.shape != (self.n_parameters,):
            raise ValueError(
                f"expected parameter vector of length {self.n_parameters}, got {tuple(vector.shape)}"
            )
        for param, part in zip(self.parameters, vector.split(self.sizes), strict=True):
            param.copy_(part.reshape_as(param).to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def snapshot(self) -> ParameterSnapshot:
        """Clone active parameter values and model buffers for rollback."""
        return ParameterSnapshot(
            active=tuple(p.detach().clone() for p in self.parameters),
            buffers=tuple(b.detach().clone() for b in self.model.buffers()),
        )

    @torch.no_grad()
    def restore(self, snap: ParameterSnapshot) -> None:
        """Restore active parameters and model buffers from a snapshot without using .data."""
        for param, saved in zip(self.parameters, snap.active, strict=True):
            param.copy_(saved)
        for buf, saved in zip(self.model.buffers(), snap.buffers, strict=True):
            buf.copy_(saved)

    def metadata(self) -> dict[str, Any]:
        """Serializable metadata describing the exact active-parameter layout."""
        return {
            "active_entries": [[n, list(s), d] for n, s, d in self.entries],
            "frozen_names": list(self.frozen_names),
            "n_parameters": self.n_parameters,
            "fingerprint": self.fingerprint,
        }

    @staticmethod
    def restore_active_set(model: torch.nn.Module, saved_metadata: dict[str, Any]) -> None:
        """Restore requires_grad flags from checkpoint metadata and verify exact shapes/dtypes."""
        saved_entries = [
            (entry[0], tuple(entry[1]), entry[2]) for entry in saved_metadata["active_entries"]
        ]
        active_set = {name for name, _, _ in saved_entries}
        named = dict(model.named_parameters())
        missing = [name for name in active_set if name not in named]
        if missing:
            raise ValueError(f"checkpoint active parameters missing from model: {missing}")
        for name, param in named.items():
            param.requires_grad_(name in active_set)
        actual = [
            (name, tuple(p.shape), str(p.dtype))
            for name, p in model.named_parameters()
            if p.requires_grad
        ]
        if actual != saved_entries:
            raise ValueError(
                "checkpoint active parameter layout (names, order, shapes, or dtypes) does not match model"
            )
