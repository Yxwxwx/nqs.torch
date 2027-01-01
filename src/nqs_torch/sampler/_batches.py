"""Measured physical rows, ordered tuples and resumable chain state."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import isfinite
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, Self

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space

if TYPE_CHECKING:
    from ._positive_pairs import FrozenGuide


def _normalized_batch_weights(batch, parallel: SampleParallel) -> torch.Tensor:
    x, weights, counts = batch.configurations, batch.weights, batch.counts
    w = torch.ones(len(x), dtype=torch.float64, device=x.device)
    if (weights is not None and weights.is_complex()) or (
        counts is not None and counts.is_complex()
    ):
        statistics = w.new_tensor([0.0, 1.0])
    else:
        if weights is not None:
            w.mul_(weights.detach().to(torch.float64))
        if counts is not None:
            w.mul_(counts.to(torch.float64))
        valid = torch.isfinite(w) & (w >= 0)
        if weights is not None:
            valid &= (weights >= 0) & torch.isfinite(weights)
        if counts is not None:
            valid &= counts >= 0
        statistics = torch.stack((w.sum(), (~valid).sum().to(torch.float64)))
    mass, invalid = parallel.sum_(statistics)
    if not bool((invalid == 0) & torch.isfinite(mass) & (mass > 0)):
        raise ValueError(
            f"{type(batch).__name__} needs finite nonnegative weights with positive global mass"
        )
    return w / mass


@dataclass(frozen=True)
class _MeasuredBatch:
    """Physical rows or complete tuples, with the frozen log density for each draw."""

    _ndim: ClassVar[int]
    configurations: torch.Tensor
    log_measure: torch.Tensor
    weights: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    chain_ids: torch.Tensor | None = None
    time_ids: torch.Tensor | None = None
    proposal_log_prob: torch.Tensor | None = None
    guide_identity: str | None = None
    model_revision: tuple[tuple[int, int], ...] | None = None
    n_draws_local: int | None = None
    n_draws_global: int | None = None

    def __post_init__(self) -> None:
        name = type(self).__name__
        x = self.configurations
        if not isinstance(x, torch.Tensor) or x.dtype != torch.int64 or x.ndim != self._ndim:
            shape = "[B, L]" if self._ndim == 2 else "[B, K, L]"
            raise TypeError(f"{name}.configurations must be an int64 tensor {shape}")
        lm = self.log_measure
        if (
            not isinstance(lm, torch.Tensor)
            or lm.shape != (len(x),)
            or lm.device != x.device
            or not lm.is_floating_point()
        ):
            raise ValueError(f"{name}.log_measure must be a real tensor [B] on the same device")
        for field in ("weights", "counts", "chain_ids", "time_ids", "proposal_log_prob"):
            val = getattr(self, field)
            if val is not None and (
                not isinstance(val, torch.Tensor)
                or val.shape != (len(x),)
                or val.device != x.device
            ):
                raise ValueError(f"{name}.{field} must have shape [B] on the configuration device")
        for field in ("chain_ids", "time_ids"):
            ids = getattr(self, field)
            if ids is not None and ids.dtype not in (torch.int32, torch.int64):
                raise TypeError(f"{name}.{field} must be int32 or int64")
        if self.counts is not None and (self.chain_ids is not None or self.time_ids is not None):
            raise ValueError("counts cannot replace ordered chain observations")

    @classmethod
    def _empty(cls, shape, device, guide_identity) -> Self:
        return cls(
            torch.empty((0, *shape), dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float64, device=device),
            guide_identity=guide_identity,
            n_draws_local=0,
        )

    @classmethod
    def _from_sweeps(cls, xs, logs, size, rank, guide_identity) -> Self:
        """Flatten time-major sweeps, including a possibly partial last sweep."""
        chains = len(xs[0])
        ids = torch.arange(size, device=xs[0].device)
        return cls(
            configurations=(xs[0] if len(xs) == 1 else torch.cat(xs))[:size],
            log_measure=(logs[0] if len(logs) == 1 else torch.cat(logs))[:size],
            chain_ids=ids % chains + rank * chains,
            time_ids=ids // chains,
            guide_identity=guide_identity,
            n_draws_local=size,
        )

    def to(self, device: torch.device | str) -> Self:
        """Move all observation tensors together, retaining chain and measure metadata."""
        if self.configurations.device == torch.device(device):
            return self
        tensors = {
            field.name: value.to(device)
            for field in fields(self)
            if isinstance(value := getattr(self, field.name), torch.Tensor)
        }
        return replace(self, **tensors)

    def normalized_weights(self, parallel: SampleParallel = SampleParallel()) -> torch.Tensor:
        """Return local FP64 weights whose global sum over ``parallel`` equals 1."""
        return _normalized_batch_weights(self, parallel)


@dataclass(frozen=True)
class MeasureBatch(_MeasuredBatch):
    """Rank-local physical configurations [B, L] with a frozen unnormalized measure log u(x)."""

    _ndim = 2


@dataclass(frozen=True)
class QuaternionicMeasure:
    """Frozen parameters of the pair-volume law, in the physical amplitude gauge."""

    beta: float = 0.0
    row_floor: float = 1e-8

    def __post_init__(self) -> None:
        if not 0 <= self.beta <= 1 or not isfinite(self.row_floor) or self.row_floor <= 0:
            raise ValueError("require 0 <= beta <= 1 and a positive finite row_floor")

    @property
    def identity(self) -> str:
        return f"quaternionic:{float(self.beta).hex()}:{float(self.row_floor).hex()}"


@dataclass(frozen=True)
class TupleBatch(_MeasuredBatch):
    """Rank-local NES tuple configurations [B, K, L] with a frozen measure log u(X).

    Explicitly distinct from physical [B, L] batches: statistics, counts, and sample-space
    Gram dimensions are indexed by complete tuples [B], never flattened B*K physical rows.
    """

    _ndim = 3
    quaternionic: QuaternionicMeasure | None = None
    fit_batch: "TupleBatch | None" = None
    positive: FrozenGuide | None = None

    def to(self, device: torch.device | str) -> Self:
        batch = super().to(device)
        if batch is not self and self.fit_batch is not None:
            batch = replace(batch, fit_batch=self.fit_batch.to(device))
        if batch is not self and self.positive is not None:
            batch = replace(batch, positive=self.positive.to(device))
        return batch

    @property
    def n_tuples(self) -> int:
        return int(self.configurations.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.configurations.shape[1])

    def local_support_counts(self) -> dict[str, int]:
        """Count positive-mass rows, unordered tuples and motion at fixed replica positions."""
        x = self.configurations
        chains = self.chain_ids
        if self.weights is not None or self.counts is not None:
            active = torch.ones(len(x), device=x.device, dtype=torch.bool)
            for factor in (self.weights, self.counts):
                if factor is not None:
                    active &= factor > 0
            x = x[active]
            if chains is not None:
                chains = chains[active]
        # Sorting exact row IDs makes the count invariant to the determinant sign.
        # Leave the ordered samples and their statistical weights untouched.
        n_rows = n_tuples = 0
        slots = x.new_empty((0, self.n_states))
        if len(x):
            rows, ids = torch.unique(x.flatten(0, 1), dim=0, return_inverse=True)
            n_rows = len(rows)
            slots = ids.reshape(len(x), self.n_states)
            n_tuples = len(torch.unique(slots.sort(dim=1).values, dim=0))
        counts = {
            "n_distinct_physical_rows_local": n_rows,
            "n_distinct_unordered_tuples_local": n_tuples,
        }
        if chains is not None:
            # A tuple can move while one replica remains fixed. Compare exact
            # row IDs before sorting replicas, excluding chains seen only once.
            order = chains.argsort()
            _, sizes = torch.unique_consecutive(chains[order], return_counts=True)
            ordered = slots[order]
            ends = sizes.cumsum(0)
            # Count adjacent changes within each chain, omitting boundaries.
            cumulative = (ordered[1:] != ordered[:-1]).cumsum(0)
            prefix = torch.cat((ordered.new_zeros((1, self.n_states)), cumulative))
            static = prefix[ends - 1] == prefix[ends - sizes]
            repeated = sizes > 1
            counts.update(
                n_replica_slots_with_multiple_draws_local=int(repeated.sum()) * self.n_states,
                n_static_replica_slots_local=int((static & repeated[:, None]).sum()),
            )
        return counts

    def coalesce(self) -> "TupleBatch":
        """Coalesce identical complete [K, L] tuples into unique tuples with integer counts."""
        x = self.configurations
        if len(x) <= 1 or self.counts is not None:
            return self
        b, k, length = x.shape
        flat = x.reshape(b, k * length)
        uniq_flat, inverse, counts = torch.unique(
            flat, dim=0, return_inverse=True, return_counts=True
        )
        if len(uniq_flat) == b:
            return self
        # First occurrence index for log_measure and proposal_log_prob (identical for equal tuples)
        first = torch.empty(len(uniq_flat), dtype=torch.int64, device=x.device)
        first.scatter_reduce_(
            0, inverse, torch.arange(b, device=x.device), "amin", include_self=False
        )
        new_weights = None
        if self.weights is not None:
            if self.weights.is_complex() or not bool(
                (torch.isfinite(self.weights) & (self.weights >= 0)).all()
            ):
                raise ValueError("coalescing requires finite nonnegative weights")
            w_sum = torch.zeros(len(uniq_flat), dtype=torch.float64, device=x.device)
            w_sum.index_add_(0, inverse, self.weights.to(torch.float64))
            new_weights = w_sum / counts.to(torch.float64)
        return TupleBatch(
            configurations=uniq_flat.reshape(len(uniq_flat), k, length),
            log_measure=self.log_measure[first],
            weights=new_weights,
            counts=counts.to(torch.int64),
            proposal_log_prob=None
            if self.proposal_log_prob is None
            else self.proposal_log_prob[first],
            guide_identity=self.guide_identity,
            model_revision=self.model_revision,
            quaternionic=self.quaternionic,
            fit_batch=self.fit_batch,
            positive=self.positive,
            n_draws_local=self.n_draws_local or b,
            n_draws_global=self.n_draws_global,
        )


@dataclass
class _ChainState:
    _kind: ClassVar[str]

    configurations: torch.Tensor
    sweeps: int = 0
    accepted: int = 0
    attempts: int = 0
    guide_identity: str | None = None
    needs_burn_in: bool = False

    @property
    def acceptance_rate(self) -> float | None:
        return self.accepted / self.attempts if self.attempts else None

    def get_state(self) -> dict[str, Any]:
        return {
            "kind": self._kind,
            "configurations": self.configurations.detach().clone(),
            "sweeps": int(self.sweeps),
            "accepted": int(self.accepted),
            "attempts": int(self.attempts),
            "guide_identity": self.guide_identity,
            "needs_burn_in": self.needs_burn_in,
        }

    def set_state(self, payload: dict[str, Any]) -> None:
        device = self.configurations.device
        self.configurations = payload["configurations"].to(device=device, dtype=torch.int64).clone()
        self.sweeps = int(payload["sweeps"])
        self.accepted = int(payload["accepted"])
        self.attempts = int(payload["attempts"])
        self.guide_identity = payload.get("guide_identity")
        self.needs_burn_in = bool(payload.get("needs_burn_in", False))

    def clone(self) -> Self:
        return replace(self, configurations=self.configurations.detach().clone())


class MeasureSamplerState(_ChainState):
    """Persistent chain state for GuidedMixture MCMC."""

    _kind = "MeasureSamplerState"


@dataclass
class TupleSamplerState(_ChainState):
    """Persistent [n_chains, K, L] chain state for NESMetropolis."""

    _kind = "TupleSamplerState"
    auxiliary: "TupleSamplerState | None" = None
    extra_rng: torch.Tensor | None = None

    def get_state(self) -> dict[str, Any]:
        payload = super().get_state()
        if self.auxiliary is not None:
            payload["auxiliary"] = self.auxiliary.get_state()
        if self.extra_rng is not None:
            payload["extra_rng"] = self.extra_rng.clone()
        return payload

    def set_state(self, payload: dict[str, Any]) -> None:
        super().set_state(payload)
        self.auxiliary = None
        if "auxiliary" in payload:
            self.auxiliary = TupleSamplerState(self.configurations)
            self.auxiliary.set_state(payload["auxiliary"])
        self.extra_rng = payload["extra_rng"].cpu().clone() if "extra_rng" in payload else None

    def clone(self) -> Self:
        return replace(
            super().clone(),
            auxiliary=None if self.auxiliary is None else self.auxiliary.clone(),
            extra_rng=None if self.extra_rng is None else self.extra_rng.clone(),
        )


type _Components = torch.nn.Module | list[torch.nn.Module] | tuple[torch.nn.Module, ...]


class _Enumeration(Protocol):
    @property
    def is_exact_sum(self) -> bool: ...

    def configurations(
        self, space: Space, /, *, device: torch.device, parallel: SampleParallel
    ) -> torch.Tensor: ...


class _MeasureSampler(Protocol):
    def sample_measure(
        self,
        space: Space,
        target: _Components,
        /,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: MeasureSamplerState | None,
        parallel: SampleParallel,
        chunk_size: int,
    ) -> tuple[MeasureBatch, MeasureSamplerState | None]: ...


class _TupleSampler(Protocol):
    def sample_tuples(
        self,
        space: Space,
        family: torch.nn.Module,
        /,
        *,
        n_tuples: int,
        generator: torch.Generator,
        state: TupleSamplerState | None,
        parallel: SampleParallel,
        chunk_size: int,
    ) -> tuple[TupleBatch, TupleSamplerState | None]: ...
