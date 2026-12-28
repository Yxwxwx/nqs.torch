"""Multi-state and tuple samplers, explicit measure batches, and exact sector summation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, log
from operator import index
from typing import Any, ClassVar, Literal, Self

import torch

from nqs_torch._dispatch import use_triton_born_step
from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import (
    amplitude_from_logs,
    column_log_peaks,
    equilibrate_nes_tuples,
    fill_nes_amplitudes,
    recover_amplitude_rows,
    recover_nes_pivots,
    rescale_signed_logs,
    wavefunction_values,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert._configuration import bounded_dimension
from nqs_torch.linalg import repeated_rows
from nqs_torch.wavefunction import conditional_log_probs, log_born_normalizer, sample_physical_rows

from ._autoregressive import AutoregressiveSampler
from .rules import (
    CompositeRule,
    ConstrainedRule,
    FermionHopRule,
    UniformExcitationRule,
    _check_move,
    _has_fermion_layout,
    _propose_row,
    _sweep_rules,
    _sweep_size,
)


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
    if invalid > 0 or not torch.isfinite(mass) or mass <= 0:
        raise ValueError(
            f"{type(batch).__name__} needs finite nonnegative weights with positive global mass"
        )
    return w / mass


@dataclass(frozen=True)
class MeasureBatch:
    """Rank-local physical configurations [B, L] with a frozen unnormalized measure log u(x)."""

    configurations: torch.Tensor
    log_measure: torch.Tensor
    weights: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    chain_ids: torch.Tensor | None = None
    time_ids: torch.Tensor | None = None
    proposal_log_prob: torch.Tensor | None = None
    guide_identity: str | None = None
    model_revision: tuple | None = None
    n_draws_local: int | None = None
    n_draws_global: int | None = None

    def __post_init__(self):
        x = self.configurations
        if not isinstance(x, torch.Tensor) or x.dtype != torch.int64 or x.ndim != 2:
            raise TypeError("MeasureBatch.configurations must be an int64 tensor [B, L]")
        lm = self.log_measure
        if (
            not isinstance(lm, torch.Tensor)
            or lm.shape != (len(x),)
            or lm.device != x.device
            or not lm.is_floating_point()
        ):
            raise ValueError(
                "MeasureBatch.log_measure must be a real tensor [B] on the same device"
            )
        for name in ("weights", "counts", "chain_ids", "time_ids", "proposal_log_prob"):
            val = getattr(self, name)
            if val is not None and (
                not isinstance(val, torch.Tensor)
                or val.shape != (len(x),)
                or val.device != x.device
            ):
                raise ValueError(
                    f"MeasureBatch.{name} must have shape [B] on the configuration device"
                )
        if self.counts is not None and (self.chain_ids is not None or self.time_ids is not None):
            raise ValueError("counts cannot replace ordered chain observations")

    def normalized_weights(self, parallel: SampleParallel = SampleParallel()) -> torch.Tensor:
        """Return local FP64 weights whose global sum over ``parallel`` equals 1."""
        return _normalized_batch_weights(self, parallel)


@dataclass(frozen=True)
class TupleBatch:
    """Rank-local NES tuple configurations [B, K, L] with a frozen measure log u(X).

    Explicitly distinct from physical [B, L] batches: statistics, counts, and sample-space
    Gram dimensions are indexed by complete tuples [B], never flattened B*K physical rows.
    """

    configurations: torch.Tensor
    log_measure: torch.Tensor
    weights: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    chain_ids: torch.Tensor | None = None
    time_ids: torch.Tensor | None = None
    proposal_log_prob: torch.Tensor | None = None
    guide_identity: str | None = None
    model_revision: tuple | None = None
    n_draws_local: int | None = None
    n_draws_global: int | None = None

    def __post_init__(self):
        x = self.configurations
        if not isinstance(x, torch.Tensor) or x.dtype != torch.int64 or x.ndim != 3:
            raise TypeError("TupleBatch.configurations must be an int64 tensor [B, K, L]")
        lm = self.log_measure
        if (
            not isinstance(lm, torch.Tensor)
            or lm.shape != (len(x),)
            or lm.device != x.device
            or not lm.is_floating_point()
        ):
            raise ValueError("TupleBatch.log_measure must be a real tensor [B] on the same device")
        for name in ("weights", "counts", "chain_ids", "time_ids", "proposal_log_prob"):
            val = getattr(self, name)
            if val is not None and (
                not isinstance(val, torch.Tensor)
                or val.shape != (len(x),)
                or val.device != x.device
            ):
                raise ValueError(
                    f"TupleBatch.{name} must have shape [B] on the configuration device"
                )
        if self.counts is not None and (self.chain_ids is not None or self.time_ids is not None):
            raise ValueError("counts cannot replace ordered chain observations")

    @property
    def n_tuples(self) -> int:
        return int(self.configurations.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.configurations.shape[1])

    def normalized_weights(self, parallel: SampleParallel = SampleParallel()) -> torch.Tensor:
        """Return local FP64 tuple weights whose global sum over ``parallel`` equals 1."""
        return _normalized_batch_weights(self, parallel)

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
        first.scatter_(0, inverse, torch.arange(b, device=x.device))
        new_weights = None
        if self.weights is not None:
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


class TupleSamplerState(_ChainState):
    """Persistent [n_chains, K, L] chain state for NESMetropolis."""

    _kind = "TupleSamplerState"


class ExactSum:
    """Deterministic physical Hilbert-space enumeration (D states, never D^K tuples)."""

    is_exact_sum = True

    def __init__(self, *, max_states: int = 100_000, memory_budget_bytes: int = 1 << 30):
        self.max_states = index(max_states)
        self.memory_budget_bytes = index(memory_budget_bytes)
        if self.max_states < 1 or self.memory_budget_bytes < 1:
            raise ValueError("max_states and memory_budget_bytes must be positive")
        self._cache: tuple[int, torch.device, int, int, torch.Tensor] | None = None

    def configurations(
        self, space, *, device: torch.device, parallel: SampleParallel = SampleParallel()
    ) -> torch.Tensor:
        bytes_per_state = 8 * len(space.dims) + 128
        dim = bounded_dimension(
            space,
            max_states=self.max_states,
            memory_budget_bytes=self.memory_budget_bytes,
            bytes_per_state=bytes_per_state,
        )
        offset, count = parallel.partition(dim)
        if (
            self._cache is not None
            and self._cache[0] == id(space)
            and self._cache[1] == device
            and self._cache[2] == offset
            and self._cache[3] == count
        ):
            return self._cache[4]
        x = space.index.unrank(torch.arange(offset, offset + count, device=device))
        self._cache = (id(space), device, offset, count, x)
        return x


def _resolve_guide(space, guide):
    resolved = space.constrained_proposal if guide is None else guide
    if not hasattr(resolved, "sample") or not hasattr(resolved, "log_probability"):
        raise TypeError("guide must provide .sample(n, generator=...) and .log_probability(x)")
    return resolved


def _guide_identity(guide) -> str:
    return f"{type(guide).__module__}.{type(guide).__qualname__}"


def _extract_components(target) -> list[torch.nn.Module]:
    """Extract single-state component modules from a container or sequence without importing models."""
    if isinstance(target, (list, tuple)):
        return list(target)
    if hasattr(target, "states") and hasattr(target, "n_states"):
        return list(target.states)
    if hasattr(target, "n_states") and hasattr(target, "state_view"):
        return [target.state_view(i) for i in range(int(target.n_states))]
    return [target]


def _ar_component(module: torch.nn.Module) -> torch.nn.Module:
    model = getattr(module, "model", None)
    if hasattr(module, "verify_immutable") and isinstance(model, torch.nn.Module):
        return _ar_component(model)
    return module


def _can_sample_ar(module: torch.nn.Module) -> bool:
    raw = _ar_component(module)
    return (
        conditional_log_probs.resolve(raw) is not None
        or sample_physical_rows.resolve(raw) is not None
    )


def _eval_log_abs_components(
    components: list[torch.nn.Module], x: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Return [B, M] FP64 log |psi_m(x)| for each component (exact -inf at nodes)."""
    m = len(components)
    if len(x) == 0:
        return torch.empty((0, m), dtype=torch.float64, device=x.device)
    cols = []
    for comp in components:
        parts = []
        for batch in x.split(chunk_size):
            vals = wavefunction_values(comp, batch)
            parts.append(vals.real.to(torch.float64))
        cols.append(torch.cat(parts, dim=0))
    return torch.stack(cols, dim=1)


def _eval_family_rows_scaled(
    family, rows: torch.Tensor, col_scales: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Evaluate exp(-col_scales) * psi_a(rows) [N, K] in FP64/complex128 for MCMC updates."""
    n = len(rows)
    k = len(col_scales)
    if n == 0:
        return torch.empty((0, k), dtype=torch.complex128, device=rows.device)
    amp_fn = getattr(family, "amplitude", None)
    if not getattr(family, "amplitude_supports_matrix_scale", True):
        amp_fn = None
    scale = col_scales[None, :]
    chunks = []
    for start in range(0, n, chunk_size):
        sub = rows[start : start + chunk_size]
        if amp_fn is not None:
            val = amp_fn(sub, log_scale=scale)
        else:
            logs = family(sub)
            val = amplitude_from_logs(
                logs.to(torch.complex128 if logs.is_complex() else torch.float64),
                scale,
            )
        chunks.append(val.to(torch.complex128 if val.is_complex() else torch.float64))
    dt = chunks[0].dtype
    for c in chunks[1:]:
        dt = torch.promote_types(dt, c.dtype)
    return torch.cat([c.to(dt) for c in chunks], dim=0)


def _det_log_abs_from_phi(phi, row_scales, family, x, col_scales, chunk_size) -> torch.Tensor:
    if len(phi) == 0:
        return torch.empty(0, dtype=torch.float64, device=phi.device)
    if phi.shape[-1] == 1:
        result = phi[:, 0, 0].abs().log().to(torch.float64)
        return result if row_scales is None else result + row_scales[:, 0]
    gauge = None
    if row_scales is not None:
        recovered = row_scales.ne(0).any(dim=1)
        phi, row_gauges, col_gauges = equilibrate_nes_tuples(phi, recovered)
        row_gauges = row_scales + row_gauges
        gauges = col_scales + row_gauges[:, :, None] + col_gauges[:, None, :]
        phi = fill_nes_amplitudes(family, x.flatten(0, 1), phi, gauges, recovered, chunk_size)
        gauge = (row_gauges + col_gauges).sum(dim=1)
    _, logabsdet = torch.linalg.slogdet(phi)
    result = logabsdet.masked_fill(repeated_rows(phi, signed=True), -torch.inf).to(torch.float64)
    if gauge is not None:
        result = result + gauge
    if x is not None:
        pivots = recover_nes_pivots(family, x, phi, col_scales, chunk_size, result.isneginf())
        if pivots is not None:
            indices, balanced, row, column = pivots
            corrected = torch.linalg.slogdet(balanced).logabsdet
            result[indices] = corrected + row.sum(dim=1) + column.sum(dim=1)
    return result


def _eval_tuple_phi(
    family, x_tuples: torch.Tensor, col_scales: torch.Tensor, chunk_size: int, logs=None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return tuple matrices and optional row gauges relative to the common column gauges."""
    b, k, length = x_tuples.shape
    flat = x_tuples.reshape(b * k, length)
    phi = (
        rescale_signed_logs(logs, col_scales)
        if logs is not None
        else _eval_family_rows_scaled(
            family, flat, col_scales, max(1, (chunk_size // max(1, k)) * k)
        )
    )
    phi, row_scales = recover_amplitude_rows(family, flat, phi, col_scales, chunk_size)
    return phi.reshape(b, k, k), None if row_scales is None else row_scales.reshape(b, k)


def _eval_det_log_abs(
    family, x_tuples: torch.Tensor, col_scales: torch.Tensor, chunk_size: int, logs=None
) -> torch.Tensor:
    """Evaluate log |det(exp(-col_scales) * Phi(X))| with a restored row gauge."""
    if len(x_tuples) == 0:
        return col_scales.new_empty(0)
    phi, row_scales = _eval_tuple_phi(family, x_tuples, col_scales, chunk_size, logs)
    return _det_log_abs_from_phi(phi, row_scales, family, x_tuples, col_scales, chunk_size)


def _mixture_density(components, log_w, comp_scales, guide, eps, chunk_size):
    """Use the same unnormalized physical measure for MH moves and proposal construction."""
    log_eps = log(eps) if eps > 0.0 else -float("inf")

    def eval_log_u(
        states_batch: torch.Tensor, known_log_r: torch.Tensor | None = None
    ) -> torch.Tensor:
        la = _eval_log_abs_components(components, states_batch, chunk_size)
        terms = log_w[None, :] + 2.0 * (la - comp_scales[None, :])
        if eps > 0.0:
            lr = (
                guide.log_probability(states_batch).to(torch.float64)
                if known_log_r is None
                else known_log_r
            )
            g_term = (log_eps + lr)[:, None]
            all_terms = torch.cat((terms, g_term), dim=1)
        else:
            all_terms = terms
        return torch.logsumexp(all_terms, dim=1)

    return eval_log_u


class GuidedMixture:
    """Sample a shared physical measure for overlap penalties and cross-state evaluation.

    Samples from an unnormalized mixture over candidate/reference states plus a full-support
    guide r(x):
        u(x) = sum_a w_a exp(-2 s_a) |psi_a(x)|^2 + guide_strength * r(x)
    Never assumes unnormalized models (NNBF, TN, ProductWavefunction) provide exact Born
    normalization. When ``mode='auto'`` or ``'ar_mixture'`` and all components expose
    verified normalized autoregressive sampling, draws exact IID mixture samples with exact
    normalized log density.
    """

    def __init__(
        self,
        *,
        guide=None,
        guide_strength: float = 1e-3,
        component_weights: tuple[float, ...] | list[float] | None = None,
        fixed_component_log_scales: tuple[float, ...] | list[float] | None = None,
        mode: Literal["auto", "metropolis", "ar_mixture", "importance"] = "auto",
        rule=None,
        guide_jump_prob: float = 0.25,
        n_chains: int = 64,
        sweep_size: int = 1,
        n_discard: int = 16,
        anchor_probe_batches: int = 8,
        anchor_probe_size: int | None = None,
    ):
        if mode not in ("auto", "metropolis", "ar_mixture", "importance"):
            raise ValueError(
                "GuidedMixture mode must be 'auto', 'metropolis', 'ar_mixture', or 'importance'"
            )
        self.guide = guide
        self.guide_strength = float(guide_strength)
        if not isfinite(self.guide_strength) or self.guide_strength < 0:
            raise ValueError("guide_strength must be finite and nonnegative")
        if mode == "importance" and self.guide_strength < 0:
            raise ValueError("importance mode requires nonnegative guide_strength")
        self.component_weights = (
            None if component_weights is None else tuple(float(w) for w in component_weights)
        )
        if self.component_weights is not None and any(
            not isfinite(w) or w <= 0 for w in self.component_weights
        ):
            raise ValueError("component_weights must be finite and strictly positive")
        self.fixed_component_log_scales = (
            None
            if fixed_component_log_scales is None
            else tuple(float(s) for s in fixed_component_log_scales)
        )
        if self.fixed_component_log_scales is not None and (
            mode not in ("auto", "metropolis")
            or not self.fixed_component_log_scales
            or not all(isfinite(s) for s in self.fixed_component_log_scales)
        ):
            raise ValueError("fixed component log scales must be finite and used with Metropolis")
        self._fixed_measure_revision = None
        self._fixed_measure_guide = None
        self.mode = mode
        self.rule = ConstrainedRule() if rule is None else rule
        self.guide_jump_prob = float(guide_jump_prob)
        if not 0.0 <= self.guide_jump_prob <= 1.0:
            raise ValueError("guide_jump_prob must lie in [0, 1]")
        self.n_chains = index(n_chains)
        self.sweep_size = index(sweep_size)
        self.n_discard = index(n_discard)
        self.anchor_probe_batches = index(anchor_probe_batches)
        self.anchor_probe_size = None if anchor_probe_size is None else index(anchor_probe_size)
        if min(self.n_chains, self.sweep_size) < 1 or self.n_discard < 0:
            raise ValueError("n_chains and sweep_size must be positive and n_discard nonnegative")
        if self.anchor_probe_batches < 0:
            raise ValueError("anchor_probe_batches must be nonnegative")
        if self.anchor_probe_size is not None and self.anchor_probe_size < 1:
            raise ValueError("anchor_probe_size must be positive when provided")
        self.diagnostics: dict[str, Any] = {}

    def _weights(self, m, device):
        fixed_scales = self.fixed_component_log_scales
        if fixed_scales is not None and len(fixed_scales) != m:
            raise ValueError(f"expected {m} fixed component log scales, got {len(fixed_scales)}")
        if self.component_weights is not None:
            if len(self.component_weights) != m:
                raise ValueError(
                    f"expected {m} component_weights, got {len(self.component_weights)}"
                )
            w_comp = torch.tensor(self.component_weights, dtype=torch.float64, device=device)
        else:
            w_comp = torch.ones(m, dtype=torch.float64, device=device)
        return w_comp

    def _bind_fixed_measure(self, target, components, guide):
        roots = (target,) if isinstance(target, torch.nn.Module) else components
        if isinstance(guide, torch.nn.Module):
            roots = (*roots, guide)
        revision = (
            tuple((id(mod), mod.training) for root in roots for mod in root.modules()),
            tuple(
                (id(t), t._version) for root in roots for t in (*root.parameters(), *root.buffers())
            ),
            self.fixed_component_log_scales,
            self.component_weights,
            self.guide_strength,
        )
        if self._fixed_measure_revision is None:
            self._fixed_measure_revision = revision
            # Two instances of the same proposal class can assign different masses.
            self._fixed_measure_guide = guide
        elif self._fixed_measure_guide is not guide or revision != self._fixed_measure_revision:
            raise ValueError("fixed mixture is stale; rebuild it for the changed target")

    @torch.no_grad()
    def fixed_log_measure(
        self, space, target, x: torch.Tensor, *, chunk_size: int = 4096
    ) -> torch.Tensor:
        """Evaluate the fixed Metropolis log u(x) on local rows without drawing samples.

        Requires explicit component scales. The model and mixture must stay frozen
        across this call, warmup and production. A true node has log mass -inf.
        """
        if self.fixed_component_log_scales is None:
            raise ValueError("fixed_log_measure requires fixed_component_log_scales")
        size = index(chunk_size)
        if size < 1:
            raise ValueError("chunk_size must be positive")
        rows = space.check(x)
        components = _extract_components(target)
        weights = self._weights(len(components), rows.device)
        guide = _resolve_guide(space, self.guide)
        self._bind_fixed_measure(target, components, guide)
        if not len(rows):
            return weights.new_empty(0)
        scales = weights.new_tensor(self.fixed_component_log_scales)
        log_u = _mixture_density(
            components, weights.log(), scales, guide, self.guide_strength, size
        )
        return torch.cat([log_u(block) for block in rows.split(size)])

    @torch.no_grad()
    def sample_measure(
        self,
        space,
        target,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: MeasureSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
        _warmup_only_sweeps: int | None = None,
    ) -> tuple[MeasureBatch, MeasureSamplerState | None]:
        """Draw ``n_samples`` rank-local configurations with frozen log_measure."""
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, generator.device):
                return GuidedMixture.sample_measure(
                    self,
                    space,
                    target,
                    n_samples=n_samples,
                    generator=generator,
                    state=state,
                    parallel=parallel,
                    chunk_size=chunk_size,
                    _warmup_only_sweeps=_warmup_only_sweeps,
                )
        n_samples = index(n_samples)
        if n_samples < 0:
            raise ValueError("n_samples must be nonnegative")
        device = generator.device
        guide = _resolve_guide(space, self.guide)
        gid = _guide_identity(guide)
        components = _extract_components(target)
        m = len(components)
        fixed_scales = self.fixed_component_log_scales
        w_comp = self._weights(m, device)
        log_w = w_comp.log()

        all_ar = all(_can_sample_ar(c) for c in components)
        if self.mode == "ar_mixture" and not all_ar:
            raise TypeError(
                "GuidedMixture(mode='ar_mixture') requires all components to support normalized AR sampling"
            )
        effective_mode = (
            "ar_mixture"
            if (self.mode == "auto" and all_ar and fixed_scales is None)
            else ("metropolis" if self.mode == "auto" else self.mode)
        )

        if fixed_scales is not None:
            before_collective(self._bind_fixed_measure, target, components, guide)

        if n_samples == 0:
            if effective_mode == "metropolis" and parallel.group is not None:
                # Participate in coordinated local-peak + bounded witness probe collectives with -inf sentinels
                def _empty_gm_peaks():
                    return torch.full((m,), -torch.inf, dtype=torch.float64, device=device)

                neg_inf_comp = before_collective(_empty_gm_peaks)
                global_comp_peak = parallel.max_(neg_inf_comp)
                probe_attempts = 0
                while (
                    bool((~global_comp_peak.isfinite()).any().item())
                    and probe_attempts < self.anchor_probe_batches
                ):
                    probe_attempts += 1
                    cand_peak = before_collective(lambda: global_comp_peak.clone())
                    global_comp_peak = parallel.max_(cand_peak)
                if bool((~global_comp_peak.isfinite()).any().item()):
                    failed_comps = [
                        i for i, bad in enumerate((~global_comp_peak.isfinite()).tolist()) if bad
                    ]
                    self.diagnostics = {
                        "mode": "metropolis",
                        "n_samples_local": 0,
                        "anchor_status": "anchor_not_found",
                        "anchor_probe_attempts": probe_attempts,
                        "anchor_probes_evaluated": 0,
                        "failed_components": failed_comps,
                    }
                    raise NumericalValueError(
                        f"anchor_not_found: GuidedMixture could not find a nonzero amplitude witness "
                        f"for component(s) {failed_comps} after {probe_attempts} bounded probe batch(es); "
                        "bounded probe failure does not prove identically zero wavefunctions"
                    )
                # Mirror the chain-initialization and chain-sweep rendezvous of non-empty ranks.
                before_collective(lambda: None)
                before_collective(lambda: None)
            elif effective_mode != "metropolis":
                before_collective(lambda: None)
            empty_x = torch.empty((0, len(space.dims)), dtype=torch.int64, device=device)
            empty_lm = torch.empty(0, dtype=torch.float64, device=device)
            self.diagnostics = {
                "mode": effective_mode,
                "n_samples_local": 0,
                "acceptance_rate": None,
            }
            return MeasureBatch(empty_x, empty_lm, guide_identity=gid, n_draws_local=0), state

        def draw_importance():
            x, log_q = guide.sample(n_samples, generator=generator)
            self.diagnostics = {
                "mode": "importance",
                "n_samples_local": n_samples,
                "acceptance_rate": None,
                "guide_identity": gid,
            }
            return (
                MeasureBatch(
                    configurations=x,
                    log_measure=log_q.to(torch.float64),
                    proposal_log_prob=log_q.to(torch.float64),
                    guide_identity=gid,
                    n_draws_local=n_samples,
                ),
                None,
            )

        def draw_ar():
            # Exact normalized mixture: alpha_a = w_a / Z, alpha_g = eps / Z
            eps = self.guide_strength
            total_w = float(w_comp.sum().item()) + eps
            probs = torch.cat((w_comp, w_comp.new_tensor([eps]))) / total_w
            log_probs = probs.log()
            comp_ids = torch.multinomial(
                probs, num_samples=n_samples, replacement=True, generator=generator
            )
            x_out = torch.empty((n_samples, len(space.dims)), dtype=torch.int64, device=device)
            ar_sampler = AutoregressiveSampler(space, method="iid", chunk_size=chunk_size)
            log_norms = []
            for idx, comp in enumerate(components):
                raw_comp = _ar_component(comp)
                ln = log_born_normalizer(raw_comp, space=space, device=device)
                log_norms.append(0.0 if ln is None else float(ln.item()))
                mask = comp_ids == idx
                cnt = int(mask.sum().item())
                if cnt > 0:
                    sb, _ = ar_sampler.sample(raw_comp, n_samples=cnt, generator=generator)
                    x_out[mask] = sb.configurations
            g_mask = comp_ids == m
            g_cnt = int(g_mask.sum().item())
            if g_cnt > 0:
                xg, _ = guide.sample(g_cnt, generator=generator)
                x_out[g_mask] = xg
            # Exact log mixture density log q(x) = logsumexp(log(alpha_a) + 2*Re(log psi_a) - log Z_a, log(alpha_g) + log r(x))
            # Evaluate on unwrapped AR models so any FrozenState.log_scale_offset does not shift normalized log p_a(x).
            raw_components = [_ar_component(c) for c in components]
            log_abs = _eval_log_abs_components(raw_components, x_out, chunk_size)
            ln_t = torch.tensor(log_norms, dtype=torch.float64, device=device)
            terms = [log_probs[i] + 2.0 * log_abs[:, i] - ln_t[i] for i in range(m)]
            if eps > 0.0:
                log_r = guide.log_probability(x_out).to(torch.float64)
                terms.append(log_probs[m] + log_r)
            log_u = torch.logsumexp(torch.stack(terms, dim=1), dim=1)
            self.diagnostics = {
                "mode": "ar_mixture",
                "n_samples_local": n_samples,
                "acceptance_rate": 1.0,
                "guide_identity": gid,
            }
            return (
                MeasureBatch(
                    configurations=x_out,
                    log_measure=log_u,
                    proposal_log_prob=log_u,
                    guide_identity=gid,
                    n_draws_local=n_samples,
                ),
                None,
            )

        if effective_mode == "importance":
            return before_collective(draw_importance)
        if effective_mode == "ar_mixture":
            return before_collective(draw_ar)

        # General Metropolis-Hastings on common unnormalized measure u(x)
        # Freeze per-component log-scales s_a using current chain states (globally balanced).
        # The guide r(x) is already normalized (sum_x r(x) = 1), so using eps * r(x) directly
        # keeps the total guide mass bounded by pi_g <= eps / (sum_a w_a + eps) (<= eps / (1 + eps)
        # for default unit or normalized weights sum_a w_a >= 1) regardless of Hilbert dimension D.
        n_chains = self.n_chains

        def _local_gm_peaks():
            if state is None or state.configurations.shape != (n_chains, len(space.dims)):
                x_loc, _ = guide.sample(n_chains, generator=generator)
                burn_loc = self.n_discard
            else:
                x_loc = state.configurations.to(device=device, dtype=torch.int64).clone()
                burn_loc = 0
            probe_log_abs = _eval_log_abs_components(components, x_loc, chunk_size)
            if bool(torch.isnan(probe_log_abs).any()) or bool(torch.isposinf(probe_log_abs).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) log-amplitude encountered in GuidedMixture peak probe"
                )
            probe_log_r = guide.log_probability(x_loc).to(torch.float64)
            if bool(torch.isnan(probe_log_r).any()) or bool(torch.isposinf(probe_log_r).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) guide log-probability encountered in GuidedMixture"
                )
            return x_loc, burn_loc, probe_log_abs.amax(dim=0).clone(), probe_log_r

        x, burn_in, local_comp_peak, probe_log_r = before_collective(_local_gm_peaks)
        global_comp_peak = parallel.max_(local_comp_peak)

        # Bounded witness recovery if any component had no finite nonzero amplitude on initial probe.
        # Normal finite-witness paths skip this loop completely with zero extra RNG or collectives.
        anchor_probe_attempts = 0
        anchor_probes_evaluated = 0
        probe_n = (
            self.anchor_probe_size if self.anchor_probe_size is not None else max(64, n_chains)
        )
        while (
            bool((~global_comp_peak.isfinite()).any().item())
            and anchor_probe_attempts < self.anchor_probe_batches
        ):
            anchor_probe_attempts += 1

            def _local_gm_witness_probe():
                px, _ = guide.sample(probe_n, generator=generator)
                pla = _eval_log_abs_components(components, px, chunk_size)
                if bool(torch.isnan(pla).any()) or bool(torch.isposinf(pla).any()):
                    raise NumericalValueError(
                        "nonfinite (NaN or +inf) log-amplitude encountered in GuidedMixture witness probe"
                    )
                return torch.maximum(global_comp_peak, pla.amax(dim=0)).clone()

            cand_peak = before_collective(_local_gm_witness_probe)
            global_comp_peak = parallel.max_(cand_peak)
            anchor_probes_evaluated += probe_n

        if bool((~global_comp_peak.isfinite()).any().item()):
            failed_comps = [
                i for i, bad in enumerate((~global_comp_peak.isfinite()).tolist()) if bad
            ]
            self.diagnostics = {
                "mode": "metropolis",
                "n_samples_local": n_samples,
                "n_chains": n_chains,
                "guide_identity": gid,
                "guide_strength": self.guide_strength,
                "guide_anchor_mode": "normalized_guide",
                "anchor_status": "anchor_not_found",
                "anchor_probe_attempts": anchor_probe_attempts,
                "anchor_probes_evaluated": anchor_probes_evaluated,
                "failed_components": failed_comps,
            }
            raise NumericalValueError(
                f"anchor_not_found: GuidedMixture could not find a nonzero amplitude witness "
                f"for component(s) {failed_comps} after {anchor_probe_attempts} bounded probe batch(es) "
                f"({anchor_probes_evaluated} local probes); bounded probe failure does not prove "
                "identically zero wavefunctions"
            )
        comp_scales = (
            global_comp_peak
            if fixed_scales is None
            else torch.tensor(fixed_scales, dtype=torch.float64, device=device)
        )

        eps = self.guide_strength
        eval_log_u = _mixture_density(components, log_w, comp_scales, guide, eps, chunk_size)

        def _init_chains_gm():
            # Rank-local chain initialization (including node-avoiding retries) completes
            # before the rendezvous, so a local fault cannot strand other ranks.
            x_cur = x
            lu = eval_log_u(x_cur, probe_log_r)
            if eps == 0.0:
                for _ in range(32):
                    dead = ~torch.isfinite(lu)
                    if not bool(dead.any()):
                        break
                    fresh, fresh_r = guide.sample(n_chains, generator=generator)
                    x_cur = torch.where(dead[:, None], fresh, x_cur)
                    lu = torch.where(dead, eval_log_u(x_cur, fresh_r), lu)
                if not bool(torch.isfinite(lu).all()):
                    raise NumericalValueError(
                        "GuidedMixture(guide_strength=0) could not initialize chains away from nodes"
                    )
            return x_cur, lu

        x, log_u = before_collective(_init_chains_gm)

        accepted_total = 0
        attempts_total = 0
        sweeps_done = 0

        def one_sweep(cur_x: torch.Tensor, cur_lu: torch.Tensor):
            nonlocal accepted_total, attempts_total, sweeps_done
            for _ in range(self.sweep_size):
                u_jump = torch.rand(
                    1, dtype=torch.float64, device=device, generator=generator
                ).item()
                if u_jump < self.guide_jump_prob:
                    prop, prop_lr = guide.sample(n_chains, generator=generator)
                    cur_lr = guide.log_probability(cur_x).to(torch.float64)
                    prop_lu = eval_log_u(prop, prop_lr)
                    log_acc = (prop_lu - cur_lu) + (cur_lr - prop_lr)
                    legal = torch.isfinite(prop_lu)
                else:
                    prop, corr = self.rule(space, cur_x, generator=generator)
                    _check_move(cur_x, prop, corr)
                    legal = space.contains(prop)
                    cand = torch.where(legal[:, None], prop, cur_x)
                    prop_lu = eval_log_u(cand)
                    log_acc = prop_lu - cur_lu
                    if corr is not None:
                        log_acc = log_acc + corr.to(torch.float64)
                    prop = cand
                    legal = legal & torch.isfinite(prop_lu)
                u = torch.rand(n_chains, dtype=torch.float64, device=device, generator=generator)
                accept = legal & (u.clamp_min(1e-300).log() < log_acc)
                cur_x = torch.where(accept[:, None], prop, cur_x)
                cur_lu = torch.where(accept, prop_lu, cur_lu)
                accepted_total += int(accept.sum().item())
                attempts_total += n_chains
            sweeps_done += 1
            return cur_x, cur_lu

        if _warmup_only_sweeps is not None:
            burn_in = _warmup_only_sweeps
        steps_needed = (
            0 if _warmup_only_sweeps is not None else (n_samples + n_chains - 1) // n_chains
        )

        def _run_chains_gm():
            # All rank-local MCMC sweeps finish before one rendezvous; callers then communicate.
            cx, clu = x, log_u
            for _ in range(burn_in):
                cx, clu = one_sweep(cx, clu)
            chain_range = (
                torch.arange(n_chains, dtype=torch.int64, device=device) + parallel.rank * n_chains
            )

            xs, lus, cids, tids = [], [], [], []
            for t in range(steps_needed):
                cx, clu = one_sweep(cx, clu)
                xs.append(cx.clone())
                lus.append(clu.clone())
                cids.append(chain_range)
                tids.append(torch.full((n_chains,), t, dtype=torch.int64, device=device))
            new_state = MeasureSamplerState(
                configurations=cx.detach().clone(),
                sweeps=(state.sweeps if state is not None else 0) + sweeps_done,
                accepted=accepted_total,
                attempts=attempts_total,
                guide_identity=gid,
            )
            self.diagnostics = {
                "mode": "metropolis",
                "n_samples_local": 0 if _warmup_only_sweeps is not None else n_samples,
                "n_chains": n_chains,
                "acceptance_rate": new_state.acceptance_rate,
                "guide_identity": gid,
                "guide_strength": eps,
                "guide_anchor_mode": "normalized_guide",
                "anchor_status": "found",
                "anchor_witness_from_probe": bool(anchor_probe_attempts > 0),
                "anchor_probe_attempts": anchor_probe_attempts,
                "anchor_probes_evaluated": anchor_probes_evaluated,
                "component_log_scales": comp_scales.tolist(),
                "fixed_component_log_scales": fixed_scales is not None,
            }
            if _warmup_only_sweeps is not None:
                self.diagnostics["sweeps_discarded"] = sweeps_done
                empty_x = torch.empty((0, len(space.dims)), dtype=torch.int64, device=device)
                empty_lm = torch.empty(0, dtype=torch.float64, device=device)
                return MeasureBatch(
                    empty_x, empty_lm, guide_identity=gid, n_draws_local=0
                ), new_state

            all_x = torch.cat(xs, dim=0)[:n_samples]
            all_lu = torch.cat(lus, dim=0)[:n_samples]
            all_cid = torch.cat(cids, dim=0)[:n_samples]
            all_tid = torch.cat(tids, dim=0)[:n_samples]

            return (
                MeasureBatch(
                    configurations=all_x,
                    log_measure=all_lu,
                    chain_ids=all_cid,
                    time_ids=all_tid,
                    guide_identity=gid,
                    n_draws_local=n_samples,
                ),
                new_state,
            )

        return before_collective(_run_chains_gm)

    @torch.no_grad()
    def warmup_measure(
        self,
        space,
        target,
        *,
        n_sweeps: int,
        generator: torch.Generator,
        state: MeasureSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
    ) -> tuple[MeasureSamplerState | None, dict[str, Any]]:
        """Explicitly advance persistent GuidedMixture MCMC chains by ``n_sweeps`` discarded sweeps."""
        n_sweeps = index(n_sweeps)
        if n_sweeps < 0:
            raise ValueError("n_sweeps must be nonnegative")
        components = _extract_components(target)
        all_ar = all(_can_sample_ar(c) for c in components)
        effective_mode = (
            "ar_mixture"
            if (self.mode == "auto" and all_ar and self.fixed_component_log_scales is None)
            else ("metropolis" if self.mode == "auto" else self.mode)
        )
        if n_sweeps == 0 or effective_mode != "metropolis":
            return state, {
                "mode": effective_mode,
                "sweeps_discarded": 0,
                "rng_advanced": False,
            }
        cold_init = state is None or state.configurations.shape != (
            self.n_chains,
            len(space.dims),
        )
        _, new_state = self.sample_measure(
            space,
            target,
            n_samples=self.n_chains,
            generator=generator,
            state=state,
            parallel=parallel,
            chunk_size=chunk_size,
            _warmup_only_sweeps=n_sweeps,
        )
        return new_state, {
            "mode": "metropolis",
            "sweeps_discarded": n_sweeps,
            "initialized_cold_chains": cold_init,
            "acceptance_rate": None if new_state is None else new_state.acceptance_rate,
            "rng_advanced": True,
        }


class _BornRule:
    """Keep local single moves frequent even when doubles dominate the SD pool."""

    def __init__(self):
        self.local = CompositeRule((UniformExcitationRule(), FermionHopRule()))
        self.sector = ConstrainedRule()

    def __call__(self, space, x, *, generator):
        rule = self.local if _has_fermion_layout(space) else self.sector
        return rule(space, x, generator=generator)

    def storage_tensors(self):
        yield from self.local.storage_tensors()


class NESMetropolis:
    """Tuple sampler for Natural Excited States on X = (x_1, ..., x_K) in D^K.

    Modes:
    - ``'guided'`` (default, node-safe): MCMC targeting
      u(X) = |det Phi(X)|^2 exp(-2 s_Omega) + guide_strength * prod_i r(x_i).
    - ``'born'``: pure determinant Born MCMC targeting |det Phi(X)|^2.
    - ``'ar_mh'``: proposes replica rows from the full-support AR mixture
      r_mix(x) = sum_a alpha_a p_a(x) + alpha_g r(x) with exact Metropolis-Hastings
      correction (never mistakes independent per-head AR sampling for NES Born).
    - ``'importance'``: IID product proposal q(X) = prod_i r_mix(x_i) (or prod_i r(x_i))
      with exact log proposal density and ESS/tail diagnostics.

    Cold MCMC chains discard ``n_discard`` sweeps. Persistent chains instead
    discard ``n_rethermalize`` sweeps under the same measure as the retained draws.
    In Born and guided MCMC, a tuple of rules schedules one pass of K
    attempts per rule in order. Each attempt retains the existing guide
    jump probability, so set it to zero to use only the specified rules.
    With ``replica_order="random"`` each chain independently picks a uniformly
    random replica at every attempt, with replacement.
    """

    def __init__(
        self,
        *,
        guide=None,
        guide_strength: float = 1e-3,
        mode: Literal["guided", "born", "ar_mh", "importance"] = "guided",
        rule=None,
        guide_jump_prob: float = 0.25,
        n_chains: int = 64,
        sweep_size: int | None = None,
        n_discard: int = 16,
        n_rethermalize: int = 0,
        anchor_probe_batches: int = 8,
        anchor_probe_size: int | None = None,
        replica_order: Literal["cyclic", "random"] = "cyclic",
    ):
        if mode not in ("guided", "born", "ar_mh", "importance"):
            raise ValueError(
                "NESMetropolis mode must be 'guided', 'born', 'ar_mh', or 'importance'"
            )
        self.guide = guide
        self.guide_strength = float(guide_strength)
        if not isfinite(self.guide_strength) or self.guide_strength < 0:
            raise ValueError("guide_strength must be finite and nonnegative")
        if mode in ("guided", "ar_mh") and self.guide_strength <= 0:
            raise ValueError(
                f"NESMetropolis(mode={mode!r}) requires guide_strength > 0 for full support"
            )
        self.mode = mode
        if replica_order not in ("cyclic", "random"):
            raise ValueError("replica_order must be 'cyclic' or 'random'")
        self.replica_order = replica_order
        if rule is None:
            rule = _BornRule() if mode == "born" else ConstrainedRule()
        self.rule = rule
        self.guide_jump_prob = float(guide_jump_prob)
        if not 0.0 <= self.guide_jump_prob <= 1.0:
            raise ValueError("guide_jump_prob must lie in [0, 1]")
        self.n_chains = index(n_chains)
        self.sweep_size = _sweep_size(self.rule, sweep_size)
        if (
            isinstance(self.rule, tuple)
            and not callable(self.rule)
            and mode in ("ar_mh", "importance")
        ):
            raise ValueError("ordered proposal rules require born or guided mode")
        self.n_discard = index(n_discard)
        self.n_rethermalize = index(n_rethermalize)
        self.anchor_probe_batches = index(anchor_probe_batches)
        self.anchor_probe_size = None if anchor_probe_size is None else index(anchor_probe_size)
        if min(self.n_chains, self.sweep_size) < 1 or self.n_discard < 0:
            raise ValueError("n_chains and sweep_size must be positive and n_discard nonnegative")
        if self.n_rethermalize < 0:
            raise ValueError("n_rethermalize must be nonnegative")
        if self.anchor_probe_batches < 0:
            raise ValueError("anchor_probe_batches must be nonnegative")
        if self.anchor_probe_size is not None and self.anchor_probe_size < 1:
            raise ValueError("anchor_probe_size must be positive when provided")
        self.diagnostics: dict[str, Any] = {}

    @torch.no_grad()
    def initial_state(self, configurations, *, device) -> TupleSamplerState:
        """Copy a validated bank of complete tuples for cold MCMC initialization."""
        if self.mode == "importance":
            raise TypeError("independent importance sampling has no initial chains")
        if len(configurations) not in (1, self.n_chains):
            raise ValueError("expected one tuple or one tuple per local chain")
        return TupleSamplerState(
            configurations.to(device)
            .expand(self.n_chains, -1, -1)
            .clone(memory_format=torch.contiguous_format),
            needs_burn_in=True,
        )

    @torch.no_grad()
    def sample_tuples(
        self,
        space,
        family,
        *,
        n_tuples: int,
        generator: torch.Generator,
        state: TupleSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
        _warmup_only_sweeps: int | None = None,
        _row_graph=None,
    ) -> tuple[TupleBatch, TupleSamplerState | None]:
        """Draw ``n_tuples`` rank-local tuples [B, K, L] with frozen log_measure."""
        if parallel.group is not None and not coordinated():
            with coordination_scope(parallel, generator.device):
                return NESMetropolis.sample_tuples(
                    self,
                    space,
                    family,
                    n_tuples=n_tuples,
                    generator=generator,
                    state=state,
                    parallel=parallel,
                    chunk_size=chunk_size,
                    _warmup_only_sweeps=_warmup_only_sweeps,
                    _row_graph=_row_graph,
                )
        n_tuples = index(n_tuples)
        if n_tuples < 0:
            raise ValueError("n_tuples must be nonnegative")
        k = int(getattr(family, "n_states", 1))
        n_sites = len(space.dims)
        device = generator.device
        guide = _resolve_guide(space, self.guide)
        gid = _guide_identity(guide)

        # Capability checks precede every collective so all ranks (including empty ones) agree.
        components = _extract_components(family)
        all_ar = len(components) == k and all(_can_sample_ar(c) for c in components)
        if self.mode == "ar_mh" and not all_ar:
            raise TypeError(
                "NESMetropolis(mode='ar_mh') requires all K components to support normalized AR sampling"
            )

        if n_tuples == 0:
            if parallel.group is not None:
                # Participate in coordinated local-peak + global scale/anchor + witness probe collectives
                def _empty_nes_col_peak():
                    return torch.full((k,), -torch.inf, dtype=torch.float64, device=device)

                neg_inf_col = before_collective(_empty_nes_col_peak)
                global_col_peak = parallel.max_(neg_inf_col)
                if self.mode in ("guided", "ar_mh"):

                    def _empty_nes_anchors():
                        return torch.tensor(-torch.inf, dtype=torch.float64, device=device)

                    neg_inf_det = before_collective(_empty_nes_anchors)
                    global_det_peak = parallel.max_(neg_inf_det)
                    has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
                        global_col_peak.isfinite().all().item()
                    )
                    if not has_witness:
                        probe_attempts = 0
                        while not has_witness and probe_attempts < self.anchor_probe_batches:
                            probe_attempts += 1
                            cand_col = before_collective(lambda: global_col_peak.clone())
                            global_col_peak = parallel.max_(cand_col)
                            cand_det = before_collective(_empty_nes_anchors)
                            global_det_peak = parallel.max_(cand_det)
                            has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
                                global_col_peak.isfinite().all().item()
                            )
                        if not has_witness:
                            failed_cols = [
                                i
                                for i, bad in enumerate((~global_col_peak.isfinite()).tolist())
                                if bad
                            ]
                            self.diagnostics = {
                                "mode": self.mode,
                                "n_tuples_local": 0,
                                "n_states": k,
                                "anchor_status": "anchor_not_found",
                                "anchor_probe_attempts": probe_attempts,
                                "anchor_probes_evaluated": 0,
                                "failed_columns": failed_cols,
                            }
                            raise NumericalValueError(
                                f"anchor_not_found: NESMetropolis could not find a nonzero determinant "
                                f"witness after {probe_attempts} bounded probe batch(es) "
                                f"(failed_columns={failed_cols}); bounded probe failure does not prove "
                                "global subspace rank deficiency"
                            )
                before_collective(lambda: None)
            empty_x = torch.empty((0, k, n_sites), dtype=torch.int64, device=device)
            empty_lm = torch.empty(0, dtype=torch.float64, device=device)
            self.diagnostics = {
                "mode": self.mode,
                "n_tuples_local": 0,
                "n_states": k,
                "active_chains_local": 0,
                "sweeps_discarded": 0,
                "sweeps_retained": 0,
                "row_proposals_local": 0,
                "row_changes_local": 0,
                "chains_moved_local": 0,
                "chains_changed_local": 0,
                "replica_slots_changed_local": 0,
                "retained_physical_rows_local": 0,
                "acceptance_rate": None,
            }
            return TupleBatch(empty_x, empty_lm, guide_identity=gid, n_draws_local=0), state

        # Helper for AR mixture proposal r_mix(x) = sum_a alpha_a p_a(x) + alpha_g r(x)
        uses_ar_proposal = all_ar and self.mode in ("ar_mh", "importance")
        ar_sampler = (
            AutoregressiveSampler(space, method="iid", chunk_size=chunk_size)
            if uses_ar_proposal
            else None
        )
        ar_log_norms = None
        ar_alpha_log = None
        ar_probs = None

        def prepare_ar_proposal():
            nonlocal ar_log_norms, ar_probs, ar_alpha_log
            if not uses_ar_proposal:
                return
            ar_log_norms = []
            for comp in components:
                raw_c = _ar_component(comp)
                ln = log_born_normalizer(raw_c, space=space, device=device)
                ar_log_norms.append(0.0 if ln is None else float(ln.item()))
            g_alpha = max(self.guide_strength, 1e-3)
            raw_p = torch.tensor([1.0] * k + [g_alpha], dtype=torch.float64, device=device)
            ar_probs = raw_p / raw_p.sum()
            ar_alpha_log = ar_probs.log()

        def sample_row_proposal(n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
            if uses_ar_proposal:
                assert (
                    ar_sampler is not None
                    and ar_probs is not None
                    and ar_alpha_log is not None
                    and ar_log_norms is not None
                )
                cids = torch.multinomial(
                    ar_probs, num_samples=n_rows, replacement=True, generator=generator
                )
                out = torch.empty((n_rows, n_sites), dtype=torch.int64, device=device)
                for idx, comp in enumerate(components):
                    raw_c = _ar_component(comp)
                    mask = cids == idx
                    cnt = int(mask.sum().item())
                    if cnt > 0:
                        sb, _ = ar_sampler.sample(raw_c, n_samples=cnt, generator=generator)
                        out[mask] = sb.configurations
                gmask = cids == k
                gcnt = int(gmask.sum().item())
                if gcnt > 0:
                    xg, _ = guide.sample(gcnt, generator=generator)
                    out[gmask] = xg
                return out, eval_row_proposal_log_prob(out)
            return guide.sample(n_rows, generator=generator)

        def eval_row_proposal_log_prob(rows: torch.Tensor) -> torch.Tensor:
            if uses_ar_proposal:
                assert ar_alpha_log is not None and ar_log_norms is not None
                raw_comps = [_ar_component(c) for c in components]
                la = _eval_log_abs_components(raw_comps, rows, chunk_size)
                ln_t = torch.tensor(ar_log_norms, dtype=torch.float64, device=device)
                lr = guide.log_probability(rows).to(torch.float64)
                terms = [ar_alpha_log[i] + 2.0 * la[:, i] - ln_t[i] for i in range(k)]
                terms.append(ar_alpha_log[k] + lr)
                return torch.logsumexp(torch.stack(terms, dim=1), dim=1)
            return guide.log_probability(rows).to(torch.float64)

        if self.mode == "importance":
            # Balance per-column log scales globally so |det Phi|^2 / q(X) ESS never overflows/underflows
            def _local_imp_col_peak():
                prepare_ar_proposal()
                flat_rows_loc, flat_log_q_loc = sample_row_proposal(n_tuples * k)
                peak, _ = column_log_peaks(
                    family, flat_rows_loc, chunk_size, "in NESMetropolis(importance)"
                )
                return flat_rows_loc, flat_log_q_loc, peak

            flat_rows, flat_log_q, local_col_peak = before_collective(_local_imp_col_peak)
            global_col_peak = parallel.max_(local_col_peak)

            def _finish_importance():
                x_tup = flat_rows.reshape(n_tuples, k, n_sites)
                log_q_tup = flat_log_q.reshape(n_tuples, k).sum(dim=1)
                col_scales = torch.where(
                    global_col_peak.isfinite(), global_col_peak, torch.zeros_like(global_col_peak)
                )
                log_det = _eval_det_log_abs(family, x_tup, col_scales, chunk_size)
                log_iw = 2.0 * log_det - log_q_tup
                finite_iw = torch.isfinite(log_iw)
                if bool(finite_iw.any()):
                    peak_iw = log_iw[finite_iw].max()
                    iw = torch.where(finite_iw, (log_iw - peak_iw).exp(), torch.zeros_like(log_iw))
                    iw_norm = iw / iw.sum().clamp_min(1e-300)
                    ess = float((1.0 / iw_norm.square().sum()).item())
                    max_iw = float(iw_norm.max().item())
                else:
                    ess, max_iw = 0.0, 0.0
                self.diagnostics = {
                    "mode": "importance",
                    "n_tuples_local": n_tuples,
                    "n_states": k,
                    "n_physical_evals_local": n_tuples * k,
                    "acceptance_rate": None,
                    "proposal_is_ar_mixture": bool(all_ar),
                    "importance_ess": ess,
                    "importance_max_weight": max_iw,
                    "guide_identity": gid,
                }
                return TupleBatch(
                    configurations=x_tup,
                    log_measure=log_q_tup,
                    proposal_log_prob=log_q_tup,
                    guide_identity=gid,
                    n_draws_local=n_tuples,
                )

            return before_collective(_finish_importance), None

        # MCMC modes: 'guided', 'born', 'ar_mh'
        n_chains = self.n_chains

        # Freeze per-column log scales and determinant anchor across ranks
        def _local_nes_col_peak():
            prepare_ar_proposal()
            if state is None or state.configurations.shape != (n_chains, k, n_sites):
                init_rows, _ = sample_row_proposal(n_chains * k)
                x_loc = init_rows.reshape(n_chains, k, n_sites)
                burn_loc = self.n_discard
            else:
                x_loc = state.configurations.to(device=device, dtype=torch.int64).clone()
                burn_loc = self.n_discard if state.needs_burn_in else self.n_rethermalize
            peak, logs = column_log_peaks(
                family,
                x_loc.flatten(0, 1),
                chunk_size,
                "in NESMetropolis peak probe",
                reuse=self.mode == "born",
            )
            if self.mode == "born":
                for attempt in range(65):
                    scales = torch.where(peak.isfinite(), peak, torch.zeros_like(peak))
                    dead = ~_eval_det_log_abs(family, x_loc, scales, chunk_size, logs).isfinite()
                    if not bool(dead.any()):
                        break
                    if attempt == 64:
                        raise NumericalValueError(
                            "NESMetropolis(mode='born') could not initialize chains with nonzero determinant"
                        )
                    fresh, _ = sample_row_proposal(n_chains * k)
                    x_loc = torch.where(dead[:, None, None], fresh.reshape_as(x_loc), x_loc)
                    # Retried tuples can introduce much larger values even if all old peaks were finite.
                    peak, logs = column_log_peaks(
                        family,
                        x_loc.flatten(0, 1),
                        chunk_size,
                        "in NESMetropolis Born retry",
                        reuse=True,
                    )
            return x_loc, burn_loc, peak, logs

        x, burn_in, local_col_peak, probe_logs = before_collective(_local_nes_col_peak)
        global_col_peak = parallel.max_(local_col_peak)
        col_scales = torch.where(
            global_col_peak.isfinite(), global_col_peak, torch.zeros_like(global_col_peak)
        )

        def _local_nes_anchor():
            init_det_log = _eval_det_log_abs(family, x, col_scales, chunk_size)
            if bool(torch.isnan(init_det_log).any()) or bool(torch.isposinf(init_det_log).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) log|det Phi| encountered in NESMetropolis anchor probe"
                )
            return init_det_log.max().clone()

        # Bounded witness recovery if initial probe tuples had no finite nonzero determinant
        # (or an all-zero column). Normal finite-witness paths skip this completely with zero
        # extra RNG consumption or collectives.
        anchor_probe_attempts = 0
        anchor_probes_evaluated = 0
        global_det_peak = None
        if self.mode != "born":
            global_det_peak = parallel.max_(before_collective(_local_nes_anchor))
            has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
                global_col_peak.isfinite().all().item()
            )
        else:
            has_witness = True
        if not has_witness:
            probe_n = (
                self.anchor_probe_size if self.anchor_probe_size is not None else max(64, n_chains)
            )
            while not has_witness and anchor_probe_attempts < self.anchor_probe_batches:
                anchor_probe_attempts += 1

                def _local_nes_witness_col_peak():
                    prows, _ = guide.sample(probe_n * k, generator=generator)
                    pcol, _ = column_log_peaks(
                        family, prows, chunk_size, "in NESMetropolis anchor witness probe"
                    )
                    return (
                        prows.reshape(probe_n, k, n_sites),
                        torch.maximum(global_col_peak, pcol).clone(),
                    )

                probe_x, cand_col_peak = before_collective(_local_nes_witness_col_peak)
                global_col_peak = parallel.max_(cand_col_peak)
                col_scales = torch.where(
                    global_col_peak.isfinite(), global_col_peak, torch.zeros_like(global_col_peak)
                )

                def _local_nes_witness_det_peak():
                    if not bool(global_col_peak.isfinite().all().item()):
                        return torch.tensor(-torch.inf, dtype=torch.float64, device=device)
                    pdet = _eval_det_log_abs(family, probe_x, col_scales, chunk_size)
                    if bool(torch.isnan(pdet).any()) or bool(torch.isposinf(pdet).any()):
                        raise NumericalValueError(
                            "nonfinite (NaN or +inf) log|det Phi| encountered in NESMetropolis witness probe"
                        )
                    fdet = torch.where(
                        torch.isfinite(pdet), pdet, torch.full_like(pdet, -torch.inf)
                    )
                    return fdet.max().clone()

                local_pdet = before_collective(_local_nes_witness_det_peak)
                global_det_peak = parallel.max_(local_pdet)
                anchor_probes_evaluated += probe_n
                has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
                    global_col_peak.isfinite().all().item()
                )

            if not has_witness:
                failed_cols = [
                    i for i, bad in enumerate((~global_col_peak.isfinite()).tolist()) if bad
                ]
                self.diagnostics = {
                    "mode": self.mode,
                    "n_tuples_local": n_tuples,
                    "n_states": k,
                    "n_chains": n_chains,
                    "guide_identity": gid,
                    "guide_strength": self.guide_strength,
                    "guide_anchor_mode": "normalized_guide",
                    "anchor_status": "anchor_not_found",
                    "anchor_probe_attempts": anchor_probe_attempts,
                    "anchor_probes_evaluated": anchor_probes_evaluated,
                    "failed_columns": failed_cols,
                }
                raise NumericalValueError(
                    f"anchor_not_found: NESMetropolis could not find a nonzero determinant witness "
                    f"after {anchor_probe_attempts} bounded probe batch(es) ({anchor_probes_evaluated} "
                    f"local probe tuples, failed_columns={failed_cols}); bounded probe failure does "
                    "not prove global subspace rank deficiency"
                )
        det_anchor = global_det_peak
        col_scale_sum = col_scales.sum()

        eps = self.guide_strength if self.mode != "born" else 0.0
        log_eps = log(eps) if eps > 0.0 else -float("inf")

        def log_u_from_det(dlog: torch.Tensor, lr_sum: torch.Tensor) -> torch.Tensor:
            log_det_sq = 2.0 * (dlog + col_scale_sum)
            if eps <= 0.0:
                return log_det_sq
            # r(X) = prod_i r(x_i) is already normalized (sum_X r(X) = 1), and Z_Omega >= K! |det_anchor|^2,
            # so using eps * |det_anchor|^2 * r(X) directly guarantees guide mass pi_g <= eps / (K! + eps)
            # without exploding by D^K on carried/peaked chains while preserving strict full support everywhere.
            assert det_anchor is not None
            log_guide_term = log_eps + 2.0 * (det_anchor + col_scale_sum) + lr_sum
            return torch.logaddexp(log_det_sq, log_guide_term)

        accepted_total = 0
        attempts_total = 0
        sweeps_done = 0
        rebalanced_total = 0
        changes = torch.zeros(n_chains, dtype=torch.int64, device=device)
        random_replica = self.replica_order == "random" and k > 1
        walker_ids = torch.arange(n_chains, device=device) if random_replica else slice(None)

        track_guide = self.mode != "born" or self.guide_jump_prob > 0.0

        def one_sweep(
            cur_x: torch.Tensor,
            cur_lu: torch.Tensor,
            phi_state: torch.Tensor,
            lr_rows: torch.Tensor,
            row_scales: torch.Tensor | None,
            *,
            capture=None,
        ):
            nonlocal accepted_total, attempts_total, sweeps_done, rebalanced_total
            # The graph captures one random-replica proposal. Bind all mutable
            # inputs to its staging buffers, including the shared column gauges.
            scales, moves, walkers = col_scales, changes, walker_ids
            tally = None
            if capture is not None:
                scales, tally = capture
                moves = tally[1]
                walkers = torch.arange(n_chains, device=device)
            for rule in _sweep_rules(self.rule, self.sweep_size):
                for replica in range(k):
                    selected = (
                        torch.randint(k, (n_chains,), device=device, generator=generator)
                        if random_replica
                        else replica
                    )
                    rows = (walkers, selected)
                    cur_row = cur_x[rows]
                    if self.mode == "ar_mh":
                        prop_row, prop_lq = sample_row_proposal(n_chains)
                        cur_lq = eval_row_proposal_log_prob(cur_row)
                        prop_row_lr = guide.log_probability(prop_row).to(torch.float64)
                        corr = cur_lq - prop_lq
                        legal = torch.ones(n_chains, dtype=torch.bool, device=device)
                    else:
                        # Preserve the proposal stream even when guide jumps are disabled.
                        u_jump = torch.rand(
                            1, dtype=torch.float64, device=device, generator=generator
                        )
                        if self.guide_jump_prob and u_jump.item() < self.guide_jump_prob:
                            prop_row, prop_row_lr = guide.sample(n_chains, generator=generator)
                            prop_row_lr = prop_row_lr.to(torch.float64)
                            corr = lr_rows[rows] - prop_row_lr
                            legal = torch.ones(n_chains, dtype=torch.bool, device=device)
                        else:
                            prop_raw, corr = _propose_row(
                                rule,
                                space,
                                cur_row,
                                cur_x if self.mode == "born" else None,
                                generator=generator,
                            )
                            _check_move(cur_row, prop_raw, corr)
                            legal = space.contains(prop_raw)
                            prop_row = torch.where(legal[:, None], prop_raw, cur_row)
                            prop_row_lr = (
                                guide.log_probability(prop_row).to(torch.float64)
                                if track_guide
                                else None
                            )
                    # Evaluate ONLY the single proposed replica row [n_chains, K]
                    new_phi_row = (
                        _eval_family_rows_scaled(family, prop_row, scales, chunk_size)
                        if replay_rows is None
                        else replay_rows(prop_row)
                    ).to(phi_state.dtype)
                    if tally is not None and use_triton_born_step(cur_x):
                        from nqs_torch._kernels.triton.sampler.metropolis import (
                            advance_born,
                            prepare_born,
                        )

                        prop_phi, row_peak, prop_det_log = prepare_born(
                            phi_state, new_phi_row, selected
                        )
                        prop_lu = 2.0 * (prop_det_log + scales.sum())
                        u = torch.rand(
                            n_chains, dtype=torch.float64, device=device, generator=generator
                        )
                        # Only graph-owned inputs can be updated in place and discarded on retry.
                        advance_born(
                            cur_x,
                            cur_lu,
                            phi_state,
                            selected,
                            prop_row,
                            prop_lu,
                            prop_phi,
                            prop_det_log,
                            row_peak,
                            legal,
                            corr,
                            u,
                            tally,
                        )
                        return cur_x, cur_lu, phi_state, lr_rows, row_scales
                    row_peak = new_phi_row.abs().amax(dim=1)
                    row_finite = row_peak.isfinite()
                    prop_phi = phi_state.clone()
                    prop_phi[rows] = torch.where(row_finite[:, None], new_phi_row, 0)
                    prop_scales = None
                    if row_scales is not None:
                        prop_scales = row_scales.clone()
                        prop_scales[rows] = 0
                    prop_lr_sum = (
                        lr_rows.sum(dim=1) - lr_rows[rows] + prop_row_lr
                        if prop_row_lr is not None
                        else cur_lu
                    )
                    prop_det_log = _det_log_abs_from_phi(
                        prop_phi, None, family, None, scales, chunk_size
                    )
                    prop_lu = (
                        log_u_from_det(prop_det_log, prop_lr_sum)
                        if capture is None
                        else 2.0 * (prop_det_log + scales.sum())
                    )
                    u = torch.rand(
                        n_chains, dtype=torch.float64, device=device, generator=generator
                    )
                    log_u_rand = u.clamp_min(1e-300).log()

                    def acceptance(log_measure):
                        log_acc = log_measure - cur_lu
                        if corr is not None:
                            log_acc = log_acc + corr.to(torch.float64)
                        return legal & log_measure.isfinite() & (log_u_rand < log_acc)

                    accept = acceptance(prop_lu)
                    lost_entry = prop_det_log.isneginf() & prop_phi.eq(0).flatten(1).any(dim=1)
                    row_retry = ~row_finite | row_peak.eq(0) | prop_lu.isnan() | prop_lu.isposinf()
                    new_range_risk = row_retry | lost_entry
                    retry = new_range_risk
                    if prop_scales is not None:
                        carried_scale = prop_scales.ne(0).any(dim=1)
                        row_retry |= carried_scale
                        retry = retry | carried_scale
                    retry = legal & retry
                    if tally is None:
                        accepted = int(
                            torch.where(retry, n_chains + 1, accept.to(torch.int64)).sum().item()
                        )
                    else:
                        tally[0].add_(accept)
                        tally[2].add_(retry)
                        accepted = 0
                    if accepted > n_chains:
                        # A lost column can require recovering an unchanged row.
                        indices = retry.nonzero().flatten()
                        retry_x = cur_x[indices]
                        retry_rows = (
                            (torch.arange(len(indices), device=device), selected[indices])
                            if isinstance(selected, torch.Tensor)
                            else (slice(None), selected)
                        )
                        retry_x[retry_rows] = prop_row[indices]
                        recover = row_retry[indices] | ~repeated_rows(retry_x)
                        indices, retry_x = indices[recover], retry_x[recover]
                        if len(indices):
                            retry_phi, offsets = _eval_tuple_phi(
                                family, retry_x, col_scales, chunk_size
                            )
                            prop_phi[indices] = retry_phi.to(prop_phi.dtype)
                            if prop_scales is None and offsets is not None:
                                prop_scales = phi_state.real.new_zeros(phi_state.shape[:2])
                            if prop_scales is not None:
                                prop_scales[indices] = 0 if offsets is None else offsets
                            retry_det_log = _det_log_abs_from_phi(
                                retry_phi, offsets, family, retry_x, col_scales, chunk_size
                            )
                            retry_lu = log_u_from_det(retry_det_log, prop_lr_sum[indices])
                            if bool((retry_lu.isnan() | retry_lu.isposinf()).any()):
                                raise NumericalValueError(
                                    "NESMetropolis proposal has nonfinite log measure"
                                )
                            prop_lu[indices] = retry_lu
                        accept = acceptance(prop_lu)
                        accepted, newly_rebalanced = torch.stack(
                            (accept.sum(), new_range_risk[indices].sum())
                        ).tolist()
                        rebalanced_total += newly_rebalanced
                    if accepted or capture is not None:
                        # Null excitations can be accepted with probability one.
                        # Count real moves without synchronizing after each proposal.
                        moves.add_(accept & (prop_row != cur_row).any(dim=1))
                        cur_x = cur_x.clone()
                        cur_x[rows] = torch.where(accept[:, None], prop_row, cur_row)
                        phi_state = torch.where(accept[:, None, None], prop_phi, phi_state)
                        if prop_row_lr is not None:
                            lr_rows = lr_rows.clone()
                            lr_rows[rows] = torch.where(accept, prop_row_lr, lr_rows[rows])
                        cur_lu = torch.where(accept, prop_lu, cur_lu)
                        if prop_scales is not None:
                            merged = (
                                prop_scales.masked_fill(~accept[:, None], 0)
                                if row_scales is None
                                else torch.where(accept[:, None], prop_scales, row_scales)
                            )
                            row_scales = merged if bool(merged.ne(0).any()) else None
                    if capture is not None:
                        return cur_x, cur_lu, phi_state, lr_rows, row_scales
                    accepted_total += accepted
                    attempts_total += n_chains
            sweeps_done += 1
            return cur_x, cur_lu, phi_state, lr_rows, row_scales

        if _warmup_only_sweeps is not None:
            burn_in = _warmup_only_sweeps
        steps_needed = (
            0 if _warmup_only_sweeps is not None else (n_tuples + n_chains - 1) // n_chains
        )

        replay_rows = None

        def _run_chains_nes():
            nonlocal replay_rows, accepted_total, attempts_total, changes, sweeps_done
            # All rank-local MCMC sweeps finish before one rendezvous; callers then communicate.
            # Cache each replica row so a proposal evaluates only the changed row.
            cx = x
            rows = cx.flatten(0, 1)
            cphi, row_scales = _eval_tuple_phi(family, cx, col_scales, chunk_size, probe_logs)
            clr = guide.log_probability(rows).to(torch.float64).reshape(n_chains, k)
            if bool(torch.isnan(clr).any()) or bool(torch.isposinf(clr).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) guide log-probability encountered in NESMetropolis"
                )
            dlog = _det_log_abs_from_phi(cphi, row_scales, family, cx, col_scales, chunk_size)
            clu = log_u_from_det(dlog, clr.sum(dim=1))
            if self.mode == "born" and not bool(torch.isfinite(clu).all()):
                raise NumericalValueError("NESMetropolis Born chains are nodal at the shared scale")
            trajectory = None
            if (
                _row_graph is not None
                and steps_needed == 1
                and random_replica
                and not track_guide
                and row_scales is None
                and self.sweep_size == 1
            ):
                trajectory = _row_graph.born_steps(
                    family,
                    space,
                    self.rule,
                    generator,
                    cx,
                    clu,
                    cphi,
                    col_scales,
                    chunk_size,
                    one_sweep,
                    (burn_in + 1) * k,
                )
            if trajectory is not None:
                cx, clu, accepted_total, changes = trajectory
                sweeps_done = burn_in + 1
                attempts_total = sweeps_done * k * n_chains
            elif _row_graph is not None:
                replay_rows = _row_graph.bind(
                    family, cx[:, 0], col_scales, chunk_size, _eval_family_rows_scaled
                )
            for _ in range(burn_in if trajectory is None else 0):
                cx, clu, cphi, clr, row_scales = one_sweep(cx, clu, cphi, clr, row_scales)
            chain_range = (
                torch.arange(n_chains, dtype=torch.int64, device=device) + parallel.rank * n_chains
            )

            xs, lus, cids, tids = [], [], [], []
            for t in range(steps_needed):
                if trajectory is None:
                    cx, clu, cphi, clr, row_scales = one_sweep(cx, clu, cphi, clr, row_scales)
                xs.append(cx.clone())
                lus.append(clu.clone())
                cids.append(chain_range)
                tids.append(torch.full((n_chains,), t, dtype=torch.int64, device=device))
            anchor_mode = "born_unweighted" if self.mode == "born" else "normalized_guide"
            anchor_status = "not_applicable" if self.mode == "born" else "found"

            new_state = TupleSamplerState(
                configurations=cx.detach().clone(),
                sweeps=(state.sweeps if state is not None else 0) + sweeps_done,
                accepted=accepted_total,
                attempts=attempts_total,
                guide_identity=gid,
            )
            # A chain can make several accepted moves and end where it started.
            # Compare ordered slots after initialization, including any node retries.
            changed = (cx != x).any(dim=-1)
            moved, active, net_chains, net_slots = torch.stack(
                (changes.sum(), changes.count_nonzero(), changed.any(dim=1).sum(), changed.sum())
            ).tolist()
            self.diagnostics = {
                "mode": self.mode,
                "n_tuples_local": 0 if _warmup_only_sweeps is not None else n_tuples,
                "replica_order": self.replica_order,
                "n_states": k,
                "n_chains": n_chains,
                "active_chains_local": n_chains,
                "sweeps_discarded": burn_in,
                "sweeps_retained": steps_needed,
                "row_proposals_local": attempts_total,
                "trajectory_graph": trajectory is not None,
                "row_changes_local": moved,
                "chains_moved_local": active,
                "chains_changed_local": net_chains,
                "replica_slots_changed_local": net_slots,
                "retained_physical_rows_local": 0 if not steps_needed else n_tuples * k,
                "acceptance_rate": new_state.acceptance_rate,
                "guide_identity": gid,
                "guide_strength": eps,
                "guide_anchor_mode": anchor_mode,
                "anchor_status": anchor_status,
                "rebalanced_proposals": rebalanced_total,
                "anchor_witness_from_probe": bool(anchor_probe_attempts > 0),
                "anchor_probe_attempts": anchor_probe_attempts,
                "anchor_probes_evaluated": anchor_probes_evaluated,
                "det_anchor": None if det_anchor is None else float(det_anchor.item()),
                "col_scales": col_scales.detach().cpu().tolist(),
                "col_scale_sum": float(col_scale_sum.item()),
            }
            if _warmup_only_sweeps is not None:
                empty_x = torch.empty((0, k, n_sites), dtype=torch.int64, device=device)
                empty_lm = torch.empty(0, dtype=torch.float64, device=device)
                return TupleBatch(empty_x, empty_lm, guide_identity=gid, n_draws_local=0), new_state

            self.diagnostics["n_physical_evals_local"] = n_tuples * k
            all_x = torch.cat(xs, dim=0)[:n_tuples]
            all_lu = torch.cat(lus, dim=0)[:n_tuples]
            all_cid = torch.cat(cids, dim=0)[:n_tuples]
            all_tid = torch.cat(tids, dim=0)[:n_tuples]

            return (
                TupleBatch(
                    configurations=all_x,
                    log_measure=all_lu,
                    chain_ids=all_cid,
                    time_ids=all_tid,
                    guide_identity=gid,
                    n_draws_local=n_tuples,
                ),
                new_state,
            )

        return before_collective(_run_chains_nes)

    @torch.no_grad()
    def warmup_tuples(
        self,
        space,
        family,
        *,
        n_sweeps: int,
        generator: torch.Generator,
        state: TupleSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
    ) -> tuple[TupleSamplerState | None, dict[str, Any]]:
        """Explicitly advance persistent NESMetropolis chains by ``n_sweeps`` discarded sweeps."""
        n_sweeps = index(n_sweeps)
        if n_sweeps < 0:
            raise ValueError("n_sweeps must be nonnegative")
        if n_sweeps == 0 or self.mode == "importance":
            return state, {
                "mode": self.mode,
                "sweeps_discarded": 0,
                "rng_advanced": False,
            }
        k = int(getattr(family, "n_states", 1))
        cold_init = (
            state is None
            or state.needs_burn_in
            or state.configurations.shape
            != (
                self.n_chains,
                k,
                len(space.dims),
            )
        )
        _, new_state = self.sample_tuples(
            space,
            family,
            n_tuples=self.n_chains,
            generator=generator,
            state=state,
            parallel=parallel,
            chunk_size=chunk_size,
            _warmup_only_sweeps=n_sweeps,
        )
        return new_state, {
            "mode": self.mode,
            "sweeps_discarded": n_sweeps,
            "initialized_cold_chains": cold_init,
            "acceptance_rate": None if new_state is None else new_state.acceptance_rate,
            "rng_advanced": True,
        }
