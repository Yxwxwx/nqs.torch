"""Exact, physical-mixture and determinant-tuple sampling policies."""

from __future__ import annotations

from contextlib import nullcontext
from math import isfinite
from operator import index
from typing import Any, Literal, Protocol

import torch

from nqs_torch._precision.failure import (
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import _can_sample_ar
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import bounded_dimension

from ._batches import MeasureBatch, MeasureSamplerState, TupleBatch, TupleSamplerState
from ._measure_chains import sample_measure
from ._mixture import (
    _extract_components,
    _mixture_density,
    _resolve_guide,
)
from ._tuple_chains import sample_tuples
from .rules import (
    CompositeRule,
    ConstrainedRule,
    FermionHopRule,
    MetropolisRule,
    UniformExcitationRule,
    _has_fermion_layout,
    _sweep_size,
)


class _Guide(Protocol):
    def sample(
        self, n: int, /, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]: ...
    def log_probability(self, x: torch.Tensor, /) -> torch.Tensor: ...


type _Components = torch.nn.Module | list[torch.nn.Module] | tuple[torch.nn.Module, ...]
type _Rule = MetropolisRule | tuple[MetropolisRule, ...]
type _MixtureMode = Literal["auto", "metropolis", "ar_mixture", "importance"]
type _TupleMode = Literal["guided", "born", "ar_mh", "importance"]


def _scope(parallel, device):
    return (
        coordination_scope(parallel, device)
        if parallel.group is not None and not coordinated()
        else nullcontext()
    )


class ExactSum:
    """Deterministic physical Hilbert-space enumeration (D states, never D^K tuples)."""

    is_exact_sum = True

    def __init__(self, *, max_states: int = 100_000, memory_budget_bytes: int = 1 << 30):
        self.max_states: int = index(max_states)
        self.memory_budget_bytes: int = index(memory_budget_bytes)
        if self.max_states < 1 or self.memory_budget_bytes < 1:
            raise ValueError("max_states and memory_budget_bytes must be positive")
        self._cache: tuple[object, torch.device, int, int, torch.Tensor] | None = None

    def configurations(
        self, space: Space, *, device: torch.device, parallel: SampleParallel = SampleParallel()
    ) -> torch.Tensor:
        """Enumerate this rank’s contiguous slice of the sector in index order."""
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
            and self._cache[0] is space
            and self._cache[1] == device
            and self._cache[2] == offset
            and self._cache[3] == count
        ):
            return self._cache[4]
        x = space.index.unrank(torch.arange(offset, offset + count, device=device))
        self._cache = (space, device, offset, count, x)
        return x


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
        guide: _Guide | None = None,
        guide_strength: float = 1e-3,
        component_weights: tuple[float, ...] | list[float] | None = None,
        fixed_component_log_scales: tuple[float, ...] | list[float] | None = None,
        mode: _MixtureMode = "auto",
        rule: MetropolisRule | None = None,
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
        self.guide: _Guide | None = guide
        self.guide_strength: float = float(guide_strength)
        if not isfinite(self.guide_strength) or self.guide_strength < 0:
            raise ValueError("guide_strength must be finite and nonnegative")
        self.component_weights: tuple[float, ...] | None = (
            None if component_weights is None else tuple(float(w) for w in component_weights)
        )
        if self.component_weights is not None and any(
            not isfinite(w) or w <= 0 for w in self.component_weights
        ):
            raise ValueError("component_weights must be finite and strictly positive")
        self.fixed_component_log_scales: tuple[float, ...] | None = (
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
        self.mode: _MixtureMode = mode
        self.rule: MetropolisRule = ConstrainedRule() if rule is None else rule
        self.guide_jump_prob: float = float(guide_jump_prob)
        if not 0.0 <= self.guide_jump_prob <= 1.0:
            raise ValueError("guide_jump_prob must lie in [0, 1]")
        self.n_chains: int = index(n_chains)
        self.sweep_size: int = index(sweep_size)
        self.n_discard: int = index(n_discard)
        self.anchor_probe_batches: int = index(anchor_probe_batches)
        self.anchor_probe_size: int | None = (
            None if anchor_probe_size is None else index(anchor_probe_size)
        )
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
        self, space: Space, target: _Components, x: torch.Tensor, *, chunk_size: int = 4096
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
        space: Space,
        target: _Components,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: MeasureSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
        _warmup_only_sweeps: int | None = None,
    ) -> tuple[MeasureBatch, MeasureSamplerState | None]:
        """Draw ``n_samples`` rank-local configurations with frozen log_measure."""

        with _scope(parallel, generator.device):
            return sample_measure(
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

    @torch.no_grad()
    def warmup_measure(
        self,
        space: Space,
        target: _Components,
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
        guide: _Guide | None = None,
        guide_strength: float = 1e-3,
        mode: _TupleMode = "guided",
        rule: _Rule | None = None,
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
        self.guide: _Guide | None = guide
        self.guide_strength: float = float(guide_strength)
        if not isfinite(self.guide_strength) or self.guide_strength < 0:
            raise ValueError("guide_strength must be finite and nonnegative")
        if mode in ("guided", "ar_mh") and self.guide_strength <= 0:
            raise ValueError(
                f"NESMetropolis(mode={mode!r}) requires guide_strength > 0 for full support"
            )
        self.mode: _TupleMode = mode
        if replica_order not in ("cyclic", "random"):
            raise ValueError("replica_order must be 'cyclic' or 'random'")
        self.replica_order: Literal["cyclic", "random"] = replica_order
        if rule is None:
            rule = _BornRule() if mode == "born" else ConstrainedRule()
        self.rule: _Rule = rule
        self.guide_jump_prob: float = float(guide_jump_prob)
        if not 0.0 <= self.guide_jump_prob <= 1.0:
            raise ValueError("guide_jump_prob must lie in [0, 1]")
        self.n_chains: int = index(n_chains)
        self.sweep_size: int = _sweep_size(self.rule, sweep_size)
        if (
            isinstance(self.rule, tuple)
            and not callable(self.rule)
            and mode in ("ar_mh", "importance")
        ):
            raise ValueError("ordered proposal rules require born or guided mode")
        self.n_discard: int = index(n_discard)
        self.n_rethermalize: int = index(n_rethermalize)
        self.anchor_probe_batches: int = index(anchor_probe_batches)
        self.anchor_probe_size: int | None = (
            None if anchor_probe_size is None else index(anchor_probe_size)
        )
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
    def initial_state(
        self, configurations: torch.Tensor, *, device: torch.device | str
    ) -> TupleSamplerState:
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
        space: Space,
        family: torch.nn.Module,
        *,
        n_tuples: int,
        generator: torch.Generator,
        state: TupleSamplerState | None = None,
        parallel: SampleParallel = SampleParallel(),
        chunk_size: int = 4096,
        _warmup_only_sweeps: int | None = None,
        _row_graph: object | None = None,
    ) -> tuple[TupleBatch, TupleSamplerState | None]:
        """Draw ``n_tuples`` rank-local tuples [B, K, L] with frozen log_measure."""

        with _scope(parallel, generator.device):
            return sample_tuples(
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

    @torch.no_grad()
    def warmup_tuples(
        self,
        space: Space,
        family: torch.nn.Module,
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
