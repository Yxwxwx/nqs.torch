"""Multi-state variational context with explicit sampling policy, memory planning, and freezing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import replace
from operator import index
from typing import TYPE_CHECKING, Any, Literal

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch._precision.policy import PrecisionPolicy
from nqs_torch._precision.runtime import PrecisionExecution, PrecisionReport
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space
from nqs_torch.local_energy._action import ActionMethod
from nqs_torch.memory import (
    MemoryPolicy,
    _device_policy,
    _model_tensors,
    _proposal_tensors,
    _resource_limit,
    _storage_bytes,
    _training_storage,
)
from nqs_torch.models.multistate import (
    FrozenState,
    SharedBackboneStates,
    StateCollection,
    as_multistate,
)
from nqs_torch.sampler import (
    MeasureBatch,
    MeasureSamplerState,
    NESMetropolis,
    PositivePairMetropolis,
    QuaternionicMeasure,
    TupleBatch,
    TupleSamplerState,
)
from nqs_torch.sampler._batches import _Components, _Enumeration, _MeasureSampler, _TupleSampler

from ._chains import initialize_chains
from ._multistate_memory import action_layout, batch_layout, tangent_workspace

if TYPE_CHECKING:
    from nqs_torch.objective import ExcitedObjective

type _Sampling = _Enumeration | _MeasureSampler | _TupleSampler


class MultiState:
    """Variational multi-state container owning sampling policy, RNG streams, and memory plan.

    Works uniformly for ordinary ``nn.Module``, ``NNBF``/``SpinAdaptedNNBF``, ``Transformer``,
    and ``TensorNetworkWavefunction``/``ProductWavefunction`` without branching on model type.
    """

    def __init__(
        self,
        space: Space,
        *,
        model: nn.Module | Sequence[nn.Module],
        sampling: _Sampling,
        n_samples: int = 1024,
        chunk_size: int | Literal["auto"] = "auto",
        seed: int = 0,
        parallel: SampleParallel = SampleParallel(),
        device: torch.device | str | None = None,
        memory: MemoryPolicy | Literal["auto"] | None = "auto",
        value_dtype: torch.dtype | None = None,
        action_method: ActionMethod = "exact",
        action_threshold: float = 0.0,
        action_draws: int = 100,
        execution: str = "auto",
    ) -> None:
        self.space: Space = space
        self.model: StateCollection | SharedBackboneStates = as_multistate(model)
        self.sampling: _Sampling = sampling
        self.parallel = parallel
        resolved_device = model_device(self.model, device)
        self.memory: MemoryPolicy | None = _device_policy(memory, resolved_device)
        self.requested_chunk_size: int | Literal["auto"] = chunk_size
        self.chunk_size: int = _resource_limit(
            chunk_size,
            1024,
            name="chunk_size",
            memory=self.memory or MemoryPolicy(2 << 30),
        )
        self.n_samples: int = index(n_samples)
        if self.n_samples < 1:
            raise ValueError("n_samples must be positive")
        if action_method not in ("exact", "semistochastic", "systematic", "direct"):
            raise ValueError(
                "action_method must be 'exact', 'semistochastic', 'systematic' or 'direct'"
            )
        self.action_method: ActionMethod = action_method
        self.action_threshold: float = float(action_threshold)
        self.action_draws: int = index(action_draws)
        self.execution = execution

        self.device: torch.device = resolved_device
        if value_dtype not in (None, torch.float32):
            raise ValueError("value_dtype must be None or torch.float32")
        self._values = (
            None
            if value_dtype is None
            else PrecisionExecution(
                self.model,
                self.device,
                PrecisionPolicy(
                    forward_dtype=value_dtype, derivative_dtype="reference", on_unsupported="error"
                ),
            )
        )
        if parallel.group is not None:
            regions = None if self._values is None else self._values.report()["effective"]
            paired = getattr(sampling, "mode", None) in ("quaternionic", "positive_pairs")
            measure = getattr(sampling, "checkpoint_config", dict)() if paired else None
            settings = (
                regions,
                paired,
                measure,
                self.n_states,
                getattr(sampling, "n_rethermalize", None) if paired else None,
            )
            self._check_parallel_settings(
                settings,
                "all ranks must agree on value precision, state count and quaternionic measure",
            )
        self.seed: int = index(seed)
        seed_rank = (self.seed + 2 * parallel.rank) % (1 << 64)
        self.sampler_rng: torch.Generator = torch.Generator(device=resolved_device).manual_seed(
            seed_rank
        )
        self.estimator_rng: torch.Generator = torch.Generator(device=resolved_device).manual_seed(
            (seed_rank + 1) % (1 << 64)
        )
        self.sampler_state: MeasureSamplerState | TupleSamplerState | None = None
        self._memory_plan: dict[str, Any] | None = None
        self._row_graph = None
        self._fixed_measure_batch: MeasureBatch | None = None
        self._fixed_tuple_batch: TupleBatch | None = None

    def _check_parallel_settings(self, settings: object, message: str) -> None:
        mismatch = settings != self.parallel.broadcast_object(settings)
        if self.parallel.max_(torch.tensor(int(mismatch), device=self.device)):
            raise ValueError(message)

    @property
    def n_states(self) -> int:
        return self.model.n_states

    @property
    def _neighbor_chunk_size(self) -> int | None:
        plan = self._memory_plan
        if plan is not None and plan["chunk_size"] == self.chunk_size:
            return plan.get("neighbor_chunk_size")
        return None

    @property
    def _neighbor_workspace(self) -> int | None:
        plan = self._memory_plan
        return None if plan is None else plan["neighbor_workspace_bytes"]

    @property
    def _neighbor_extra_bytes(self) -> int:
        plan = self._memory_plan
        if plan is None or plan["chunk_size"] != self.chunk_size:
            return 0
        return plan.get("neighbor_extra_bytes", 0)

    @property
    def _factor_workspace(self) -> int:
        plan = self._memory_plan
        if plan is None or plan["chunk_size"] != self.chunk_size:
            return 0
        return plan.get("factor_workspace_bytes", 0)

    def freeze(
        self,
        index: int = 0,
        *,
        source_metadata: Mapping[str, object] | None = None,
        log_scale_offset: float = 0.0,
    ) -> FrozenState:
        """Return an immutable, storage-disjoint deep snapshot of candidate state ``index``."""
        meta = dict(source_metadata or {})
        meta.setdefault("seed", self.seed)
        meta.setdefault("n_states_parent", self.n_states)
        return self.model.clone_frozen(
            index, source_metadata=meta, log_scale_offset=log_scale_offset
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def initialize_chains(
        self, configurations: Tensor | ArrayLike, *, weights: Tensor | ArrayLike | None = None
    ) -> None:
        """Start NES chains from complete tuples [K,L] or [N,K,L].

        Without weights provide one tuple or one per local chain. Optional
        probabilities select entire tuples, never individual replica rows.
        """
        initialize_chains(self, self.sampling, configurations, weights, states=self.n_states)

    def value_scope(self) -> AbstractContextManager[None]:
        """Apply the same dense precision to sampling and operator values."""
        return nullcontext() if self._values is None else self._values.scope("value")

    def precision_report(self) -> PrecisionReport | None:
        """Resolved value regions. None preserves native model arithmetic."""
        return None if self._values is None else self._values.report()

    def _invalidate_values(self):
        if self._values is not None:
            self._values.invalidate()

    def reset(self, *, chains: bool = False) -> None:
        """Clear transient plans and optionally reset persistent MCMC chains."""
        self._invalidate_values()
        if chains:
            self.sampler_state = None
        self._fixed_measure_batch = None
        self._fixed_tuple_batch = None
        self._memory_plan = None

    def warmup_chains(
        self, n_sweeps: int, *, target: _Components | None = None, seed: int | None = None
    ) -> dict[str, Any]:
        """Explicitly warm up persistent MCMC chains by ``n_sweeps`` discarded sweeps.

        ``sampling.n_discard`` controls cold initialization. Call this method to
        advance existing walkers under the current sampling measure with the model
        held fixed. An explicit seed uses a temporary rank-local stream, leaving
        both training generators untouched. Otherwise the sampler RNG advances
        as usual. The returned diagnostics describe the stream used for warmup.
        """
        n_sweeps = index(n_sweeps)
        if n_sweeps < 0:
            raise ValueError("n_sweeps must be nonnegative")
        if n_sweeps == 0 or getattr(self.sampling, "is_exact_sum", False):
            return {
                "mode": "exact"
                if getattr(self.sampling, "is_exact_sum", False)
                else getattr(self.sampling, "mode", "unknown"),
                "sweeps_discarded": 0,
                "rng_advanced": False,
            }
        with coordination_scope(self.parallel, self.device), self.value_scope():
            generator = self.sampler_rng
            if seed is not None:
                generator = before_collective(
                    lambda: torch.Generator(device=self.device).manual_seed(
                        (index(seed) + 2 * self.parallel.rank) % (1 << 64)
                    )
                )
            warmup_tuples: Callable[..., tuple[TupleSamplerState | None, dict[str, Any]]] | None = (
                getattr(self.sampling, "warmup_tuples", None)
            )
            if callable(warmup_tuples):
                st = (
                    self.sampler_state
                    if isinstance(self.sampler_state, TupleSamplerState)
                    else None
                )
                # A seeded warmup moves walkers without advancing the training fit or pilot.
                saved = None
                tag = getattr(self.sampling, "_extra_seed_tag", 0) if seed is not None else 0
                if tag:

                    def initial(rng):
                        return (
                            torch.Generator(device=self.device)
                            .manual_seed(rng.initial_seed() ^ tag)
                            .get_state()
                        )

                    if st is not None and st.extra_rng is not None:
                        saved = st.extra_rng
                        st = replace(st, extra_rng=initial(generator))
                    else:
                        saved = initial(self.sampler_rng)
                new_st, info = warmup_tuples(
                    self.space,
                    self.model,
                    n_sweeps=n_sweeps,
                    generator=generator,
                    state=st,
                    parallel=self.parallel,
                    chunk_size=self.chunk_size,
                )
                if saved is not None and new_st is not None:
                    new_st = replace(new_st, extra_rng=saved)
                self.sampler_state = new_st
                return info
            warmup_measure: (
                Callable[..., tuple[MeasureSamplerState | None, dict[str, Any]]] | None
            ) = getattr(self.sampling, "warmup_measure", None)
            if callable(warmup_measure):
                st = (
                    self.sampler_state
                    if isinstance(self.sampler_state, MeasureSamplerState)
                    else None
                )
                comps = self.model if target is None else target
                new_st, info = warmup_measure(
                    self.space,
                    comps,
                    n_sweeps=n_sweeps,
                    generator=generator,
                    state=st,
                    parallel=self.parallel,
                    chunk_size=self.chunk_size,
                )
                self.sampler_state = new_st
                return info
        raise TypeError(f"sampler {type(self.sampling).__name__} does not support warmup_chains()")

    def set_fixed_batch(self, batch: MeasureBatch | TupleBatch | None) -> None:
        """Bind a frozen batch for deterministic oracle or multi-rank math comparisons."""
        if isinstance(batch, MeasureBatch):
            self._fixed_measure_batch = batch.to(self.device)
            self._fixed_tuple_batch = None
        elif isinstance(batch, TupleBatch):
            self._fixed_tuple_batch = batch.to(self.device)
            self._fixed_measure_batch = None
        elif batch is None:
            self._fixed_measure_batch = None
            self._fixed_tuple_batch = None
        else:
            raise TypeError("expected MeasureBatch, TupleBatch, or None")
        self._memory_plan = None

    def memory_report(self) -> dict[str, Any] | None:
        """Return a snapshot of stage budgets, peaks and sampler graph use."""
        if self.memory is None:
            return None
        return {
            "requested_budget_bytes": self.memory.budget_bytes,
            "requested_chunk_size": self.requested_chunk_size,
            "plan": deepcopy(self._memory_plan),
            "sampler_graph": None if self._row_graph is None else self._row_graph.report(),
        }

    def prepare_memory_plan(
        self,
        H: object,
        *,
        references: Sequence[nn.Module] = (),
        optimizer: torch.optim.Optimizer | None = None,
        need_tangent: bool = False,
        atomic_step: bool = True,
        preconditioner: object | None = None,
        objective: ExcitedObjective | None = None,
        n_samples: int | None = None,
    ) -> dict[str, Any] | None:
        """Estimate memory on this rank without invoking collectives.

        Only optional row capacity, dtype and solver workspace metadata are used
        from the operator and preconditioner. Computes peak storage without mutating ``self`` or
        invoking any distributed collective so callers can coordinate failures via
        ``before_collective`` prior to ``finalize_memory_plan``.
        """
        if self.memory is None:
            return None
        device = self.device
        # 1) Resident unique backing storage across candidate states, frozen refs, and sampler state
        model_tensors = list(_model_tensors(self.model))
        live_tensors: list[torch.Tensor | None] = list(model_tensors)
        for ref in references:
            live_tensors.extend(_model_tensors(ref))
        live_tensors.extend(_proposal_tensors(self.sampling))
        fixed = self._fixed_tuple_batch or self._fixed_measure_batch
        if fixed is not None:
            live_tensors.extend(v for v in vars(fixed).values() if isinstance(v, torch.Tensor))
            if isinstance(fixed, TupleBatch) and fixed.fit_batch is not None:
                live_tensors.extend(
                    v for v in vars(fixed.fit_batch).values() if isinstance(v, torch.Tensor)
                )
        sampler_bytes = 0
        if self.sampler_state is not None:
            walkers = [self.sampler_state.configurations]
            if (
                isinstance(self.sampler_state, TupleSamplerState)
                and self.sampler_state.auxiliary is not None
            ):
                walkers.append(self.sampler_state.auxiliary.configurations)
            live_tensors.extend(walkers)
            sampler_bytes = _storage_bytes(device, walkers)
        params = [p for p in model_tensors if isinstance(p, torch.nn.Parameter) and p.requires_grad]
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        storage = _training_storage(device, live_tensors, params, grads, optimizer)
        resident = storage.resident
        if self._values is not None:
            resident += self._values.compute_bytes

        tn_fixed = sum(
            int(getattr(mod, "_fixed_bytes", 0))
            for root in (self.model, *references)
            for mod in root.modules()
        )
        opt_live, opt_lazy = storage.optimizer_live, storage.optimizer_lazy
        update_bytes = max(storage.parameters, storage.gradients) + opt_live + opt_lazy

        # The transaction clones each tensor before zero_grad, including separate views
        # of one backing store. Lazy optimizer buffers do not exist at snapshot time.
        snapshot_bytes = 0
        if atomic_step:
            clones = sum(t.nbytes for t in model_tensors if t.device == device)
            clones += sum(g.nbytes for g in grads if g.device == device)
            snapshot_bytes = clones + storage.optimizer_snapshot + sampler_bytes

        layout = batch_layout(self, H, objective, params, n_samples, len(references))
        persistent = resident + tn_fixed + snapshot_bytes + update_bytes
        limit = self.memory._limit(device, storage.allocated, reuse_segments=True)
        action = action_layout(self, H, layout, limit, persistent)
        persistent += action.graph_bytes
        workspace = limit - persistent - layout.sample_bytes
        sizes = tuple(p.numel() * (2 if p.is_complex() else 1) for p in params)
        mode, design, construction, solver_extra = tangent_workspace(
            layout,
            sizes,
            action.chunk,
            self.parallel.size,
            preconditioner,
            need_tangent,
            workspace,
            limit,
        )

        # Replicated factors can reuse the event window once the row action has completed.
        factor_workspace = 0
        if (
            layout.tuples
            and getattr(self.sampling, "mode", None) == "born"
            and action.events
            and preconditioner is not None
            and getattr(preconditioner, "_replicated_tangent", False)
        ):
            cap = getattr(preconditioner, "memory_budget_bytes")
            available = workspace if cap in (None, "auto") else min(workspace, cap)
            factor_workspace = min(action.events, max(0, available - solver_extra))

        common = (
            resident
            + opt_live
            + action.graph_bytes
            + tn_fixed
            + snapshot_bytes
            + layout.sample_bytes
        )
        solver_peak = common + construction + solver_extra
        peaks = {
            "objective": common + action.peak,
            "design_and_solver": min(limit, solver_peak) if mode == "bounded" else solver_peak,
            "update": persistent,
        }
        return {
            "effective_budget_bytes": limit,
            "sampler_graph_bytes": action.graph_bytes,
            "resident_bytes": resident,
            "tn_fixed_bytes": tn_fixed,
            "snapshot_bytes": snapshot_bytes,
            "optimizer_bytes": opt_live + opt_lazy,
            "optimizer_initial_state_bytes": opt_lazy,
            "optimizer_workspace_unknown": storage.optimizer_unknown,
            "sample_and_matrix_bytes": layout.sample_bytes,
            "hamiltonian_row_bytes": action.connection_bytes,
            "physical_eval_rows_local": layout.physical_rows,
            "design_rows_local": layout.design_rows,
            "is_complex_design": layout.complex_design,
            "estimated_design_bytes": design,
            "design_construction_peak_bytes": construction,
            "solver_extra_bytes": solver_extra,
            "minsr_bounded_planning": mode == "bounded" and solver_peak > limit,
            "stage_peaks_bytes": peaks,
            "planned_peak_bytes": max(peaks.values()),
            "workspace_bytes": workspace,
            "local_solver_budget_bytes": workspace,
            "solver_budget_bytes": workspace,
            "chunk_size": action.chunk,
            "neighbor_chunk_size": action.neighbor_chunk,
            "neighbor_workspace_bytes": action.events,
            "neighbor_extra_bytes": action.extra,
            "factor_workspace_bytes": factor_workspace,
            "n_states": self.n_states,
            "n_references": len(references),
            "need_tangent": need_tangent,
            "atomic_step": atomic_step,
            "preconditioner": None if preconditioner is None else type(preconditioner).__name__,
        }

    def finalize_memory_plan(self, local_plan: dict[str, Any] | None) -> dict[str, Any] | None:
        """Reduce unified cross-rank solver budget and atomically install the memory plan."""
        if local_plan is None:
            return None
        plan = dict(local_plan)
        solver_budget = int(plan["local_solver_budget_bytes"])
        if self.parallel.group is not None:
            neg = torch.tensor(-solver_budget, dtype=torch.int64, device=self.device)
            solver_budget = -int(self.parallel.max_(neg).item())
        plan["solver_budget_bytes"] = solver_budget
        self.chunk_size = int(plan["chunk_size"])
        budget = plan["sampler_graph_bytes"]
        if not budget:
            self._row_graph = None
        elif self._row_graph is None or self._row_graph.budget != budget:
            from nqs_torch._kernels.native.cuda.sampler_graph import RowAmplitudeGraph

            self._row_graph = RowAmplitudeGraph(budget=budget)
        self._memory_plan = plan
        return self._memory_plan

    def plan_memory(
        self,
        H: object,
        *,
        references: Sequence[nn.Module] = (),
        optimizer: torch.optim.Optimizer | None = None,
        need_tangent: bool = False,
        atomic_step: bool = True,
        preconditioner: object | None = None,
        objective: ExcitedObjective | None = None,
    ) -> dict[str, Any] | None:
        """Coordinated memory planning: rank-local check -> collective status -> unified install."""
        local_plan = before_collective(
            self.prepare_memory_plan,
            H,
            references=references,
            optimizer=optimizer,
            need_tangent=need_tangent,
            atomic_step=atomic_step,
            preconditioner=preconditioner,
            objective=objective,
        )
        return self.finalize_memory_plan(local_plan)

    def draw_physical_batch(self, target_components: _Components) -> tuple[MeasureBatch, bool]:
        """Draw a physical [B, L] MeasureBatch from ExactSum, GuidedMixture, or fixed batch."""
        if self._fixed_measure_batch is not None:
            return self._fixed_measure_batch, False
        from nqs_torch.gradient._amplitude import RealParameterLayout

        rev = RealParameterLayout(self.model).version_signature()
        if getattr(self.sampling, "is_exact_sum", False):
            enumerate_rows = getattr(self.sampling, "configurations")
            x = enumerate_rows(self.space, device=self.device, parallel=self.parallel)
            batch = MeasureBatch(
                configurations=x,
                log_measure=torch.zeros(len(x), dtype=torch.float64, device=self.device),
                guide_identity="ExactSum",
                model_revision=rev,
                n_draws_local=len(x),
                n_draws_global=self.space.index.dimension,
            )
            return batch, True
        sample_measure: Callable[..., tuple[MeasureBatch, MeasureSamplerState | None]] | None = (
            getattr(self.sampling, "sample_measure", None)
        )
        if callable(sample_measure):
            _, local_n = self.parallel.partition(self.n_samples)
            st = self.sampler_state if isinstance(self.sampler_state, MeasureSamplerState) else None
            with self.value_scope():
                batch, new_st = sample_measure(
                    self.space,
                    target_components,
                    n_samples=local_n,
                    generator=self.sampler_rng,
                    state=st,
                    parallel=self.parallel,
                    chunk_size=self.chunk_size,
                )
            batch = replace(batch, model_revision=rev)
            self.sampler_state = new_st
            return batch, False
        raise TypeError(
            f"sampling policy {type(self.sampling).__name__} does not provide physical MeasureBatch sampling"
        )

    def _validate_tuple(self, batch: TupleBatch, *, auxiliary: bool = False) -> None:
        multiplier = getattr(self.sampling, "fit_multiplier", 1)
        if (batch.fit_batch is not None) != (not auxiliary and multiplier > 1):
            raise ValueError("Kramers auxiliary pool does not match fit_multiplier")
        if batch.fit_batch is not None:
            extra = batch.fit_batch
            if (
                batch.weights is None
                and batch.counts is None
                and extra.weights is None
                and extra.counts is None
                and extra.n_tuples != (multiplier - 1) * batch.n_tuples
            ):
                raise ValueError("wrong number of auxiliary Kramers draws")
            self._validate_tuple(extra, auxiliary=True)
        if isinstance(self.sampling, PositivePairMetropolis):
            if (
                batch.positive is None
                or batch.quaternionic is not None
                or batch.positive.identity != self.sampling.guide_identity
                or batch.guide_identity != self.sampling.guide_identity
                or batch.positive.pilot != self.sampling.pilot
            ):
                raise ValueError("mismatched positive pair guide")
        elif batch.positive is not None or (batch.guide_identity or "").startswith(
            "positive_pairs:"
        ):
            raise ValueError("a positive pair batch requires the matching sampler")
        elif getattr(self.sampling, "mode", None) != "quaternionic":
            if batch.quaternionic is not None or (batch.guide_identity or "").startswith(
                "quaternionic:"
            ):
                raise ValueError("a quaternionic batch requires the matching paired sampler")
            return
        from nqs_torch.sampler._quaternionic import _representatives

        measure = getattr(self.sampling, "measure", None)
        if batch.positive is None and (
            not isinstance(measure, QuaternionicMeasure)
            or batch.quaternionic != measure
            or batch.guide_identity != measure.identity
        ):
            raise ValueError("mismatched quaternionic sampling measure")
        if batch.model_revision != self.model.version_signature():
            raise ValueError("stale Kramers batch model revision")
        if batch.n_states != self.n_states or not getattr(self.model, "kramers_paired", False):
            raise ValueError("Kramers tuple does not match the paired model")
        self.space.check(batch.configurations.flatten(0, 1))
        _representatives(batch.configurations)

    def draw_tuple_batch(self) -> TupleBatch:
        """Draw an NES [B, K, L] TupleBatch from a tuple sampler or a fixed batch."""
        if self._fixed_tuple_batch is not None:
            batch = self._fixed_tuple_batch
            before_collective(self._validate_tuple, batch)
            guide = batch.positive
            if guide is not None and self.parallel.group is not None:
                # Same pilot options do not imply the same unknown normalization.
                factor = None if guide.factor is None else guide.factor.tolist()
                self._check_parallel_settings(
                    (guide.log_tail, factor), "all ranks must replay the same frozen pair guide"
                )
            return batch
        from nqs_torch.gradient._amplitude import RealParameterLayout

        rev = RealParameterLayout(self.model).version_signature()
        sample_tuples: Callable[..., tuple[TupleBatch, TupleSamplerState | None]] | None = getattr(
            self.sampling, "sample_tuples", None
        )
        if callable(sample_tuples):
            _, local_n = self.parallel.partition(self.n_samples)
            st = self.sampler_state if isinstance(self.sampler_state, TupleSamplerState) else None
            options: dict[str, Any] = {}
            if self._row_graph is not None and type(self.sampling) is NESMetropolis:
                options["_row_graph"] = self._row_graph
            with self.value_scope():
                batch, new_st = sample_tuples(
                    self.space,
                    self.model,
                    n_tuples=local_n,
                    generator=self.sampler_rng,
                    state=st,
                    parallel=self.parallel,
                    chunk_size=self.chunk_size,
                    **options,
                )
            if getattr(self.sampling, "mode", None) in ("quaternionic", "positive_pairs"):
                before_collective(self._validate_tuple, batch)
            else:
                self._validate_tuple(batch)
                batch = replace(batch, model_revision=rev)
            self.sampler_state = new_st
            return batch
        raise TypeError(
            f"sampling policy {type(self.sampling).__name__} does not provide NES TupleBatch sampling; "
            "use a physical estimator with ExactSum or supply a tuple sampler"
        )
