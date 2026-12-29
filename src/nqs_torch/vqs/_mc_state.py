"""Monte Carlo state with rank-local chains and globally weighted observables."""

from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property, partial, wraps
from operator import index
from typing import Any, Callable, Concatenate, Literal, Protocol, TypedDict, Unpack, overload

import torch
from numpy.typing import ArrayLike
from torch import Tensor

from nqs_torch._backend import is_nvidia
from nqs_torch._precision.failure import (
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._precision.policy import REFERENCE, PrecisionPolicy
from nqs_torch._precision.runtime import (
    PrecisionExecution,
    PrecisionReport,
    precision_identity,
    reference_scope,
    resolve_policy,
    uses_precision,
)
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.estimator._balance import evaluate_shared_logs
from nqs_torch.estimator._observations import center_observations, observe
from nqs_torch.gradient import energy_gradient
from nqs_torch.hamiltonian._providers import _ActionOperator, _RowOperator
from nqs_torch.memory import (
    MemoryPolicy,
    _device_policy,
    _forward_chunk,
    _model_tensors,
    _proposal_tensors,
    _resource_limit,
    _training_storage,
    _ValueTuning,
)
from nqs_torch.sampler import AutoregressiveSampler, MetropolisSampler, SampleBatch, Sampler
from nqs_torch.sampler._state import _Wavefunction
from nqs_torch.stats import SamplingStats, sampling_statistics
from nqs_torch.wavefunction import _sampling_signature

from ._chains import initialize_chains


def _sampler_first(first, second) -> bool:
    """Only reverse unambiguous arguments. Models can also expose sample()."""
    return not callable(first) and callable(getattr(first, "sample", None)) and callable(second)


def _precision_role(role):
    def decorate[State: MCState, **P, T](
        operation: Callable[Concatenate[State, P], T],
    ) -> Callable[Concatenate[State, P], T]:
        @wraps(operation)
        def call(self: State, /, *args: P.args, **kwargs: P.kwargs) -> T:
            return self._precision_call(role, operation, self, *args, **kwargs)

        return call

    return decorate


@dataclass(frozen=True)
class MonteCarloEstimate:
    """Rank-local rows and weights, plus the global average of the observable."""

    samples: SampleBatch
    values: torch.Tensor
    weights: torch.Tensor
    mean: torch.Tensor
    _centered: torch.Tensor | None = None

    m2_real: torch.Tensor | None = None
    m2_abs: torch.Tensor | None = None
    _center_index: tuple | None = None

    @property
    def centered_values(self) -> Tensor:
        """Energy deviations evaluated before restoring the absolute energy offset."""
        return self.values - self.mean if self._centered is None else self._centered

    @cached_property
    def for_derivatives(self) -> MonteCarloEstimate:
        """Combine equal center derivatives after independent row estimates are formed."""
        states = self.samples.configurations
        if len(states) <= 1:
            return self
        index = self._center_index
        if index is not None and index[0] is states and index[1] == states._version:
            _, _, x, inverse = index
            if x is None:
                return self
        else:
            x, inverse = torch.unique(states, dim=0, return_inverse=True)
        if len(x) == len(states):
            return self
        mass = self.weights.new_zeros(len(x)).index_add_(0, inverse, self.weights)
        numerators = self.values.new_zeros(len(x)).index_add_(
            0, inverse, self.weights * self.centered_values
        )
        # Covariance and metric use the summed mass of each repeated center.
        centered = numerators / torch.where(mass > 0, mass, 1.0)
        return MonteCarloEstimate(SampleBatch(x), self.mean + centered, mass, self.mean, centered)


type _Precision = PrecisionPolicy | Literal["reference", "mixed"] | None


class _Estimator(Protocol):
    def __call__(
        self, H: _RowOperator, model: _Wavefunction, x: Tensor, /, *, generator: torch.Generator
    ) -> Tensor: ...


class _StateOptions(TypedDict, total=False):
    n_samples: int
    n_discard_per_chain: int | None
    chunk_size: int | Literal["auto"] | None
    seed: int
    parallel: SampleParallel
    device: torch.device | str | None
    precision: _Precision
    memory: MemoryPolicy | Literal["auto"] | None


class MCState[M: _Wavefunction, S: Sampler[Any] | None]:
    """Sample a model against any compatible operator.

    n_samples is global and divided across the explicit process group.
    Each rank owns its chains. Read samples or sample_batch to inspect the
    current draw. sample() advances the stream, reset() forgets the draw.
    These reads are collective when a process group is configured.

    Pass sampler=None for estimates from externally supplied SampleBatch objects.
    Only gradient operations require a trainable module.

    For Metropolis, n_discard_per_chain sets the number of sweeps discarded
    on every draw. Omit it to keep the sampler's separate warmup settings.
    """

    @overload
    def __init__(self, model: M, sampler: S, **options: Unpack[_StateOptions]) -> None: ...

    @overload
    def __init__[F: _Wavefunction, R: Sampler[Any]](
        self: MCState[F, R], model: R, sampler: F, **options: Unpack[_StateOptions]
    ) -> None: ...

    def __init__(
        self,
        model,
        sampler,
        *,
        n_samples: int = 8192,
        n_discard_per_chain: int | None = None,
        chunk_size: int | Literal["auto"] | None = None,
        seed: int = 0,
        parallel: SampleParallel = SampleParallel(),
        device: torch.device | str | None = None,
        precision: _Precision = None,
        memory: MemoryPolicy | Literal["auto"] | None = "auto",
    ) -> None:
        if _sampler_first(model, sampler):
            model, sampler = sampler, model
        if n_discard_per_chain is not None:
            configure = getattr(sampler, "with_discard", None)
            if configure is None:
                raise TypeError("n_discard_per_chain requires a Metropolis or compatible sampler")
            sampler = configure(n_discard_per_chain)
        self.model: M = model
        self.sampler: S = sampler
        self.parallel: SampleParallel = parallel
        device = model_device(model, device)
        self.memory: MemoryPolicy | None = _device_policy(memory, device)
        if chunk_size is None:
            chunk_size = "auto" if self.memory is not None and device.type == "cuda" else 4096
        self.requested_chunk_size = chunk_size
        self.chunk_size: int = _resource_limit(
            chunk_size, 4096, name="chunk_size", memory=self.memory
        )
        self._cached_draw: tuple[SampleBatch, tuple] | None = None
        self._memory_plan: dict[str, Any] | None = None
        self._fresh: tuple | None = None
        self.n_samples = n_samples
        self._memory_h_id = None
        self._neighbor_graph = None
        self._sampler_graph = None
        self._value_tuning = None
        self.seed: int = index(seed)
        seed_rank = (self.seed + 2 * parallel.rank) % (1 << 64)
        self.sampler_rng: torch.Generator = torch.Generator(device=device).manual_seed(seed_rank)
        self.estimator_rng: torch.Generator = torch.Generator(device=device).manual_seed(
            (seed_rank + 1) % (1 << 64)
        )
        self.sampler_state: object = None
        self._precision_explicit = precision is not None
        self._precision_resume = None
        self._set_precision(precision)

    @property
    def n_samples(self) -> int:
        """Global draws, including repeated configurations."""
        return self._n_samples

    @n_samples.setter
    def n_samples(self, value: int) -> None:
        n = index(value)
        if n < 1:
            raise ValueError("sample count must be positive")
        if n == getattr(self, "_n_samples", None):
            return
        self._n_samples = n
        self._cached_draw = None
        self._fresh = None
        self._memory_plan = None

    @property
    def n_samples_per_rank(self) -> int:
        """Requested draws on this rank, before merging any repeated rows."""
        return self.parallel.partition(self.n_samples)[1]

    def memory_report(self) -> dict[str, Any] | None:
        """Return the request and the latest resolved stage limits."""
        if self.memory is None:
            return None
        return dict(
            requested_budget_bytes=self.memory.budget_bytes,
            requested_chunk_size=self.requested_chunk_size,
            plan=None if self._memory_plan is None else self._memory_plan.copy(),
            graph=None
            if self._neighbor_graph is None
            else {
                "planned_bytes": self._neighbor_graph.charged_bytes,
                "reserved_growth_bytes": self._neighbor_graph.reserved_growth,
                "spatial_capacities": sorted(self._neighbor_graph.spatial),
            },
            sampler_graph=None if self._sampler_graph is None else self._sampler_graph.report(),
            calibration=None
            if self._value_tuning is None
            else {
                "forward_chunk": self._value_tuning.chunk,
                "seconds": self._value_tuning.seconds,
            },
        )

    def _plan_memory(self, H, *, optimizer=None, extra_resident_bytes=0):
        if self.memory is None:
            return
        device = self.sampler_rng.device
        tensors = _model_tensors(self.model)
        parameters = [p for p in tensors if isinstance(p, torch.nn.Parameter) and p.requires_grad]
        prior = getattr(self.sampler_state, "configurations", None)
        storage = _training_storage(
            device,
            (*tensors, prior, *_proposal_tensors(self.sampler)),
            parameters,
            (p.grad for p in parameters),
            optimizer,
        )
        resident = storage.resident
        optimizer_bytes = storage.optimizer_live + storage.optimizer_lazy
        # Both the direction and gradient can overlap the optimizer's first allocation.
        update = storage.parameters + max(storage.parameters, storage.gradients) + optimizer_bytes
        rows = self.n_samples_per_rank
        storage_rows = getattr(self.sampler, "storage_rows", None)
        if storage_rows is not None:
            rows = storage_rows(rows)
        space = getattr(H, "space", None) or getattr(self.sampler, "space", None)
        sites = (
            len(space.dims) if space is not None else (prior.shape[1] if prior is not None else 1)
        )
        sample_bytes = 2 * rows * (8 * sites + 56)
        precision_bytes = (
            self._precision_execution.compute_bytes if self._precision_execution is not None else 0
        )
        persistent = resident + update + precision_bytes + extra_resident_bytes
        limit = self.memory._limit(device, storage.allocated, reuse_segments=True)
        workspace = limit - persistent - sample_bytes
        graph = None
        if self.memory.tune and is_nvidia(device) and not precision_bytes:
            from nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph import (
                neighbor_graph_workspace,
            )

            reserve = min(512 << 20, max(128 << 20, workspace // 16), workspace // 4)
            graph = neighbor_graph_workspace(self._neighbor_graph, self.model, device, reserve)
        self._neighbor_graph = graph
        graph_bytes = graph.budget if graph is not None else 0
        workspace -= graph_bytes
        sampler_graph = None
        if is_nvidia(device) and not precision_bytes and type(self.sampler) is MetropolisSampler:
            from nqs_torch._kernels.native.cuda.sampler_graph import sampler_graph_workspace

            sampler_graph = sampler_graph_workspace(
                self._sampler_graph,
                device,
                workspace // 8,
                self.model if self.memory.tune else None,
                self.sampler.n_chains,
                sites,
            )
        self._sampler_graph = sampler_graph
        sampler_graph_bytes = sampler_graph.budget if sampler_graph is not None else 0
        workspace -= sampler_graph_bytes
        cap = _resource_limit(
            self.requested_chunk_size, 4096, name="chunk_size", memory=self.memory
        )
        chunk = _forward_chunk(self.model, device, sites, workspace, cap, tune=False)
        if chunk < 1:
            raise MemoryError(
                f"VMC budget {limit} bytes cannot hold model, optimizer and "
                f"sample storage ({persistent + sample_bytes} bytes) plus one work row"
            )
        self.chunk_size = chunk
        self._memory_h_id = id(H)
        self._memory_plan = dict(
            effective_budget_bytes=limit,
            accounted_resident_bytes=persistent,
            extra_resident_bytes=extra_resident_bytes,
            derivative_chunk=chunk,
            sample_bytes=sample_bytes,
            optimizer_bytes=optimizer_bytes,
            optimizer_workspace_unknown=storage.optimizer_unknown,
            estimator_budget_bytes=limit
            - (persistent - resident)
            - sample_bytes
            - graph_bytes
            - sampler_graph_bytes,
            derivative_budget_bytes=workspace,
            graph_budget_bytes=graph_bytes,
            sampler_graph_budget_bytes=sampler_graph_bytes,
        )

    def _estimator_with_memory(self, estimator, center_index):
        if self.memory is None or type(estimator) is not LocalEnergyEstimator:
            return estimator
        assert self._memory_plan is not None
        budget = self._memory_plan["estimator_budget_bytes"]
        chunk = estimator._chunk
        # Expand value tiles only when this keeps the same random draw window.
        if (
            estimator.chunk_size is None
            and self.memory.tune
            and self.requested_chunk_size == "auto"
            and self.chunk_size == chunk
            and is_nvidia(self.sampler_rng.device)
        ):
            chunk = "auto"
        tuning = None
        if self.memory.tune and chunk == "auto":
            if self._value_tuning is None:
                self._value_tuning = _ValueTuning()
            tuning = self._value_tuning
        return replace(
            estimator,
            chunk_size=(
                self.chunk_size
                if chunk == "auto"
                and (
                    self.requested_chunk_size != "auto"
                    or (estimator.method != "exact" and self.chunk_size < 4096)
                )
                else chunk
            ),
            _memory=MemoryPolicy(budget, self.memory.tune),
            _neighbor_graph=self._neighbor_graph,
            _value_tuning=tuning,
            _center_index=center_index,
        )

    def _solver_with_memory(self, solver, estimate):
        if self.memory is None:
            return solver
        assert self._memory_plan is not None
        actual_rows = len(estimate.samples.configurations)
        # Derivative blocks are bounded by the observed rows. Keep the planned
        # limit for later estimates, whose repeated draws consume RNG per block.
        self._memory_plan.update(
            derivative_chunk=min(self.chunk_size, max(actual_rows, 1)), observed_rows=actual_rows
        )
        from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR

        solver_type = type(solver)
        if solver_type not in (SR, MatrixFreeSR, MinSR):
            return solver
        budget = self._memory_plan["derivative_budget_bytes"]
        graph = self._neighbor_graph
        if graph is not None:
            # Keep the live graph pool charged and release the unused part of
            # its preflight reserve once the value phase completes.
            live = max(graph.charged_bytes, graph.reserved_growth)
            budget += self._memory_plan["graph_budget_bytes"] - live
        s_graph = self._sampler_graph
        if s_graph is not None:
            live_s = max(s_graph.charged_bytes, s_graph.reserved_growth)
            budget += self._memory_plan["sampler_graph_budget_bytes"] - live_s
        name = (
            "linearization_budget_bytes" if solver_type is MatrixFreeSR else "memory_budget_bytes"
        )
        local = solver._budget(budget)
        if self.parallel.group is not None:
            value = torch.tensor(-local, dtype=torch.int64, device=self.sampler_rng.device)
            local = -self.parallel.max_(value).item()
        self._memory_plan["solver_budget_bytes"] = local
        return replace(solver, **{name: local})

    def _sampler_with_memory(self):
        sampler = self.sampler
        if type(sampler) is MetropolisSampler and sampler.sampling_power != 2:
            # The importance weight shift must be common to all ranks. Never
            # mutate a sampler that may be shared with another state.
            if sampler.parallel.group is not self.parallel.group:
                if sampler.parallel.group is not None:
                    raise ValueError("tempered sampler and MCState require the same process group")
                sampler = copy(sampler)
                sampler.parallel = self.parallel
        if self.memory is None:
            return sampler
        if (
            type(sampler) is MetropolisSampler
            and getattr(sampler.sample, "__func__", None) is MetropolisSampler.sample
        ):
            resolved = copy(sampler)
            resolved._graph_cache = self._sampler_graph
            resolved._fp64_graph_enabled = self._sampler_graph is not None
            return resolved
        if type(sampler) is not AutoregressiveSampler:
            return sampler
        if getattr(sampler.sample, "__func__", None) is not AutoregressiveSampler.sample:
            return sampler
        assert self._memory_plan is not None
        # Keep the user's sampler and its explicit limits intact. The normal
        # decode session owns and releases KV storage within the sample call.
        resolved = copy(sampler)
        resolved.memory_budget_bytes = min(
            sampler.memory_budget_bytes, self._memory_plan["derivative_budget_bytes"]
        )
        resolved.chunk_size = min(sampler.chunk_size, self.chunk_size)
        self._memory_plan.update(
            sampler_budget_bytes=resolved.memory_budget_bytes, sampler_chunk=resolved.chunk_size
        )
        return resolved

    def _set_precision(self, precision):
        with coordination_scope(self.parallel, self.sampler_rng.device):
            policy, execution = before_collective(self._resolve_precision, precision)
        self._check_precision_ranks(policy, execution)
        self._precision_policy = policy
        self._precision_execution = execution
        self._precision_fallback = None

    def _resolve_precision(self, precision):
        policy = resolve_policy(self.model, self.sampler_rng.device, precision)
        execution = (
            None
            if policy == REFERENCE
            else PrecisionExecution(self.model, self.sampler_rng.device, policy)
        )
        return policy, execution

    def _check_precision_ranks(self, policy, execution):
        if self.parallel.group is not None:
            device = self.sampler_rng.device
            effective = {} if execution is None else execution.report()["effective"]
            signature = (policy.to_dict(), effective, device.type)
            root_signature = self.parallel.broadcast_object(signature)
            different = torch.tensor(signature != root_signature, device=device, dtype=torch.int32)
            if self.parallel.max_(different).item():
                raise ValueError("ranks must have the same requested and effective precision")

    def set_precision(self, precision: _Precision) -> None:
        """Resolve a new policy and restart the chains for its target distribution."""
        self._set_precision(precision)
        self._precision_explicit = True
        self._precision_resume = None
        self.reset(chains=True)

    @property
    def precision(self) -> PrecisionPolicy:
        """The requested policy. Call set_precision to change numerical execution."""
        return self._precision_policy

    def precision_report(self) -> PrecisionReport:
        """Return the requested and effective wavefunction execution policy."""
        execution = self._precision_execution
        if execution is None:
            execution = PrecisionExecution(self.model, self.sampler_rng.device, REFERENCE)
        report = execution.report()
        report["requested"] = self.precision.to_dict()
        report["numerical_fallback"] = self._precision_fallback
        report["resume"] = self._precision_resume
        return report

    def _prepare_precision_resume(self, saved, *, changed_device):
        saved_policy = REFERENCE if saved is None else PrecisionPolicy.from_dict(saved["requested"])
        policy, execution = self._resolve_precision(
            self.precision if self._precision_explicit else saved_policy
        )
        plan = {} if execution is None else execution.report()["effective"]
        fallback = None if saved is None else saved["numerical_fallback"]
        changed = changed_device or policy != saved_policy
        if saved is not None:
            changed |= saved["device"] != str(self.sampler_rng.device)
            changed |= fallback is None and saved["effective"] != plan
            target = execution or PrecisionExecution(self.model, self.sampler_rng.device, REFERENCE)
            if fallback is None and "backend" in saved:
                changed |= saved["backend"] != target.report()["backend"]
        if not changed and fallback is not None:
            execution = None
        return policy, execution, None if changed else fallback, changed

    def _resume_precision(self, policy, execution, fallback, changed, *, changed_device):
        self._precision_policy, self._precision_execution, self._precision_fallback = (
            policy,
            execution,
            fallback,
        )
        self._precision_resume = {"changed_policy": changed, "rng_reinitialized": changed_device}
        self.reset(chains=changed)

    def invalidate_precision(self) -> None:
        """Invalidate compute copies and chains after out-of-band model changes."""
        self.set_precision(self.precision)

    def _precision_call(self, role, operation, *args, **kwargs):
        execution = self._precision_execution
        if execution is None and self._precision_fallback is None:
            with self._precision_attempt():
                if precision_identity() is not None:
                    with reference_scope():
                        return operation(*args, **kwargs)
                return operation(*args, **kwargs)
        if execution is None or not execution.lowered:
            with self._precision_attempt(), reference_scope():
                return operation(*args, **kwargs)
        with self._precision_attempt(), execution.scope(role):
            return operation(*args, **kwargs)

    def _precision_attempt(self):
        execution = self._precision_execution
        if (
            self.parallel.group is not None
            and (
                self.memory is not None
                or self._precision_fallback is not None
                or (execution is not None and execution.lowered)
            )
            and not coordinated()
        ):
            return coordination_scope(self.parallel, self.sampler_rng.device)
        return nullcontext()

    def _retry_reference(self, error, *, seconds):
        execution = self._precision_execution
        if execution is None or not execution.lowered or self.precision.on_failure != "reference":
            return False
        self._precision_fallback = {
            "reason": str(error),
            "failed_attempt_seconds": seconds,
            "rng": "preserved after failed attempt",
            "retries": 1,
        }
        self._precision_execution = None
        self.reset(chains=True)
        return True

    @_precision_role("value")
    def _sample_stream(
        self,
        *,
        generator,
        state,
        n_samples: int | None = None,
        update_diagnostics: bool = True,
    ):
        """Draw samples on an explicit RNG/chain stream with shared memory & rank coordination."""
        n_local = self.n_samples_per_rank if n_samples is None else index(n_samples)
        if self.memory is not None and self._memory_plan is None:
            before_collective(self._plan_memory, None)
        sampler = self._sampler_with_memory()
        if sampler is None:
            raise TypeError("MCState needs a sampler to draw new samples")
        samples, new_state = self._local_call(
            sampler.sample,
            self.model,
            state=state,
            n_samples=n_local,
            generator=generator,
        )
        if (
            update_diagnostics
            and sampler is not self.sampler
            and isinstance(sampler, AutoregressiveSampler)
            and isinstance(self.sampler, AutoregressiveSampler)
        ):
            self.sampler.diagnostics = sampler.diagnostics
        return samples, new_state

    # Rows inspected under inference_mode can later become inputs to
    # expect_and_grad. Keep version counters without recording a graph.
    @torch.inference_mode(False)
    @torch.no_grad()
    def _draw_batch(self) -> SampleBatch:
        self._cached_draw = None
        self._fresh = None
        samples, state = self._sample_stream(
            generator=self.sampler_rng,
            state=self.sampler_state,
            update_diagnostics=True,
        )
        self.sampler_state = state
        return samples

    def _draw_key(self, batch: SampleBatch):
        # Sampling-law validity is independent of permission to reuse forward values.
        modules = ()
        if isinstance(self.model, torch.nn.Module):
            modules = tuple((id(m), m.training) for m in self.model.modules())
        versions = []
        for t in (
            *_model_tensors(self.model),
            batch.configurations,
            batch.counts,
            batch.weights,
            batch.chain_ids,
            batch.time_ids,
            batch.log_psi,
            getattr(self.sampler_state, "configurations", None),
        ):
            if isinstance(t, torch.Tensor):
                # Inference tensors have no counter. As for changes to a
                # Python closure, callers must reset after editing them.
                version = None if t.is_inference() else t._version
                versions.append((id(t), version, t.dtype, t.device))
        sampler = self.sampler
        return (
            id(self.model),
            modules,
            tuple(versions),
            id(sampler),
            id(self.sampler_state),
            getattr(sampler, "sampling_key", None),
            torch.is_autocast_enabled(self.sampler_rng.device.type),
            torch.get_autocast_dtype(self.sampler_rng.device.type),
        )

    def _remember(self, batch: SampleBatch) -> SampleBatch:
        self._cached_draw = (batch, self._draw_key(batch))
        return batch

    def _current_draw(self) -> SampleBatch | None:
        cached = self._cached_draw
        valid = cached is not None and cached[1] == self._draw_key(cached[0])
        if self.parallel.group is not None:
            # A local invalidation must not strand a peer in a different collective.
            stale = torch.tensor(int(not valid), device=self.sampler_rng.device)
            valid = not self.parallel.max_(stale).item()
        return cached[0] if valid and cached is not None else None

    def sample(self) -> SampleBatch:
        """Force a new draw and keep it available for inspection and measurement."""
        return self._remember(self._draw_batch())

    @property
    def sample_batch(self) -> SampleBatch:
        """Current rank-local rows with counts, weights and chain metadata."""
        batch = self._current_draw()
        return self.sample() if batch is None else batch

    @property
    def samples(self) -> torch.Tensor:
        """Chain-major view of complete sweeps, otherwise flat local configuration rows."""
        batch = self.sample_batch
        view = getattr(self.sampler, "sample_view", None)
        return view(batch) if view is not None else batch.configurations

    @torch.no_grad()
    def sampling_statistics(
        self, observable: Callable[[Tensor], Tensor] | None = None, *, max_lag: int = 32
    ) -> SamplingStats:
        """Diagnose the current draw with an optional real scalar function of each row."""
        batch = self.sample_batch
        values = None
        if observable is not None:
            with coordination_scope(self.parallel, self.sampler_rng.device):
                values = before_collective(observable, batch.configurations)
        return sampling_statistics(
            batch, values, state=self.sampler_state, parallel=self.parallel, max_lag=max_lag
        )

    def _local_call[**P, T](self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        if self.parallel.group is None or not getattr(self.sampler, "rank_local", False):
            return fn(*args, **kwargs)
        if coordinated():
            return before_collective(fn, *args, **kwargs)
        with coordination_scope(self.parallel, self.sampler_rng.device):
            return before_collective(fn, *args, **kwargs)

    @_precision_role("value")
    def _sample_for_estimate(self, estimator):
        # Draw fresh rows at each training or TDVP stage. The common path
        # avoids constructing a key for a batch that will never be inspected.
        draw = (
            self._draw_batch
            if getattr(self.sample, "__func__", None) is MCState.sample
            else self.sample
        )
        self._fresh = None
        if (
            not getattr(self.model, "sample_log_reuse", False)
            or not getattr(self.sampler, "provides_sample_logs", False)
            or not getattr(estimator, "reuse_sample_logs", estimator is None)
        ):
            return draw()
        key = _sampling_signature(self.model, self.sampler_rng.device)
        batch = draw()
        if key is not None and batch.log_psi is not None:
            self._fresh = (batch, batch.configurations._version, batch.log_psi._version, key)
        return batch

    @torch.no_grad()
    @_precision_role("value")
    def estimate(
        self,
        H: _ActionOperator | None,
        *,
        estimator: _Estimator | None = None,
        samples: SampleBatch | None = None,
    ) -> MonteCarloEstimate:
        """Evaluate the current draw or an explicitly supplied batch with global weights."""
        if estimator is None:
            estimator = LocalEnergyEstimator(
                chunk_size="auto"
                if self.memory is not None and self.requested_chunk_size == "auto"
                else self.chunk_size
            )
        center_index = []
        if self.memory is not None:
            if self._memory_plan is None or self._memory_h_id != id(H):
                before_collective(self._plan_memory, H)
            estimator = before_collective(self._estimator_with_memory, estimator, center_index)
        if samples is None:
            samples = self._current_draw()
            if samples is None:
                samples = self._remember(self._sample_for_estimate(estimator))
        fresh = getattr(self, "_fresh", None)
        self._fresh = None
        logs = samples.log_psi
        known = None
        unique = False
        if (
            fresh is not None
            and fresh[0] is samples
            and logs is not None
            and fresh[1:3] == (samples.configurations._version, logs._version)
            and fresh[3] == _sampling_signature(self.model, self.sampler_rng.device)
            and getattr(H, "space", None) is getattr(self.sampler, "space", None)
        ):
            known = logs
            sampler = self.sampler
            # The built-in tree visits each leaf once. Reuse this for the derivative pass.
            if (
                self.memory is not None
                and type(estimator) is LocalEnergyEstimator
                and type(sampler) is AutoregressiveSampler
                and sampler.method == "tree"
                and getattr(sampler.sample, "__func__", None) is AutoregressiveSampler.sample
                and getattr(sampler._tree, "__func__", None) is AutoregressiveSampler._tree
                and getattr(self.sample, "__func__", None) is MCState.sample
            ):
                unique = True
                estimator = replace(estimator, _centers_unique=True)
        weights = samples.normalized_weights(self.parallel)
        if samples.counts is not None:
            positive = weights > 0
            if not positive.all():
                samples = SampleBatch(
                    samples.configurations[positive],
                    weights=None if samples.weights is None else samples.weights[positive],
                    counts=samples.counts[positive],
                    log_psi=None if samples.log_psi is None else samples.log_psi[positive],
                )
                known = None if known is None else known[positive]
                weights = weights[positive]

        call = before_collective if coordinated() else self._local_call

        shared = estimator if type(estimator) is LocalEnergyEstimator else None

        def evaluate(share=None):
            local = estimator if share is None or shared is None else replace(shared, _share=share)
            return observe(
                local, H, self.model, samples, self.estimator_rng, self.chunk_size, known
            )

        if shared is not None and shared.method != "exact":
            obs = call(evaluate_shared_logs, evaluate, self.parallel, self.sampler_rng.device)
        else:
            obs = call(evaluate)
        values, mean, centered = center_observations(obs, weights, self.parallel)
        rows = samples.configurations
        index = (rows, rows._version, None, None) if unique else next(iter(center_index), None)
        return MonteCarloEstimate(
            samples,
            values,
            weights,
            mean,
            centered,
            obs.m2_real,
            obs.m2_abs,
            _center_index=index,
        )

    def expect(self, H: _ActionOperator, *, estimator: _Estimator | None = None) -> Tensor:
        """Return the sample-weighted global expectation."""
        return self.estimate(H, estimator=estimator).mean

    def expect_and_grad[T: torch.nn.Module](
        self: MCState[T, S], H: _ActionOperator, *, estimator: _Estimator | None = None
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Return the global mean and energy gradient estimated from the same samples."""
        return self.expectation_gradient(self.estimate(H, estimator=estimator))

    @_precision_role("derivative")
    def expectation_gradient[T: torch.nn.Module](
        self: MCState[T, S], estimate: MonteCarloEstimate
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Transform a frozen local-energy estimate into the global covariance gradient."""
        estimate = self._gradient_rows(estimate)
        derivatives = energy_gradient(
            self.model,
            estimate.samples.configurations,
            estimate.weights,
            estimate.centered_values,
            chunk_size=self.chunk_size,
            parallel=self.parallel,
        )
        return estimate.mean, derivatives

    def _gradient_rows(self, estimate):
        x = estimate.samples.configurations
        if (
            self.parallel.group is not None
            and x.device.type == "cuda"
            and uses_precision(self.model)
        ):
            from .._kernels.native.cuda.vjp_graph import eligible_execution

            # Preserve each weighted residual in the linear covariance VJP. The
            # normal rank batch can replay without a shape-changing unique pass.
            if eligible_execution(self.model, x, self.chunk_size):
                return estimate
        return estimate.for_derivatives

    def _fused_direction(self, preconditioner):
        # A fused covariance force is valid only for the standard state gradient.
        joint = getattr(preconditioner, "_direction_with_force", None)
        if joint is None or (
            getattr(self.expectation_gradient, "__func__", None) is not MCState.expectation_gradient
        ):
            return None
        return partial(
            self._precision_call,
            "derivative",
            joint,
            self.model,
            chunk_size=self.chunk_size,
            parallel=self.parallel,
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def initialize_chains(
        self, configurations: Tensor | ArrayLike, *, weights: Tensor | ArrayLike | None = None
    ) -> None:
        """Start with a reference [L], local walkers [C,L], or a weighted bank [N,L].

        Pass probabilities (e.g. squared CI coefficients) for sampling the
        bank with replacement. Only this option advances the sampler RNG.
        The first draw still performs the full cold discard.
        """
        initialize_chains(self, self.sampler, configurations, weights)

    def reset(self, *, chains: bool = False) -> None:
        """Discard model-dependent data. Optionally discard persistent chains as well."""
        self._fresh = None
        self._cached_draw = None
        if self._precision_execution is not None:
            self._precision_execution.invalidate()
        if chains:
            self.sampler_state = None
