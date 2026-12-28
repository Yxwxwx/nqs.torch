"""Multi-state variational context with explicit sampling policy, memory planning, and freezing."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from operator import index
from typing import Any, Literal

import torch

from nqs_torch._backend import is_nvidia, nvidia_arch
from nqs_torch._dispatch import spatial_tile_rows
from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch._precision.policy import PrecisionPolicy
from nqs_torch._precision.runtime import PrecisionExecution
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.hamiltonian._local_rows import _row_capacity
from nqs_torch.local_energy._action import ActionMethod
from nqs_torch.memory import (
    MemoryPolicy,
    _device_policy,
    _forward_row_bytes,
    _model_tensors,
    _optimizer_storage,
    _ordered_row_bytes,
    _proposal_tensors,
    _resource_limit,
    _storage_bytes,
)
from nqs_torch.models.multistate import (
    FrozenState,
    SharedBackboneStates,
    StateCollection,
    as_multistate,
)
from nqs_torch.sampler._multistate import (
    MeasureBatch,
    MeasureSamplerState,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
)
from nqs_torch.wavefunction import packed_spatial_order

from ._chains import initialize_chains


class MultiState:
    """Variational multi-state container owning sampling policy, RNG streams, and memory plan.

    Works uniformly for ordinary ``nn.Module``, ``NNBF``/``SpinAdaptedNNBF``, ``Transformer``,
    and ``TensorNetworkWavefunction``/``ProductWavefunction`` without branching on model type.
    """

    def __init__(
        self,
        space,
        *,
        model,
        sampling,
        n_samples: int = 1024,
        chunk_size: int | Literal["auto"] = "auto",
        seed: int = 0,
        parallel: SampleParallel = SampleParallel(),
        device=None,
        memory: MemoryPolicy | Literal["auto"] | None = "auto",
        value_dtype: torch.dtype | None = None,
        action_method: ActionMethod = "exact",
        action_threshold: float = 0.0,
        action_draws: int = 100,
        execution: str = "auto",
    ):
        self.space = space
        self.model: StateCollection | SharedBackboneStates = as_multistate(model)
        self.sampling = sampling
        self.parallel = parallel
        resolved_device = model_device(self.model, device)
        self.memory = _device_policy(memory, resolved_device)
        self.requested_chunk_size = chunk_size
        self.chunk_size = _resource_limit(
            chunk_size,
            1024,
            name="chunk_size",
            memory=self.memory or MemoryPolicy(2 << 30),
        )
        self.n_samples = index(n_samples)
        if self.n_samples < 1:
            raise ValueError("n_samples must be positive")
        if action_method not in ("exact", "semistochastic", "systematic", "direct"):
            raise ValueError(
                "action_method must be 'exact', 'semistochastic', 'systematic' or 'direct'"
            )
        self.action_method = action_method
        self.action_threshold = float(action_threshold)
        self.action_draws = index(action_draws)
        self.execution = execution

        self.device = resolved_device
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
            different = regions != parallel.broadcast_object(regions)
            if parallel.max_(torch.tensor(int(different), device=self.device)):
                raise ValueError("all ranks must agree on value precision")
        self.seed = index(seed)
        seed_rank = (self.seed + 2 * parallel.rank) % (1 << 64)
        self.sampler_rng = torch.Generator(device=resolved_device).manual_seed(seed_rank)
        self.estimator_rng = torch.Generator(device=resolved_device).manual_seed(
            (seed_rank + 1) % (1 << 64)
        )
        self.sampler_state: MeasureSamplerState | TupleSamplerState | None = None
        self._memory_plan: dict[str, Any] | None = None
        self._row_graph = None
        self._fixed_measure_batch: MeasureBatch | None = None
        self._fixed_tuple_batch: TupleBatch | None = None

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
        source_metadata: dict[str, Any] | None = None,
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
    def initialize_chains(self, configurations, *, weights=None) -> None:
        """Start NES chains from complete tuples [K,L] or [N,K,L].

        Without weights provide one tuple or one per local chain. Optional
        probabilities select entire tuples, never individual replica rows.
        """
        initialize_chains(self, self.sampling, configurations, weights, states=self.n_states)

    def value_scope(self):
        """Apply the same dense precision to sampling and operator values."""
        return nullcontext() if self._values is None else self._values.scope("value")

    def precision_report(self):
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
        self, n_sweeps: int, *, target=None, seed: int | None = None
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
            if callable(getattr(self.sampling, "warmup_tuples", None)):
                st = (
                    self.sampler_state
                    if isinstance(self.sampler_state, TupleSamplerState)
                    else None
                )
                new_st, info = self.sampling.warmup_tuples(
                    self.space,
                    self.model,
                    n_sweeps=n_sweeps,
                    generator=generator,
                    state=st,
                    parallel=self.parallel,
                    chunk_size=self.chunk_size,
                )
                self.sampler_state = new_st
                return info
            if callable(getattr(self.sampling, "warmup_measure", None)):
                st = (
                    self.sampler_state
                    if isinstance(self.sampler_state, MeasureSamplerState)
                    else None
                )
                comps = self.model if target is None else target
                new_st, info = self.sampling.warmup_measure(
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
            self._fixed_measure_batch = batch
            self._fixed_tuple_batch = None
        elif isinstance(batch, TupleBatch):
            self._fixed_tuple_batch = batch
            self._fixed_measure_batch = None
        elif batch is None:
            self._fixed_measure_batch = None
            self._fixed_tuple_batch = None
        else:
            raise TypeError("expected MeasureBatch, TupleBatch, or None")
        self._memory_plan = None

    def memory_report(self) -> dict[str, Any] | None:
        if self.memory is None:
            return None
        return {
            "requested_budget_bytes": self.memory.budget_bytes,
            "requested_chunk_size": self.requested_chunk_size,
            "plan": None if self._memory_plan is None else dict(self._memory_plan),
        }

    def prepare_memory_plan(
        self,
        H,
        *,
        references=(),
        optimizer=None,
        need_tangent: bool = False,
        atomic_step: bool = True,
        preconditioner=None,
        objective=None,
        n_samples: int | None = None,
    ) -> dict[str, Any] | None:
        """Estimate memory on this rank without invoking collectives.

        Computes stage-wise unique live storage peaks without mutating ``self`` or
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
        sampler_bytes = 0
        if self.sampler_state is not None:
            live_tensors.append(self.sampler_state.configurations)
            sampler_bytes = _storage_bytes(device, [self.sampler_state.configurations])
        resident = _storage_bytes(device, live_tensors)
        if self._values is not None:
            resident += self._values.compute_bytes

        # Include TN plan fixed bytes if present on any submodule
        tn_fixed = 0
        for mod in self.model.modules():
            tn_fixed += int(getattr(mod, "_fixed_bytes", 0))
        for ref in references:
            for mod in ref.modules():
                tn_fixed += int(getattr(mod, "_fixed_bytes", 0))

        params = [p for p in model_tensors if isinstance(p, torch.nn.Parameter) and p.requires_grad]
        opt_live, opt_lazy, opt_unknown = _optimizer_storage(optimizer, params, device)
        param_bytes = _storage_bytes(device, params)
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        update_bytes = max(param_bytes, _storage_bytes(device, grads)) + opt_live + opt_lazy

        # The transaction clones each tensor before zero_grad, including separate views
        # of one backing store. Lazy optimizer buffers do not exist at snapshot time.
        snapshot_bytes = 0
        if atomic_step:
            clones = sum(t.nbytes for t in model_tensors if t.device == device)
            clones += sum(g.nbytes for g in grads if g.device == device)
            snapshot_bytes = clones + opt_live + sampler_bytes

        k = self.n_states
        n_sites = len(self.space.dims)
        is_exact = getattr(self.sampling, "is_exact_sum", False)
        columns = getattr(objective, "physical_columns", False)
        tuples = not is_exact and (
            self._fixed_tuple_batch is not None
            or callable(getattr(self.sampling, "sample_tuples", None))
        )
        if columns and (
            self._fixed_measure_batch is not None
            or callable(getattr(self.sampling, "sample_measure", None))
        ):
            tuples = False
        sizes = tuple(p.numel() * (2 if p.is_complex() else 1) for p in params)
        n_params_scalar = sum(sizes)

        # Like the polar action, reserve complex rows unless the family promises real amplitudes.
        h_dtype = getattr(H, "dtype", torch.float64)
        is_complex_design = bool(
            getattr(h_dtype, "is_complex", False)
            or any(p.is_complex() for p in params)
            or getattr(self.model, "real_amplitudes", False) is not True
        )
        ri_factor = 2 if is_complex_design else 1
        marginal = getattr(objective, "born_estimator", None) == "marginal"
        effective_n_samples = self.n_samples if n_samples is None else index(n_samples)
        if effective_n_samples < 1:
            raise ValueError("n_samples must be positive")
        batch = self._fixed_tuple_batch if tuples else self._fixed_measure_batch
        if batch is None:
            total = self.space.index.dimension if is_exact else effective_n_samples
            _, local_rows = self.parallel.partition(total)
        else:
            local_rows = len(batch.configurations)
        if is_exact:
            physical_eval_rows_local = local_rows
            # Keep the per-step workspace limit local to this state. Never
            # ratchet down a shared ExactSum sampler's own enumeration cap.
            sample_bytes = local_rows * (8 * n_sites + max(128, 32 * k)) + 64 * k * k
            design_rows_local = ri_factor * local_rows * k
            design_unit_rows = local_rows
            design_cols_per_unit = k
        elif tuples:
            local_tuples = local_rows
            physical_eval_rows_local = local_tuples * k
            sample_bytes = local_tuples * (8 * k * n_sites + 64 * k * k + 64)
            if getattr(objective, "root_weights", None) is not None:
                sample_bytes += 96 * local_tuples * k * k
            # MC NES scalar determinant derivative produces B (real) or 2B (complex) residual rows,
            # whereas physical forward evaluation visits B * K configurations.
            design_rows_local = ri_factor * local_tuples
            design_unit_rows = local_tuples
            design_cols_per_unit = 1
            if marginal:
                design_unit_rows = physical_eval_rows_local
                design_cols_per_unit = k
                design_rows_local = ri_factor * physical_eval_rows_local * k
                sample_bytes += 256 * (1 + local_tuples) * k * k
                if getattr(objective, "adaptive_draws", False):
                    # Reordered configurations, permutation, sort scratch and restored action.
                    sample_bytes += physical_eval_rows_local * (8 * n_sites + 16 * k + 96)
                if k**4 <= (1 << 16):
                    sample_bytes += 256 * k**4 + 96 * local_tuples * k**3
        else:
            physical_eval_rows_local = local_rows
            n_ref = len(references)
            sample_bytes = local_rows * (8 * n_sites + 16 * (2 + n_ref) + 64)
            design_rows_local = ri_factor * local_rows
            design_unit_rows = local_rows
            design_cols_per_unit = 1

        if columns and objective is not None:
            if tuples:
                raise TypeError("a physical-column objective cannot use tuple sampling")
            if not is_exact and objective.sampling == "independent":
                physical_eval_rows_local *= k
            design_cols_per_unit = k
            design_unit_rows = physical_eval_rows_local
            spin_dtype = getattr(getattr(objective, "spin_operator", None), "dtype", torch.float64)
            is_complex_design = is_complex_design or getattr(spin_dtype, "is_complex", False)
            ri_factor = 2 if is_complex_design else 1
            design_rows_local = ri_factor * design_unit_rows * k
            sample_bytes = design_unit_rows * (8 * n_sites + 256 * k + 96) + 256 * k * k
            if not is_exact:
                chains = getattr(self.sampling, "n_chains", 0)
                sample_bytes += (
                    (1 + (k if objective.sampling == "independent" else 0))
                    * chains
                    * (16 * n_sites + 64)
                )

        # Hamiltonian connection buffers & neighbor amplitudes per chunk row
        raw_cap = _row_capacity(H)
        try:
            row_cap = int(raw_cap) if raw_cap is not None else max(1, n_sites)
        except (TypeError, ValueError):
            row_cap = max(1, n_sites)
        h_conn_row_bytes = max(1, row_cap) * (8 * n_sites + 16 + 16 * k)

        persistent = resident + tn_fixed + snapshot_bytes + update_bytes
        limit = self.memory._limit(device, resident, reuse_segments=True)
        workspace = limit - persistent - sample_bytes

        # The module walk already accounts for every head's forward layers.
        forward_row_bytes = 4 * _forward_row_bytes(self.model, n_sites) + 64 * k
        row_bytes = k * forward_row_bytes + h_conn_row_bytes
        tuned_inference = self.memory.tune and self.execution == "auto" and device.type == "cuda"
        cap = _resource_limit(
            self.requested_chunk_size, 1024, name="chunk_size", memory=self.memory
        )
        graph_bytes = 0
        if (
            tuned_inference
            and self._values is None
            and is_nvidia(device)
            and type(self.sampling) is NESMetropolis
            and self.sampling.mode == "born"
            and getattr(self.model, "cuda_graph_safe", False) is True
            and self.sampling.n_chains <= min(cap, 1024)
        ):
            # Account for the retained pool alongside all later training phases.
            # Hold tuple, trial, LU and duplicate-row buffers during graph replay.
            proposal_bytes = 8 * (6 * k * n_sites + 6 * k * k + 3 * k**3 + 32)
            requested = (32 << 20) + self.sampling.n_chains * (forward_row_bytes + proposal_bytes)
            if (
                requested <= workspace // 16
                and workspace - requested >= row_bytes * self.sampling.n_chains
            ):
                graph_bytes = requested
                workspace -= requested
                persistent += requested
        if workspace < row_bytes:
            raise MemoryError(
                f"MultiState memory budget {limit} bytes cannot hold resident models, "
                f"references, snapshot, optimizer, and sample buffers "
                f"({persistent + sample_bytes} bytes) plus one work row ({row_bytes} bytes)"
            )
        chunk = min(cap, workspace // row_bytes)
        neighbor_chunk = chunk
        spatial_rows = 0
        action_row_bytes = min(chunk, physical_eval_rows_local) * h_conn_row_bytes
        if self.requested_chunk_size == "auto" and tuned_inference and raw_cap is not None:
            # Connections scale with bra rows, while forward scratch scales with
            # unique kets. Keep their overlapping workspaces separate.
            capacity = (workspace - action_row_bytes) // forward_row_bytes
            max_kets = min(chunk, physical_eval_rows_local) * (1 + row_cap)
            # Size the packed event window before tuning the forward tile.
            bound = 8192
            if (
                k > 1
                and is_nvidia(device)
                and self.action_method in ("semistochastic", "systematic")
            ):
                bound = max(bound, min(32768, capacity // 2))
                # Avoid splitting a shared encoding again inside each column.
                if (
                    spatial_tile_rows(device)
                    and not torch.are_deterministic_algorithms_enabled()
                    and packed_spatial_order(self.model) is not None
                ):
                    spatial_rows = max_kets
            neighbor_chunk = max(chunk, min(bound, max_kets, capacity))

        action_bytes = action_row_bytes + neighbor_chunk * forward_row_bytes
        neighbor_workspace = None
        neighbor_extra = 0
        if tuned_inference:
            exact = self.action_method == "exact" or self.action_threshold <= 0
            neighbor_workspace = max(0, workspace - action_bytes) // (3 if exact else 2)
            # Keep the packed event budget (and therefore RNG blocks) unchanged.
            if not exact and spatial_rows > neighbor_chunk:
                # StateCollection evaluates heads in sequence. Only the shared inputs,
                # completed log columns and the largest head's activations overlap.
                row = forward_row_bytes
                available = workspace - action_row_bytes - neighbor_workspace
                lend = tuples and nvidia_arch(device) == (8, 9)
                ordered_row = 0
                if type(self.model) is StateCollection and (heads := self.model.state_columns()):
                    ordered_row = _ordered_row_bytes(heads, n_sites) if lend else 0
                    if ordered_row:
                        # Preserve room for retention, cross-rank sorting and indexed LU.
                        available = min(available, (workspace - action_row_bytes) // 3)
                        row = ordered_row + 64 * k
                    else:
                        row = 4 * max(_forward_row_bytes(h, n_sites) for h in heads) + 64 * k
                capacity = min(spatial_rows, available // row)
                target = spatial_tile_rows(
                    device, min(capacity, spatial_rows // 4), ordered=ordered_row > 0
                )
                if target and min(target, spatial_rows) <= capacity:
                    neighbor_chunk = max(neighbor_chunk, min(target, spatial_rows))
                    action_bytes = max(action_bytes, action_row_bytes + neighbor_chunk * row)
                if lend and neighbor_chunk <= capacity:
                    # The sequential value pass can reuse space after fixing the draw partition.
                    action_bytes = action_row_bytes + neighbor_chunk * row
                    neighbor_extra = workspace - action_bytes - neighbor_workspace

        # 3) Design-matrix & solver stage peak (pre-allocated X + vmap(jacrev) chunk buffers + solver)
        prec_name = None if preconditioner is None else type(preconditioner).__name__
        estimate = getattr(preconditioner, "tangent_workspace", None)
        mode, solver_extra_bytes = None, 0
        if need_tangent and estimate is not None:
            mode, extra = estimate(sizes, design_rows_local, design_unit_rows, self.parallel.size)
            solver_extra_bytes = index(extra)
            if mode not in ("dense", "bounded", "matrix_free") or solver_extra_bytes < 0:
                raise ValueError("invalid tangent_workspace mode or byte count")
        materializes_design = need_tangent and mode != "matrix_free"
        estimated_design_bytes = (
            design_rows_local * n_params_scalar * 8 if materializes_design else 0
        )
        chunk_units = min(max(1, chunk), max(1, design_unit_rows)) if materializes_design else 0
        # Account for vmap(jacrev) comps + j_raw + scaled chunk temporary (~3x single chunk)
        chunk_temp_bytes = (
            3
            * chunk_units
            * design_cols_per_unit
            * n_params_scalar
            * (16 if is_complex_design else 8)
            if materializes_design
            else 0
        )
        proj_temp_bytes = (
            (k * k * n_params_scalar * (16 if is_complex_design else 8))
            if (
                materializes_design
                and (marginal or is_exact or getattr(objective, "physical_columns", False))
            )
            else (n_params_scalar * (16 if is_complex_design else 8) if materializes_design else 0)
        )
        design_construction_peak_bytes = (
            estimated_design_bytes + chunk_temp_bytes + proj_temp_bytes
            if materializes_design
            else 0
        )
        # Once the action has completed, a replicated solve can reuse its
        # event workspace for local factors until the Gram exchange.
        factor_workspace = 0
        if (
            marginal
            and neighbor_workspace
            and preconditioner is not None
            and getattr(preconditioner, "_replicated_tangent", False)
        ):
            cap = preconditioner.memory_budget_bytes
            available = workspace if cap in (None, "auto") else min(workspace, cap)
            factor_workspace = min(neighbor_workspace, max(0, available - solver_extra_bytes))

        stage_objective_bytes = (
            resident
            + opt_live
            + graph_bytes
            + tn_fixed
            + snapshot_bytes
            + sample_bytes
            + action_bytes
            + (neighbor_workspace or 0)
            + neighbor_extra
        )
        stage_solver_bytes = (
            resident
            + opt_live
            + graph_bytes
            + tn_fixed
            + snapshot_bytes
            + sample_bytes
            + design_construction_peak_bytes
            + solver_extra_bytes
        )
        minsr_bounded = mode == "bounded" and stage_solver_bytes > limit
        if minsr_bounded:
            # The tangent solver selects a rank-consistent block or implicit solve
            # using the actual realified rows and its live budget.
            stage_solver_bytes = limit
        stage_update_bytes = persistent
        planned_peak_bytes = max(stage_objective_bytes, stage_solver_bytes, stage_update_bytes)

        if mode in ("dense", "matrix_free"):
            min_solver_req = design_construction_peak_bytes + solver_extra_bytes
            if min_solver_req > workspace:
                raise MemoryError(
                    f"{prec_name} design construction and solver workspace requires about "
                    f"{min_solver_req} bytes (X={estimated_design_bytes}, chunk_tmp={chunk_temp_bytes}, "
                    f"proj_tmp={proj_temp_bytes}, solver={solver_extra_bytes}); "
                    f"available workspace {workspace} bytes under budget {limit}"
                )

        return {
            "effective_budget_bytes": limit,
            "sampler_graph_bytes": graph_bytes,
            "resident_bytes": resident,
            "tn_fixed_bytes": tn_fixed,
            "snapshot_bytes": snapshot_bytes,
            "optimizer_bytes": opt_live + opt_lazy,
            "optimizer_initial_state_bytes": opt_lazy,
            "optimizer_workspace_unknown": opt_unknown,
            "sample_and_matrix_bytes": sample_bytes,
            "hamiltonian_row_bytes": h_conn_row_bytes,
            "physical_eval_rows_local": physical_eval_rows_local,
            "design_rows_local": design_rows_local,
            "is_complex_design": is_complex_design,
            "estimated_design_bytes": estimated_design_bytes,
            "design_construction_peak_bytes": design_construction_peak_bytes,
            "solver_extra_bytes": solver_extra_bytes,
            "minsr_bounded_planning": minsr_bounded,
            "stage_peaks_bytes": {
                "objective": stage_objective_bytes,
                "design_and_solver": stage_solver_bytes,
                "update": stage_update_bytes,
            },
            "planned_peak_bytes": planned_peak_bytes,
            "workspace_bytes": workspace,
            "local_solver_budget_bytes": max(0, workspace),
            "solver_budget_bytes": max(0, workspace),
            "chunk_size": chunk,
            "neighbor_chunk_size": neighbor_chunk,
            "neighbor_workspace_bytes": neighbor_workspace,
            "neighbor_extra_bytes": neighbor_extra,
            "factor_workspace_bytes": factor_workspace,
            "n_states": k,
            "n_references": len(references),
            "need_tangent": need_tangent,
            "atomic_step": atomic_step,
            "preconditioner": prec_name,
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
        if not plan["sampler_graph_bytes"]:
            self._row_graph = None
        elif self._row_graph is None:
            from nqs_torch._kernels.native.cuda.sampler_graph import RowAmplitudeGraph

            self._row_graph = RowAmplitudeGraph()
        self._memory_plan = plan
        return self._memory_plan

    def plan_memory(
        self,
        H,
        *,
        references=(),
        optimizer=None,
        need_tangent: bool = False,
        atomic_step: bool = True,
        preconditioner=None,
        objective=None,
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

    def draw_physical_batch(self, target_components) -> tuple[MeasureBatch, bool]:
        """Draw a physical [B, L] MeasureBatch from ExactSum, GuidedMixture, or fixed batch."""
        if self._fixed_measure_batch is not None:
            return self._fixed_measure_batch, False
        from nqs_torch.gradient._amplitude import RealParameterLayout

        rev = RealParameterLayout(self.model).version_signature()
        if getattr(self.sampling, "is_exact_sum", False):
            x = self.sampling.configurations(self.space, device=self.device, parallel=self.parallel)
            batch = MeasureBatch(
                configurations=x,
                log_measure=torch.zeros(len(x), dtype=torch.float64, device=self.device),
                guide_identity="ExactSum",
                model_revision=rev,
                n_draws_local=len(x),
                n_draws_global=self.space.index.dimension,
            )
            return batch, True
        if callable(getattr(self.sampling, "sample_measure", None)):
            _, local_n = self.parallel.partition(self.n_samples)
            st = self.sampler_state if isinstance(self.sampler_state, MeasureSamplerState) else None
            with self.value_scope():
                batch, new_st = self.sampling.sample_measure(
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

    def draw_tuple_batch(self) -> TupleBatch:
        """Draw an NES [B, K, L] TupleBatch from NESMetropolis or fixed tuple batch."""
        if self._fixed_tuple_batch is not None:
            return self._fixed_tuple_batch
        from nqs_torch.gradient._amplitude import RealParameterLayout

        rev = RealParameterLayout(self.model).version_signature()
        if callable(getattr(self.sampling, "sample_tuples", None)):
            _, local_n = self.parallel.partition(self.n_samples)
            st = self.sampler_state if isinstance(self.sampler_state, TupleSamplerState) else None
            options: dict[str, Any] = {}
            if self._row_graph is not None and type(self.sampling) is NESMetropolis:
                options["_row_graph"] = self._row_graph
            with self.value_scope():
                batch, new_st = self.sampling.sample_tuples(
                    self.space,
                    self.model,
                    n_tuples=local_n,
                    generator=self.sampler_rng,
                    state=st,
                    parallel=self.parallel,
                    chunk_size=self.chunk_size,
                    **options,
                )
            batch = replace(batch, model_revision=rev)
            self.sampler_state = new_st
            return batch
        raise TypeError(
            f"sampling policy {type(self.sampling).__name__} does not provide NES TupleBatch sampling; "
            "use ExactSum or NESMetropolis"
        )
