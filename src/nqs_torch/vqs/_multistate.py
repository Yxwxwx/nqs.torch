"""Multi-state variational context with explicit sampling policy, memory planning, and freezing."""

from __future__ import annotations

from dataclasses import replace
from operator import index
from typing import Any, Literal

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch._precision.failure import before_collective, coordination_scope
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
    GuidedMixture,
    MeasureBatch,
    MeasureSamplerState,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
)

from ._chains import initialize_chains


def _ipi_replicated_bytes(rows, parameters):
    # Global realified channels, horizontal projection, SVD, lift and candidate fit.
    return 8 * (20 * rows * parameters + 12 * min(rows, parameters) ** 2 + 8 * (rows + parameters))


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
        action_method: ActionMethod = "exact",
        action_threshold: float = 0.0,
        action_draws: int = 100,
        execution: str = "auto",
    ):
        self.space = space
        self.model: StateCollection | SharedBackboneStates = as_multistate(model)
        self.sampling = sampling
        self.parallel = parallel
        resolved_device = model_device(self.model) if device is None else torch.device(device)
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
        if action_method not in ("exact", "semistochastic", "direct"):
            raise ValueError("action_method must be 'exact', 'semistochastic' or 'direct'")
        self.action_method = action_method
        self.action_threshold = float(action_threshold)
        self.action_draws = index(action_draws)
        self.execution = execution

        self.device = resolved_device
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

    def reset(self, *, chains: bool = False) -> None:
        """Clear transient plans and optionally reset persistent MCMC chains."""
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
        with coordination_scope(self.parallel, self.device):
            generator = self.sampler_rng
            if seed is not None:
                generator = before_collective(
                    lambda: torch.Generator(device=self.device).manual_seed(
                        (index(seed) + 2 * self.parallel.rank) % (1 << 64)
                    )
                )
            if isinstance(self.sampling, NESMetropolis) or hasattr(self.sampling, "warmup_tuples"):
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
            if isinstance(self.sampling, GuidedMixture) or hasattr(self.sampling, "warmup_measure"):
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
        sampler_bytes = 0
        if self.sampler_state is not None:
            live_tensors.append(self.sampler_state.configurations)
            sampler_bytes = _storage_bytes(device, [self.sampler_state.configurations])
        resident = _storage_bytes(device, live_tensors)

        # Include TN plan fixed bytes if present on any submodule
        tn_fixed = 0
        for mod in self.model.modules():
            tn_fixed += int(getattr(mod, "_fixed_bytes", 0))
        for ref in references:
            for mod in ref.modules():
                tn_fixed += int(getattr(mod, "_fixed_bytes", 0))

        params = [p for p in model_tensors if isinstance(p, torch.nn.Parameter) and p.requires_grad]
        opt_bytes, opt_unknown = _optimizer_storage(optimizer, params, device)
        param_bytes = _storage_bytes(device, params)
        model_bytes = _storage_bytes(device, model_tensors)
        # Estimate initial optimizer state creation if state dict is currently empty
        opt_initial_state_bytes = 0
        if optimizer is not None and opt_bytes == 0 and param_bytes > 0:
            opt_name = type(optimizer).__name__.lower()
            if "adam" in opt_name or "rmsprop" in opt_name:
                opt_initial_state_bytes = 2 * param_bytes
            elif "sgd" in opt_name and any(
                g.get("momentum", 0.0) != 0.0 for g in getattr(optimizer, "param_groups", ())
            ):
                opt_initial_state_bytes = param_bytes
        effective_opt_bytes = opt_bytes + opt_initial_state_bytes
        # Gradients + optimizer live buffers during update stage
        update_bytes = param_bytes + effective_opt_bytes

        # 2) Transaction snapshot unique clones when atomic_step is enabled
        snapshot_bytes = (model_bytes + opt_bytes + sampler_bytes) if atomic_step else 0

        k = self.n_states
        n_sites = len(self.space.dims)
        channels = getattr(objective, "residual_channels", None)
        block_channels = getattr(objective, "channels_per_state", None)
        if block_channels is not None:
            channels = k * block_channels
        fixed = self._fixed_measure_batch
        is_exact = fixed is None and getattr(self.sampling, "is_exact_sum", False)
        n_params_scalar = sum(p.numel() * (2 if p.is_complex() else 1) for p in params)

        # Detect real vs complex residual layout from H and model parameters/attributes
        h_dtype = getattr(H, "dtype", torch.float64)
        is_complex_design = bool(
            getattr(h_dtype, "is_complex", False)
            or any(p.is_complex() for p in params)
            or any(
                getattr(m, "complex_phase", False)
                or getattr(m, "phase", None) is not None
                or getattr(m, "phase_model", None) is not None
                for m in self.model.modules()
            )
        )
        # Real parameters do not imply that the wavefunction has a real output.
        if channels is not None:
            # A physical amplitude Jacobian has one real channel when both
            # the model and operator explicitly guarantee a real representation.
            real_ipi = (
                getattr(objective, "ipi_method", None) == "projected"
                and getattr(self.model, "real_amplitudes", False) is True
                and getattr(H, "dtype", None) == torch.float64
            )
            is_complex_design = is_complex_design or not real_ipi
        ri_factor = 2 if is_complex_design else 1
        is_nes_obj = block_channels is None and (
            (objective is not None and type(objective).__name__ == "NES")
            or isinstance(self.sampling, NESMetropolis)
            or k > 1
        )

        effective_n_samples = self.n_samples if n_samples is None else index(n_samples)
        if effective_n_samples < 1:
            raise ValueError("n_samples must be positive")
        if fixed is not None:
            local_rows = len(fixed.configurations)
            physical_eval_rows_local = design_unit_rows = local_rows
            design_cols_per_unit = 1
            design_rows_local = ri_factor * local_rows
            sample_bytes = (
                _storage_bytes(
                    device, [v for v in vars(fixed).values() if isinstance(v, torch.Tensor)]
                )
                + 128 * local_rows
            )
        elif is_exact:
            dim = self.space.index.dimension
            _, local_rows = self.parallel.partition(dim)
            physical_eval_rows_local = local_rows
            # Keep the per-step workspace limit local to this state. Never
            # ratchet down a shared ExactSum sampler's own enumeration cap.
            sample_bytes = local_rows * (8 * n_sites + max(128, 32 * k)) + 64 * k * k
            design_rows_local = ri_factor * local_rows * (k if is_nes_obj else 1)
            design_unit_rows = local_rows
            design_cols_per_unit = k if is_nes_obj else 1
        elif isinstance(self.sampling, NESMetropolis):
            if self._fixed_tuple_batch is None:
                _, local_tuples = self.parallel.partition(effective_n_samples)
            else:
                local_tuples = len(self._fixed_tuple_batch.configurations)
            physical_eval_rows_local = local_tuples * k
            sample_bytes = local_tuples * (8 * k * n_sites + 64 * k * k + 64)
            # MC NES scalar determinant derivative produces B (real) or 2B (complex) residual rows,
            # whereas physical forward evaluation visits B * K configurations.
            design_rows_local = ri_factor * local_tuples
            design_unit_rows = local_tuples
            design_cols_per_unit = 1
        else:
            _, local_rows = self.parallel.partition(effective_n_samples)
            physical_eval_rows_local = local_rows
            n_ref = len(references)
            sample_bytes = local_rows * (8 * n_sites + 16 * (2 + n_ref) + 64)
            design_rows_local = ri_factor * local_rows
            design_unit_rows = local_rows
            design_cols_per_unit = 1

        # Hamiltonian connection buffers & neighbor amplitudes per chunk row
        raw_cap = _row_capacity(H)
        try:
            row_cap = int(raw_cap) if raw_cap is not None else max(1, n_sites)
        except (TypeError, ValueError):
            row_cap = max(1, n_sites)
        h_conn_row_bytes = max(1, row_cap) * (8 * n_sites + 16 + 16 * k)

        if channels is not None:
            design_rows_local *= channels
            design_cols_per_unit *= channels
            # CSR edges, unpacked targets, unique keys, inverse maps and polar gauges.
            h_conn_row_bytes = (1 + row_cap) * (32 * n_sites + 256)
            # Physical moments, projection, realification, cross-rank support and AD vectors.
            sample_bytes += physical_eval_rows_local * (
                384 + 128 * channels + 32 * n_sites * self.parallel.size
            )
            sample_bytes += 8 * n_params_scalar * (12 if need_tangent else 5)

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
            and is_nvidia(device)
            and type(self.sampling) is NESMetropolis
            and self.sampling.mode == "born"
            and getattr(self.model, "cuda_graph_safe", False) is True
            and self.sampling.n_chains <= min(cap, 1024)
        ):
            # Account for the retained pool alongside all later training phases.
            requested = (32 << 20) + self.sampling.n_chains * forward_row_bytes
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
        ket_cap = cap
        if channels is not None:
            cap = min(cap, max(1, physical_eval_rows_local))
            cap = min(cap, max(1, workspace // (2 * row_bytes)))
        chunk = min(cap, workspace // row_bytes)
        neighbor_chunk = chunk
        action_row_bytes = min(chunk, physical_eval_rows_local) * h_conn_row_bytes
        if channels is not None:
            # A short center batch may touch thousands of distinct kets. Limit
            # AD tiles by the requested cap and available scratch, not by B.
            # Block trace contracts ket cotangents before each VJP. It never
            # materializes a ket-by-parameter Jacobian, even for an explicit design.
            per_ket_jacobian = need_tangent and block_channels is None
            bytes_per_ket = forward_row_bytes + (64 * n_params_scalar if per_ket_jacobian else 0)
            room = (workspace - action_row_bytes) // (2 * bytes_per_ket)
            neighbor_chunk = max(chunk, min(ket_cap, chunk * (1 + row_cap), room))
        elif self.requested_chunk_size == "auto" and tuned_inference and raw_cap is not None:
            # Connections scale with bra rows, while forward scratch scales with
            # unique kets. Keep their overlapping workspaces separate.
            capacity = (workspace - action_row_bytes) // forward_row_bytes
            # Larger batches amortize multi-column forwards. Retain at least
            # half of any extra workspace for packed events and inverse maps.
            bound = 8192
            if k > 1 and is_nvidia(device) and self.action_method == "semistochastic":
                bound = max(bound, min(32768, capacity // 2))
            neighbor_chunk = max(
                chunk, min(bound, min(chunk, physical_eval_rows_local) * (1 + row_cap), capacity)
            )

        # 3) Design-matrix & solver stage peak (pre-allocated X + vmap(jacrev) chunk buffers + solver)
        prec_name = None if preconditioner is None else type(preconditioner).__name__
        materializes_design = bool(need_tangent and prec_name != "MatrixFreeSR")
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
            if (materializes_design and is_exact and is_nes_obj)
            else (n_params_scalar * (16 if is_complex_design else 8) if materializes_design else 0)
        )
        design_construction_peak_bytes = (
            estimated_design_bytes + chunk_temp_bytes + proj_temp_bytes
            if materializes_design
            else 0
        )
        if channels is not None and materializes_design:
            design_construction_peak_bytes = (
                48 * design_rows_local + (64 * neighbor_chunk if block_channels is None else 0) + 32
            ) * n_params_scalar
        global_design_rows = design_rows_local * max(1, self.parallel.size)
        solver_extra_bytes = 0
        if prec_name == "SR":
            solver_extra_bytes = 24 * n_params_scalar * n_params_scalar
        elif prec_name == "MinSR":
            gram_storage = getattr(preconditioner, "gram_storage", "auto")
            solver_kind = getattr(preconditioner, "solver", "cholesky")
            if gram_storage == "replicated" or (
                gram_storage == "auto" and solver_kind == "cholesky"
            ):
                solver_extra_bytes = 24 * global_design_rows * global_design_rows
            elif gram_storage == "sharded":
                solver_extra_bytes = 24 * design_rows_local * global_design_rows
            else:
                # gram_storage="auto" with CG/auto can fall back to implicit dual (zero R x R Gram)
                solver_extra_bytes = 0

        ipi_workspace = 0
        if need_tangent and getattr(objective, "ipi_method", None) == "projected":
            # Replicated T and B, both raw channels, TSQR, reduced SVD, lift,
            # candidate map and the live derivative of a unique ket tile.
            n, p = design_rows_local, n_params_scalar
            ket_bound = chunk * (1 + row_cap)
            # The set of unique neighbors cannot exceed the sector, even for MC.
            sector = getattr(getattr(self.space, "index", None), "dimension", None)
            if sector is not None and raw_cap is not None:
                ket_bound = min(ket_bound, sector)
            module = getattr(self.model, "module", None)
            if hasattr(module, "amplitude_jacobian_factors") and ket_bound * p * 8 > 128 << 20:
                # Tiled affine HJ, sparse edge permutation and retained sampled guard.
                guard = getattr(preconditioner, "guard_rows", None) or 0
                ket_workspace = (512 << 20) + 128 * ket_bound + 16 * p * (guard + chunk)
            elif hasattr(module, "amplitude_jacobian_blocks"):
                # A streamed layer contains at most p real columns, one head at a time.
                ket_workspace = 32 * ket_bound * p + 16 * chunk * ket_bound
            else:
                ket_workspace = 64 * k * ket_bound * p
            # Cross-rank counts are available only after the coordinated preflight.
            ipi_workspace = _ipi_replicated_bytes(n, p) + ket_workspace + (16 << 20)
            solver_extra_bytes += ipi_workspace

        action_bytes = action_row_bytes + neighbor_chunk * forward_row_bytes
        neighbor_workspace = None
        if channels is not None:
            # Keep AD activations and one live sparse block outside the solver budget.
            if raw_cap is None:
                # Generic providers can have many more targets than sites.
                slack = max(0, workspace - action_bytes)
                reserve = min(slack // 4, 64 << 20)
                action_row_bytes += reserve
                action_bytes += reserve
            neighbor_workspace = action_row_bytes
            workspace -= action_bytes
        elif tuned_inference:
            exact = self.action_method == "exact" or self.action_threshold <= 0
            neighbor_workspace = max(0, workspace - action_bytes) // (3 if exact else 2)
        stage_objective_bytes = (
            resident
            + graph_bytes
            + tn_fixed
            + snapshot_bytes
            + sample_bytes
            + action_bytes
            + ((neighbor_workspace or 0) if channels is None else 0)
        )
        stage_solver_bytes = (
            resident
            + graph_bytes
            + tn_fixed
            + snapshot_bytes
            + sample_bytes
            + design_construction_peak_bytes
            + (action_bytes if channels is not None else 0)
            + solver_extra_bytes
        )
        minsr_bounded = prec_name == "MinSR" and stage_solver_bytes > limit
        if minsr_bounded:
            # The tangent solver selects a rank-consistent block or implicit solve
            # using the actual realified rows and its live budget.
            stage_solver_bytes = limit
        stage_update_bytes = persistent
        planned_peak_bytes = max(stage_objective_bytes, stage_solver_bytes, stage_update_bytes)

        if ipi_workspace or (materializes_design and prec_name == "SR"):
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
            "optimizer_bytes": opt_bytes,
            "optimizer_initial_state_bytes": opt_initial_state_bytes,
            "optimizer_workspace_unknown": opt_unknown,
            "sample_and_matrix_bytes": sample_bytes,
            "hamiltonian_row_bytes": h_conn_row_bytes,
            "physical_eval_rows_local": physical_eval_rows_local,
            "residual_channels": channels,
            "design_rows_local": design_rows_local,
            "is_complex_design": is_complex_design,
            "estimated_design_bytes": estimated_design_bytes,
            "design_construction_peak_bytes": design_construction_peak_bytes,
            "solver_extra_bytes": solver_extra_bytes,
            "ipi_workspace_bytes": ipi_workspace,
            "ipi_parameters": n_params_scalar if ipi_workspace else 0,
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
        if plan.get("residual_channels") is not None:
            counts = self.parallel.row_counts(plan["design_rows_local"], self.device)
            plan["design_rows_global_bound"] = sum(counts)
            if plan["ipi_workspace_bytes"] and self.parallel.size > 1:
                p = plan["ipi_parameters"]
                extra = _ipi_replicated_bytes(sum(counts), p) - _ipi_replicated_bytes(
                    plan["design_rows_local"], p
                )
                for key in ("ipi_workspace_bytes", "solver_extra_bytes"):
                    plan[key] += extra
                peaks = dict(plan["stage_peaks_bytes"])
                peaks["design_and_solver"] += extra
                plan.update(stage_peaks_bytes=peaks, planned_peak_bytes=max(peaks.values()))
                need = plan["design_construction_peak_bytes"] + plan["solver_extra_bytes"]
                largest = self.parallel.max_(
                    torch.tensor(need, device=self.device, dtype=torch.long)
                )
                if int(largest) > solver_budget:
                    raise MemoryError("replicated IPI design exceeds the shared budget")
            if plan["preconditioner"] == "MinSR":
                plan["replicated_gram_peak_bytes"] = 24 * sum(counts) ** 2
                plan["minsr_bounded_planning"] |= plan["replicated_gram_peak_bytes"] > solver_budget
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
        if isinstance(self.sampling, GuidedMixture) or hasattr(self.sampling, "sample_measure"):
            _, local_n = self.parallel.partition(self.n_samples)
            st = self.sampler_state if isinstance(self.sampler_state, MeasureSamplerState) else None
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
        if isinstance(self.sampling, NESMetropolis) or hasattr(self.sampling, "sample_tuples"):
            _, local_n = self.parallel.partition(self.n_samples)
            st = self.sampler_state if isinstance(self.sampler_state, TupleSamplerState) else None
            options: dict[str, Any] = {}
            if self._row_graph is not None and type(self.sampling) is NESMetropolis:
                options["_row_graph"] = self._row_graph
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
