"""Multi-state variational context with explicit sampling policy, memory planning, and freezing."""

from __future__ import annotations

from dataclasses import replace
from operator import index
from typing import Any, Literal

import torch

from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.memory import (
    MemoryPolicy,
    _forward_row_bytes,
    _model_tensors,
    _optimizer_storage,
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
        memory: MemoryPolicy | None = None,
        action_method: Literal["exact", "semistochastic"] = "exact",
        action_threshold: float = 0.0,
        action_draws: int = 100,
        execution: str = "auto",
    ):
        self.space = space
        self.model: StateCollection | SharedBackboneStates = as_multistate(model)
        self.sampling = sampling
        self.parallel = parallel
        self.memory = memory
        self.requested_chunk_size = chunk_size
        self.chunk_size = _resource_limit(
            chunk_size,
            1024,
            name="chunk_size",
            memory=memory if memory is not None else MemoryPolicy(2 << 30),
        )
        self.n_samples = index(n_samples)
        if self.n_samples < 1:
            raise ValueError("n_samples must be positive")
        if action_method not in ("exact", "semistochastic"):
            raise ValueError("action_method must be 'exact' or 'semistochastic'")
        self.action_method = action_method
        self.action_threshold = float(action_threshold)
        self.action_draws = index(action_draws)
        self.execution = execution

        resolved_device = model_device(self.model) if device is None else torch.device(device)
        self.device = resolved_device
        self.seed = index(seed)
        seed_rank = (self.seed + 2 * parallel.rank) % (1 << 64)
        self.sampler_rng = torch.Generator(device=resolved_device).manual_seed(seed_rank)
        self.estimator_rng = torch.Generator(device=resolved_device).manual_seed(
            (seed_rank + 1) % (1 << 64)
        )
        self.sampler_state: MeasureSamplerState | TupleSamplerState | None = None
        self._memory_plan: dict[str, Any] | None = None
        self._fixed_measure_batch: MeasureBatch | None = None
        self._fixed_tuple_batch: TupleBatch | None = None

    @property
    def n_states(self) -> int:
        return self.model.n_states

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

    def reset(self, *, chains: bool = False) -> None:
        """Clear transient plans and optionally reset persistent MCMC chains."""
        if chains:
            self.sampler_state = None
        self._fixed_measure_batch = None
        self._fixed_tuple_batch = None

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

    def memory_report(self) -> dict[str, Any] | None:
        if self.memory is None:
            return None
        return {
            "requested_budget_bytes": self.memory.budget_bytes,
            "requested_chunk_size": self.requested_chunk_size,
            "plan": None if self._memory_plan is None else dict(self._memory_plan),
        }

    def plan_memory(
        self,
        H,
        *,
        references=(),
        optimizer=None,
        need_tangent: bool = False,
    ) -> dict[str, Any] | None:
        """Account for all live candidate states, frozen refs, optimizer, Phi/B, and derivative buffers."""
        if self.memory is None:
            return None
        device = self.device
        # Deduplicate ALL live backing storages across candidate states, frozen references, and chains
        live_tensors: list[torch.Tensor | None] = list(_model_tensors(self.model))
        for ref in references:
            live_tensors.extend(_model_tensors(ref))
        if self.sampler_state is not None:
            live_tensors.append(self.sampler_state.configurations)
        resident = _storage_bytes(device, live_tensors)

        # Include TN plan fixed bytes if present on any submodule
        tn_fixed = 0
        for mod in self.model.modules():
            tn_fixed += int(getattr(mod, "_fixed_bytes", 0))
        for ref in references:
            for mod in ref.modules():
                tn_fixed += int(getattr(mod, "_fixed_bytes", 0))

        params = [
            p
            for p in _model_tensors(self.model)
            if isinstance(p, torch.nn.Parameter) and p.requires_grad
        ]
        opt_bytes, opt_unknown = _optimizer_storage(optimizer, params, device)
        param_bytes = _storage_bytes(device, params)
        update_bytes = 2 * param_bytes + opt_bytes

        k = self.n_states
        n_sites = len(self.space.dims)
        is_exact = getattr(self.sampling, "is_exact_sum", False)
        n_params_scalar = sum(p.numel() * (2 if p.is_complex() else 1) for p in params)
        if is_exact:
            dim = self.space.index.dimension
            _, local_rows = self.parallel.partition(dim)
            # Physical D x K amplitude + H*Psi + S/H matrices
            sample_bytes = local_rows * (8 * n_sites + 32 * k) + 64 * k * k
            design_rows_local = 2 * local_rows * k
        elif isinstance(self.sampling, NESMetropolis):
            _, local_tuples = self.parallel.partition(self.n_samples)
            # [B, K, L] int64 + simultaneous Phi, B, LU/cofactor [B, K, K] complex128 (4 copies x 16 B K^2)
            sample_bytes = local_tuples * (8 * k * n_sites + 64 * k * k + 64)
            design_rows_local = 2 * local_tuples * k
        else:
            _, local_rows = self.parallel.partition(self.n_samples)
            n_ref = len(references)
            sample_bytes = local_rows * (8 * n_sites + 16 * (2 + n_ref) + 64)
            design_rows_local = 2 * local_rows

        # Account for Hamiltonian connection buffers and neighbor amplitudes per row
        raw_cap = getattr(H, "row_capacity", None)
        try:
            row_cap = int(raw_cap) if raw_cap is not None else max(1, n_sites)
        except (TypeError, ValueError):
            row_cap = max(1, n_sites)
        h_conn_row_bytes = max(1, row_cap) * (8 * n_sites + 16 + 16 * k)

        persistent = resident + tn_fixed + update_bytes
        limit = self.memory._limit(device, resident)
        workspace = limit - persistent - sample_bytes

        # Propagate memory budget cap into ExactSum when ExactSum has no tighter explicit limit
        if is_exact and hasattr(self.sampling, "memory_budget_bytes"):
            cur_cap = getattr(self.sampling, "memory_budget_bytes", None)
            if cur_cap is None or int(cur_cap) > limit:
                self.sampling.memory_budget_bytes = limit

        # Forward/derivative + Hamiltonian-action per-row workspace across K states
        row_bytes = max(1, 4 * k * _forward_row_bytes(self.model, n_sites) + h_conn_row_bytes)
        cap = _resource_limit(
            self.requested_chunk_size, 1024, name="chunk_size", memory=self.memory
        )
        if workspace < row_bytes:
            raise MemoryError(
                f"MultiState memory budget {limit} bytes cannot hold resident models, "
                f"references, optimizer, and sample buffers ({persistent + sample_bytes} bytes) "
                f"plus one work row ({row_bytes} bytes)"
            )
        chunk = max(1, min(cap, workspace // row_bytes))
        self.chunk_size = chunk
        estimated_design_bytes = design_rows_local * n_params_scalar * 8 if need_tangent else 0
        solver_budget = max(0, workspace)
        if self.parallel.group is not None:
            neg = torch.tensor(-solver_budget, dtype=torch.int64, device=device)
            solver_budget = -int(self.parallel.max_(neg).item())

        self._memory_plan = {
            "effective_budget_bytes": limit,
            "resident_bytes": resident,
            "tn_fixed_bytes": tn_fixed,
            "optimizer_bytes": opt_bytes,
            "optimizer_workspace_unknown": opt_unknown,
            "sample_and_matrix_bytes": sample_bytes,
            "hamiltonian_row_bytes": h_conn_row_bytes,
            "estimated_design_bytes": estimated_design_bytes,
            "workspace_bytes": workspace,
            "solver_budget_bytes": solver_budget,
            "chunk_size": chunk,
            "n_states": k,
            "n_references": len(references),
            "need_tangent": need_tangent,
        }
        return self._memory_plan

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
            batch, new_st = self.sampling.sample_tuples(
                self.space,
                self.model,
                n_tuples=local_n,
                generator=self.sampler_rng,
                state=st,
                parallel=self.parallel,
                chunk_size=self.chunk_size,
            )
            batch = replace(batch, model_revision=rev)
            self.sampler_state = new_st
            return batch
        raise TypeError(
            f"sampling policy {type(self.sampling).__name__} does not provide NES TupleBatch sampling; "
            "use ExactSum or NESMetropolis"
        )
