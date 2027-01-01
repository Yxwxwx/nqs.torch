"""Rank-local memory estimates for sampling, row actions and multistate tangents."""

from dataclasses import dataclass
from operator import index

import torch

from nqs_torch._backend import is_nvidia, nvidia_arch
from nqs_torch._dispatch import spatial_tile_rows
from nqs_torch.hamiltonian._providers import _row_capacity
from nqs_torch.memory import _forward_row_bytes, _ordered_row_bytes, _resource_limit
from nqs_torch.models.multistate import StateCollection
from nqs_torch.sampler import NESMetropolis
from nqs_torch.wavefunction import packed_spatial_order


@dataclass(frozen=True)
class _BatchLayout:
    sample_bytes: int
    physical_rows: int
    units: int
    columns: int
    complex_design: bool
    tuples: bool

    @property
    def design_rows(self) -> int:
        return self.units * self.columns * (2 if self.complex_design else 1)


def batch_layout(state, H, objective, params, n_samples, n_ref) -> _BatchLayout:
    """Count physical evaluations separately from rows of the real tangent design."""
    k = state.n_states
    sites = len(state.space.dims)
    exact = getattr(state.sampling, "is_exact_sum", False)
    physical = getattr(objective, "physical_columns", False)
    tuples = not exact and (
        state._fixed_tuple_batch is not None
        or callable(getattr(state.sampling, "sample_tuples", None))
    )
    if physical and tuples:
        if state._fixed_measure_batch is None and not callable(
            getattr(state.sampling, "sample_measure", None)
        ):
            raise TypeError("a physical-column objective cannot use tuple sampling")
        tuples = False

    count = state.n_samples if n_samples is None else index(n_samples)
    if count < 1:
        raise ValueError("n_samples must be positive")
    fixed = state._fixed_tuple_batch if tuples else state._fixed_measure_batch
    if fixed is None:
        _, local = state.parallel.partition(state.space.index.dimension if exact else count)
    else:
        local = len(fixed.configurations)

    complex_design = (
        getattr(getattr(H, "dtype", None), "is_complex", False)
        or any(p.is_complex() for p in params)
        or getattr(state.model, "real_amplitudes", False) is not True
    )
    marginal = getattr(objective, "born_estimator", None) == "marginal"
    rows = local * k if tuples else local
    if physical:
        independent = not exact and objective.sampling == "independent"
        if independent:
            rows *= k
        spin_dtype = getattr(getattr(objective, "spin_operator", None), "dtype", None)
        complex_design = complex_design or getattr(spin_dtype, "is_complex", False)
        size = rows * (8 * sites + 256 * k + 96) + 256 * k * k
        if not exact:
            chains = getattr(state.sampling, "n_chains", 0)
            size += (1 + (k if independent else 0)) * chains * (16 * sites + 64)
    elif exact:
        size = rows * (8 * sites + max(128, 32 * k)) + 64 * k * k
    elif tuples:
        size = local * (8 * k * sites + 64 * k * k + 64)
        if getattr(objective, "root_weights", None) is not None:
            size += 96 * local * k * k
        if marginal:
            pilot = getattr(state.sampling, "pilot", None)
            if pilot is not None:
                size += state.parallel.partition(pilot.samples)[1] * (32 * sites + 128 * k + 64)
            extra = getattr(state.sampling, "fit_multiplier", 1) - 1
            if getattr(state.sampling, "_group_seeds", None):
                from nqs_torch.sampler._pair_groups import GroupProposals

                slots = state.sampling.n_chains * k * max(extra, 1)
                size += GroupProposals.block * slots * (48 * sites + 128)
            if extra:
                # Auxiliary chains, directions and span/Newton scratch. They never
                # enlarge the action panel, Jacobian or sample-space solve.
                aux_local = local * extra
                if fixed is not None and fixed.fit_batch is not None:
                    aux_local = fixed.fit_batch.n_tuples
                chains = extra * state.sampling.n_chains
                size += chains * (32 * k * sites + 96 * k * k + 128)
                size += aux_local * (8 * k * sites + 128 * k * k + 96 * k**3 + 128)
            size += 256 * (1 + local) * k * k
            if getattr(objective, "adaptive_draws", False):
                size += rows * (8 * sites + 16 * k + 96)
            if k**4 <= (1 << 16):
                size += 256 * k**4 + 96 * local * k**3
    else:
        size = rows * (8 * sites + 16 * (2 + n_ref) + 64)

    # Each scalar determinant has one residual. Marginal and physical rows carry all K columns.
    multi = physical or exact or (tuples and marginal)
    units, columns = (rows, k) if multi else (local, 1)
    return _BatchLayout(size, rows, units, columns, bool(complex_design), tuples)


@dataclass(frozen=True)
class _ActionLayout:
    chunk: int
    neighbor_chunk: int
    connection_bytes: int
    graph_bytes: int
    events: int | None
    extra: int
    peak: int


def action_layout(state, H, layout: _BatchLayout, limit: int, persistent: int) -> _ActionLayout:
    """Reserve a replay graph, then size the event window before lending memory to values."""
    device, k, n_sites = state.device, state.n_states, len(state.space.dims)
    raw_cap = _row_capacity(H)
    row_cap = n_sites if raw_cap is None else raw_cap
    h_conn_row_bytes = max(1, row_cap) * (8 * n_sites + 16 + 16 * k)
    workspace = limit - persistent - layout.sample_bytes
    # The module walk already accounts for every head's forward layers.
    forward_row_bytes = 4 * _forward_row_bytes(state.model, n_sites) + 64 * k
    row_bytes = k * forward_row_bytes + h_conn_row_bytes
    tuned_inference = state.memory.tune and state.execution == "auto" and device.type == "cuda"
    cap = _resource_limit(state.requested_chunk_size, 1024, name="chunk_size", memory=state.memory)
    graph_bytes = 0
    if (
        tuned_inference
        and state._values is None
        and is_nvidia(device)
        and type(state.sampling) is NESMetropolis
        and state.sampling.mode == "born"
        and getattr(state.model, "cuda_graph_safe", False) is True
        and state.sampling.n_chains <= min(cap, 1024)
    ):
        # Account for the retained pool alongside all later training phases.
        # Hold tuple, trial, LU and duplicate-row buffers during graph replay.
        proposal_bytes = 8 * (6 * k * n_sites + 6 * k * k + 3 * k**3 + 32)
        requested = (32 << 20) + state.sampling.n_chains * (forward_row_bytes + proposal_bytes)
        if (
            requested <= workspace // 16
            and workspace - requested >= row_bytes * state.sampling.n_chains
        ):
            graph_bytes = requested
            workspace -= requested
            persistent += requested
    if workspace < row_bytes:
        raise MemoryError(
            f"MultiState memory budget {limit} bytes cannot hold resident models, "
            f"references, snapshot, optimizer, and sample buffers "
            f"({persistent + layout.sample_bytes} bytes) plus one work row ({row_bytes} bytes)"
        )
    chunk = min(cap, workspace // row_bytes)
    neighbor_chunk = chunk
    spatial_rows = 0
    action_row_bytes = min(chunk, layout.physical_rows) * h_conn_row_bytes
    if state.requested_chunk_size == "auto" and tuned_inference and raw_cap is not None:
        # Connections scale with bra rows, while forward scratch scales with
        # unique kets. Keep their overlapping workspaces separate.
        capacity = (workspace - action_row_bytes) // forward_row_bytes
        max_kets = min(chunk, layout.physical_rows) * (1 + row_cap)
        # Size the packed event window before tuning the forward tile.
        bound = 8192
        if k > 1 and is_nvidia(device) and state.action_method in ("semistochastic", "systematic"):
            bound = max(bound, min(32768, capacity // 2))
            # Avoid splitting a shared encoding again inside each column.
            if (
                spatial_tile_rows(device)
                and not torch.are_deterministic_algorithms_enabled()
                and packed_spatial_order(state.model) is not None
            ):
                spatial_rows = max_kets
        neighbor_chunk = max(chunk, min(bound, max_kets, capacity))

    action_bytes = action_row_bytes + neighbor_chunk * forward_row_bytes
    neighbor_workspace = None
    neighbor_extra = 0
    if tuned_inference:
        exact = state.action_method == "exact" or state.action_threshold <= 0
        neighbor_workspace = max(0, workspace - action_bytes) // (3 if exact else 2)
        # Keep the packed event budget (and therefore RNG blocks) unchanged.
        if not exact and spatial_rows > neighbor_chunk:
            # StateCollection evaluates heads in sequence. Only the shared inputs,
            # completed log columns and the largest head's activations overlap.
            row = forward_row_bytes
            available = workspace - action_row_bytes - neighbor_workspace
            lend = layout.tuples and nvidia_arch(device) == (8, 9)
            ordered_row = 0
            if type(state.model) is StateCollection and (heads := state.model.state_columns()):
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

    return _ActionLayout(
        chunk,
        neighbor_chunk,
        h_conn_row_bytes,
        graph_bytes,
        neighbor_workspace,
        neighbor_extra,
        action_bytes + (neighbor_workspace or 0) + neighbor_extra,
    )


def tangent_workspace(
    layout: _BatchLayout, sizes, chunk, ranks, preconditioner, need_tangent, workspace, limit
):
    """Account for both derivative construction and the solver's declared scratch space."""
    if not need_tangent:
        return None, 0, 0, 0
    estimate = getattr(preconditioner, "tangent_workspace", None)
    mode, extra = None, 0
    if estimate is not None:
        mode, extra = estimate(sizes, layout.design_rows, layout.units, ranks)
        extra = index(extra)
        if mode not in ("dense", "bounded", "matrix_free") or extra < 0:
            raise ValueError("invalid tangent_workspace mode or byte count")

    design = chunk_tmp = proj_tmp = 0
    if mode != "matrix_free":
        params = sum(sizes)
        design = layout.design_rows * params * 8
        column_bytes = params * (16 if layout.complex_design else 8)
        # vmap(jacrev), the raw Jacobian and its scaled copy overlap for one tile.
        chunk_tmp = 3 * min(chunk, max(1, layout.units)) * layout.columns * column_bytes
        proj_tmp = layout.columns**2 * column_bytes
    peak = design + chunk_tmp + proj_tmp
    if mode in ("dense", "matrix_free") and peak + extra > workspace:
        raise MemoryError(
            f"{type(preconditioner).__name__} design construction and solver workspace requires about "
            f"{peak + extra} bytes (X={design}, chunk_tmp={chunk_tmp}, "
            f"proj_tmp={proj_tmp}, solver={extra}); "
            f"available workspace {workspace} bytes under budget {limit}"
        )
    return mode, design, peak, extra
