"""Rank-local VMC workspaces and sampler resource limits."""

from copy import copy

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch.memory import (
    _forward_chunk,
    _model_tensors,
    _proposal_tensors,
    _resource_limit,
    _training_storage,
)
from nqs_torch.sampler import AutoregressiveSampler, MetropolisSampler


def prepare_memory(state, H, optimizer, extra_resident_bytes):
    """Size a rank-local step without installing its limits before peer agreement."""
    device = state.sampler_rng.device
    tensors = _model_tensors(state.model)
    parameters = [p for p in tensors if isinstance(p, torch.nn.Parameter) and p.requires_grad]
    prior = getattr(state.sampler_state, "configurations", None)
    storage = _training_storage(
        device,
        (*tensors, prior, *_proposal_tensors(state.sampler)),
        parameters,
        (p.grad for p in parameters),
        optimizer,
    )
    resident = storage.resident
    optimizer_bytes = storage.optimizer_live + storage.optimizer_lazy
    # Both the direction and gradient can overlap the optimizer's first allocation.
    update = storage.parameters + max(storage.parameters, storage.gradients) + optimizer_bytes
    rows = state.n_samples_per_rank
    storage_rows = getattr(state.sampler, "storage_rows", None)
    if storage_rows is not None:
        rows = storage_rows(rows)
    space = getattr(H, "space", None) or getattr(state.sampler, "space", None)
    sites = len(space.dims) if space is not None else (prior.shape[1] if prior is not None else 1)
    sample_bytes = 2 * rows * (8 * sites + 56)
    precision_bytes = (
        state._precision_execution.compute_bytes if state._precision_execution is not None else 0
    )
    persistent = resident + update + precision_bytes + extra_resident_bytes
    limit = state.memory._limit(device, storage.allocated, reuse_segments=True)
    workspace = limit - persistent - sample_bytes
    graph = None
    if state.memory.tune and is_nvidia(device) and not precision_bytes:
        from nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph import (
            neighbor_graph_workspace,
        )

        reserve = min(512 << 20, max(128 << 20, workspace // 16), workspace // 4)
        graph = neighbor_graph_workspace(state._neighbor_graph, state.model, device, reserve)
    graph_bytes = graph.budget if graph is not None else 0
    workspace -= graph_bytes
    sampler_graph = None
    if is_nvidia(device) and not precision_bytes and type(state.sampler) is MetropolisSampler:
        from nqs_torch._kernels.native.cuda.sampler_graph import sampler_graph_workspace

        sampler_graph = sampler_graph_workspace(
            state._sampler_graph,
            device,
            workspace // 8,
            state.model if state.memory.tune else None,
            state.sampler.n_chains,
            sites,
        )
    sampler_graph_bytes = sampler_graph.budget if sampler_graph is not None else 0
    workspace -= sampler_graph_bytes
    cap = _resource_limit(state.requested_chunk_size, 4096, name="chunk_size", memory=state.memory)
    chunk = _forward_chunk(state.model, device, sites, workspace, cap, tune=False)
    if chunk < 1:
        raise MemoryError(
            f"VMC budget {limit} bytes cannot hold model, optimizer and "
            f"sample storage ({persistent + sample_bytes} bytes) plus one work row"
        )
    plan = dict(
        effective_budget_bytes=limit,
        accounted_resident_bytes=persistent,
        extra_resident_bytes=extra_resident_bytes,
        derivative_chunk=chunk,
        sample_bytes=sample_bytes,
        optimizer_bytes=optimizer_bytes,
        optimizer_workspace_unknown=storage.optimizer_unknown,
        estimator_budget_bytes=workspace + resident,
        derivative_budget_bytes=workspace,
        graph_budget_bytes=graph_bytes,
        sampler_graph_budget_bytes=sampler_graph_bytes,
    )
    return plan, graph, sampler_graph


def resolve_sampler(state):
    """Bind the per-draw limits and process group on a private sampler copy."""
    sampler = state.sampler
    if type(sampler) is MetropolisSampler and sampler.sampling_power != 2:
        # The importance weight shift must be common to all ranks. Never
        # mutate a sampler that may be shared with another state.
        if sampler.parallel.group is not state.parallel.group:
            if sampler.parallel.group is not None:
                raise ValueError("tempered sampler and MCState require the same process group")
            sampler = copy(sampler)
            sampler.parallel = state.parallel
    if state.memory is None:
        return sampler
    if (
        type(sampler) is MetropolisSampler
        and getattr(sampler.sample, "__func__", None) is MetropolisSampler.sample
    ):
        resolved = copy(sampler)
        resolved._graph_cache = state._sampler_graph
        resolved._fp64_graph_enabled = state._sampler_graph is not None
        return resolved
    if type(sampler) is not AutoregressiveSampler:
        return sampler
    if getattr(sampler.sample, "__func__", None) is not AutoregressiveSampler.sample:
        return sampler
    assert state._memory_plan is not None
    # Keep the user's sampler and its explicit limits intact. The normal
    # decode session owns and releases KV storage within the sample call.
    resolved = copy(sampler)
    resolved.memory_budget_bytes = min(
        sampler.memory_budget_bytes, state._memory_plan["derivative_budget_bytes"]
    )
    resolved.chunk_size = min(sampler.chunk_size, state.chunk_size)
    state._memory_plan.update(
        sampler_budget_bytes=resolved.memory_budget_bytes, sampler_chunk=resolved.chunk_size
    )
    return resolved
