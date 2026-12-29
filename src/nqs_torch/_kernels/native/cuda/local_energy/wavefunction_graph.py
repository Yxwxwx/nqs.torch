"""Replay fixed-size wavefunction log batches for local-energy rows."""

from contextlib import nullcontext
from dataclasses import dataclass, field
from inspect import unwrap
from typing import cast

import torch

from nqs_torch._backend import is_volta, nvidia_arch
from nqs_torch._dispatch import graph_kernels, supports_graph_replay, use_modern_inference_graph
from nqs_torch._module_guards import has_plain_tree
from nqs_torch._native import native_operator
from nqs_torch._precision.runtime import precision_identity, uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.memory import _forward_row_bytes, _inference_budget, _inference_workspace
from nqs_torch.models import NNBF, SpinAdaptedNNBF
from nqs_torch.wavefunction import SpatialOrder, shared_log_values

from .._graph import model_graph_key, module_bindings, private_pool_bytes


@dataclass
class NeighborGraph:
    """Bound the live captures for one model, stream and input layout."""

    budget: int
    capture: tuple | None = None
    charged_bytes: int = 0
    reserved_growth: int = 0
    spatial: dict[int, tuple] = field(default_factory=dict)

    def clear(self):
        self.capture = None
        self.spatial.clear()
        self.charged_bytes = self.reserved_growth = 0

    def bind(self, model, batch, stream, key, requested, groups=None):
        if groups is None:
            self.clear()
        before = torch.cuda.memory_reserved(batch.device)
        capture = _capture(None, model, batch, stream, key, groups)
        fixed = batch.nbytes + sum(t.nbytes for t in groups or ())
        retained = fixed + private_pool_bytes(capture[1], batch.device)
        growth = max(retained, torch.cuda.memory_reserved(batch.device) - before)
        charge = max(requested, growth)
        if charge > self.budget - self.charged_bytes:
            return None
        self.capture = capture
        if groups is not None:
            self.spatial[len(groups[0])] = capture
        self.charged_bytes += charge
        self.reserved_growth += growth
        return capture


def _ordered_row_bytes(model, device):
    if (
        type(model) is not SpinAdaptedNNBF
        or model.n_orbital_sets != 1
        or not 8 <= model.n_effective_electrons <= 11
        or model._spin_factors_imag is not None
        or nvidia_arch(device) != (8, 9)
        or not supports_graph_replay()
        or native_operator(device, "indexed_spin_slogdet") is None
    ):
        return 0
    sites = model._identity["sites"]
    return model._memory_ordered_workspace(sites) if sites <= 32 else 0


def neighbor_graph_workspace(current, model, device, budget):
    if budget <= 32 << 20:
        return None
    if type(model) is NNBF:
        budget = min(budget, 128 << 20)
        if (
            model.phase is not None
            or model.spin_restricted
            or not 1 <= model.order <= 32
            or not (is_volta(device) or use_modern_inference_graph(device))
        ):
            return None
    elif not _ordered_row_bytes(model, device):
        return None
    if current is None:
        return NeighborGraph(budget)
    current.budget = budget
    if max(current.charged_bytes, current.reserved_growth) > budget:
        current.clear()
    return current


def _capture(execution, model, batch, stream, key, groups=None):
    graph = torch.cuda.CUDAGraph()
    fixed = batch.clone()

    def evaluate():
        if groups is not None:
            return model.shared_log_values(fixed, cache={SpatialOrder: groups})
        return wavefunction_values(model, fixed)

    side = torch.cuda.Stream(device=batch.device)
    side.wait_stream(stream)
    operand_scope = nullcontext({}) if execution is None else execution.capture_operands()
    with graph_kernels(), operand_scope as operands, torch.cuda.stream(side):
        # Warm the launchers and fill persistent cast buffers before capture.
        evaluate()
        with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
            logs = evaluate()
    stream.wait_stream(side)
    copies = tuple((master, view) for master, _, view in operands.values())
    for tensor in (fixed, logs, *(view for _, view in copies)):
        tensor.record_stream(stream)
    return key, graph, fixed, logs, copies, groups


def ordered_spin_reader(workspace, model, codes, chunk):
    """Prepare one bounded replay for tiles with repeated spatial occupations."""
    if (
        not isinstance(workspace, NeighborGraph)
        or not 2048 <= chunk <= 8192
        or not (row_bytes := _ordered_row_bytes(model, codes.device))
        or not has_plain_tree(model)
        or model.backbone[0].max_norm is not None
        or "shared_log_values" in vars(model)
        or shared_log_values.implementation(type(model)) is not unwrap(shared_log_values)
        or torch.is_inference_mode_enabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    rows, terms = model._tile_sizes(chunk)
    if rows < chunk or terms != model.n_spin_terms or chunk * terms < 12288:
        return None
    tensors = (*model.parameters(), *model.buffers())
    if any(t.device != codes.device or torch.is_inference(t) for t in tensors):
        return None
    # Choose the finest partition whose captures all fit, even if every size is used.
    limit = chunk // 2
    per_row = 128 * terms + 8 * (model._identity["sites"] + model.n_effective_electrons + 8)
    fixed_bytes = (32 << 20) + chunk * per_row
    for count in (4, 2, 1):
        if count > 1 and (limit < 1024 * count or limit % (256 * count)):
            continue
        if count * fixed_bytes + (count + 1) * limit * row_bytes <= workspace.budget:
            break
    else:
        return None
    step = limit // count
    stream = torch.cuda.current_stream(codes.device)
    key = (
        stream,
        chunk,
        step,
        codes.dtype,
        model.representation,
        model.two_s,
        model._spin_reversal,
        module_bindings(model, tensors),
    )

    def replay(batch, groups):
        keys, inverse = groups
        if len(batch) != chunk or not 0 < len(keys) <= limit:
            return None
        if workspace.capture is not None and workspace.capture[0] != key:
            workspace.clear()
        capacity = ((len(keys) + step - 1) // step) * step
        capture = workspace.spatial.get(capacity)
        if capture is None:
            requested = fixed_bytes + 2 * capacity * row_bytes
            if requested > min(
                _inference_budget.get() or 0, workspace.budget - workspace.charged_bytes
            ):
                return None
            packed = keys[:1].expand(capacity).clone()
            packed[: len(keys)].copy_(keys)
            with _inference_workspace(requested):
                capture = workspace.bind(
                    model, batch, stream, key, requested, (packed, inverse.clone())
                )
        if capture is None:
            return None
        _, graph, fixed, logs, _, buffers = capture
        assert buffers is not None
        packed, ids = buffers
        fixed.copy_(batch)
        packed[: len(keys)].copy_(keys)
        ids.copy_(inverse)
        graph.replay()
        return logs.clone()

    return replay


def replay_neighbors(model, states, chunk_size, *, external=False, workspace=None):
    """Return owned log amplitudes or decline capture for this evaluation."""
    if (
        len(states) < (1 if external else 2) * chunk_size
        or not 256 <= chunk_size <= 2048
        or not supports_graph_replay()
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled()
        or torch.compiler.is_compiling()
    ):
        return None
    identity = precision_identity()
    execution = None
    if workspace is None:
        if identity is None or identity[2] or not uses_precision(model):
            return None
        execution = identity[0]
    elif identity is not None and (identity[2] or uses_precision(model)):
        # Memory-managed capture currently supports the native value path.
        return None
    if execution is None and not isinstance(workspace, NeighborGraph):
        return None
    workspace = cast(NeighborGraph, workspace)
    if external:
        if execution is None or id(model) not in execution._graphs:
            return None
    elif type(model) is not NNBF or model.phase is not None or model.spin_restricted:
        return None
    if not is_volta(states.device) and (
        external
        or not use_modern_inference_graph(states.device)
        or not 8 <= model.order <= 32
        or native_operator(states.device, "cublas_lu") is None
    ):
        return None
    batch = states[:chunk_size]
    structure = model_graph_key(execution, model, batch, 0)
    if structure is None:
        if execution is None:
            workspace.clear()
        else:
            execution.neighbor_graph = None
        return None
    stream = torch.cuda.current_stream(states.device)
    key = (stream, batch.shape, batch.stride(), structure)
    capture = workspace.capture if execution is None else execution.neighbor_graph
    if capture is None or capture[0] != key:
        if execution is None:
            # Bound the fixed input/output, warmup and live graph-private pool.
            requested = (32 << 20) + 4 * len(batch) * _forward_row_bytes(model, states.shape[1])
            if requested + workspace.charged_bytes > workspace.budget:
                return None
            capture = workspace.bind(model, batch, stream, key, requested)
        else:
            capture = execution.neighbor_graph = _capture(execution, model, batch, stream, key)
    if capture is None:
        return None
    _, graph, fixed, logs, copies, _ = capture
    # Refresh once for this block. Each full chunk reuses the same storage and dtype.
    for master, view in copies:
        view.copy_(master, non_blocking=True)
    dtype = torch.complex128 if logs.is_complex() else torch.float64
    output = states.new_empty(len(states), dtype=dtype)
    for start in range(0, len(states), chunk_size):
        batch = states[start : start + chunk_size]
        if len(batch) == chunk_size:
            fixed.copy_(batch)
            graph.replay()
            values = logs
        else:
            values = wavefunction_values(model, batch)
        output[start : start + len(batch)].copy_(values)
    return output
