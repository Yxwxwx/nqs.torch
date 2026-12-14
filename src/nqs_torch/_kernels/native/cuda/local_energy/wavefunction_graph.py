"""Replay fixed-size wavefunction log batches for local-energy rows."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import cast

import torch

from nqs_torch._backend import is_volta
from nqs_torch._dispatch import graph_kernels, supports_graph_replay, use_modern_inference_graph
from nqs_torch._native import native_operator
from nqs_torch._precision.runtime import precision_identity, uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.memory import _forward_row_bytes
from nqs_torch.models import NNBF

from .._graph import model_graph_key


@dataclass
class NeighborGraph:
    """One capture shape for an opt-in caller's memory plan."""

    budget: int
    capture: tuple | None = None
    charged_bytes: int = 0
    reserved_growth: int = 0

    def clear(self):
        self.capture = None
        self.charged_bytes = self.reserved_growth = 0


def neighbor_graph_workspace(current, model, device, budget):
    if (
        budget <= 32 << 20
        or type(model) is not NNBF
        or model.phase is not None
        or model.spin_restricted
        or not 1 <= model.order <= 32
        or not (is_volta(device) or use_modern_inference_graph(device))
    ):
        return None
    if current is None:
        return NeighborGraph(budget)
    current.budget = budget
    if current.charged_bytes > budget:
        current.clear()
    return current


def _capture(execution, model, batch, stream, key):
    graph = torch.cuda.CUDAGraph()
    fixed = batch.clone()
    side = torch.cuda.Stream(device=batch.device)
    side.wait_stream(stream)
    operand_scope = nullcontext({}) if execution is None else execution.capture_operands()
    with graph_kernels(), operand_scope as operands, torch.cuda.stream(side):
        # Warm the launchers and fill persistent cast buffers before capture.
        wavefunction_values(model, fixed)
        with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
            logs = wavefunction_values(model, fixed)
    stream.wait_stream(side)
    copies = tuple((master, view) for master, _, view in operands.values())
    for tensor in (fixed, logs, *(view for _, view in copies)):
        tensor.record_stream(stream)
    return key, graph, fixed, logs, copies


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
            before = torch.cuda.memory_reserved(states.device)
            workspace.capture = capture = _capture(None, model, batch, stream, key)
            workspace.charged_bytes = requested
            workspace.reserved_growth = max(0, torch.cuda.memory_reserved(states.device) - before)
        else:
            capture = execution.neighbor_graph = _capture(execution, model, batch, stream, key)
    _, graph, fixed, logs, copies = capture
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
