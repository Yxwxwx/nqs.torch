"""Replay fixed-size wavefunction log batches for local-energy rows."""

import torch

from nqs_torch._backend import is_volta
from nqs_torch._dispatch import graph_kernels, use_modern_inference_graph
from nqs_torch._native import native_operator
from nqs_torch._precision.runtime import precision_identity, uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.models import NNBF

from .._graph import model_graph_key


def _capture(execution, model, batch, stream, key):
    graph = torch.cuda.CUDAGraph()
    fixed = batch.clone()
    side = torch.cuda.Stream(device=batch.device)
    side.wait_stream(stream)
    with graph_kernels(), execution.capture_operands() as operands, torch.cuda.stream(side):
        # Warm the launchers and fill persistent cast buffers before capture.
        wavefunction_values(model, fixed)
        with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
            logs = wavefunction_values(model, fixed)
    stream.wait_stream(side)
    copies = tuple((master, view) for master, _, view in operands.values())
    for tensor in (fixed, logs, *(view for _, view in copies)):
        tensor.record_stream(stream)
    return key, graph, fixed, logs, copies


def replay_neighbors(model, states, chunk_size, *, external=False):
    """Return owned log amplitudes or decline capture for this evaluation."""
    if (
        len(states) < (1 if external else 2) * chunk_size
        or not 256 <= chunk_size <= 2048
        or not "2.14" <= torch.__version__ < "2.15"
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled()
        or torch.compiler.is_compiling()
    ):
        return None
    identity = precision_identity()
    if identity is None or identity[2] or not uses_precision(model):
        return None
    execution = identity[0]
    if external:
        if id(model) not in execution._graphs:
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
        execution.neighbor_graph = None
        return None
    stream = torch.cuda.current_stream(states.device)
    key = (stream, batch.shape, batch.stride(), structure)
    capture = execution.neighbor_graph
    if capture is None or capture[0] != key:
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
