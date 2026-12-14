"""Replay a qualified user's local FP32 VJP with live master parameters."""

import torch
from torch import nn

from nqs_torch._backend import is_volta
from nqs_torch._dispatch import supports_graph_replay
from nqs_torch._precision.runtime import precision_identity, uses_precision

from ._graph import model_graph_key


def eligible_execution(model, x, chunk_size):
    """Check the bounded external FP32 covariance replay."""
    scope = precision_identity()
    if scope is None or not scope[2] or not uses_precision(model):
        return None
    execution = scope[0]
    rows = len(x)
    if (
        id(model) not in execution._graphs
        or not 32 <= rows <= min(256, chunk_size)
        or rows.bit_count() != 1
        or not supports_graph_replay()
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled()
        or torch.compiler.is_compiling()
        or not is_volta(x.device)
        or any(type(layer) is nn.Embedding for layer in model.modules())
    ):
        return None
    return execution


def replay_vjp(model, x, target, chunk_size, operation):
    """Return an independently owned flat covector when the graph is supported."""
    execution = eligible_execution(model, x, chunk_size)
    if execution is None:
        return None
    structure = model_graph_key(execution, model, x, 0)
    if structure is None:
        execution.vjp_graph = None
        return None
    stream = torch.cuda.current_stream(x.device)
    params = tuple(model.parameters())
    if sum(p.numel() for p in params) > 1 << 19:
        return None
    key = (
        stream,
        x.shape,
        x.stride(),
        x.dtype,
        target.dtype,
        structure,
        tuple(p.requires_grad for p in params),
    )
    cached = execution.vjp_graph
    if cached is None or cached[0] != key:
        states = x.clone()
        cotangent = target.detach().clone()
        side = torch.cuda.Stream(device=x.device)
        side.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            operation(states, cotangent)
            with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                output = operation(states, cotangent)
        stream.wait_stream(side)
        for tensor in (states, cotangent, output):
            tensor.record_stream(stream)
        cached = execution.vjp_graph = (key, graph, states, cotangent, output)
    _, graph, states, cotangent, output = cached
    states.copy_(x)
    cotangent.copy_(target.detach())
    graph.replay()
    return output.clone()
