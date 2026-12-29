"""Wavefunction capture eligibility and storage identities for CUDA Graphs."""

import torch
from torch import nn

from nqs_torch._module_guards import has_plain_forward
from nqs_torch._native import native_operator
from nqs_torch.models import NNBF


def private_pool_bytes(graph, device):
    """Capture can release idle segments, hiding a private pool in the device-wide delta."""
    if torch.cuda.get_allocator_backend() != "native":
        return 0
    segments = torch.cuda.memory_snapshot(graph.pool(), include_traces=False)
    return sum(segment["total_size"] for segment in segments if segment["device"] == device.index)


def model_graph_key(execution, model, x, proposals):
    """Describe the static forward and storage bound for a graph-owned batch."""
    # The checked FX graph and the built-in determinant forward have no Python side effects.
    graph = None if execution is None else execution._graphs.get(id(model))
    if graph is None:
        if (
            type(model) is not NNBF
            or model.orbitals.dtype != torch.float64
            or not 1 <= model.order <= 32
        ):
            return None
        if model.order > 16 and native_operator(x.device, "cublas_lu") is None:
            return None
        structure = (
            model.n_electrons,
            model.order,
            model.spin_restricted,
            model.spin_resolved,
            model.phase is not None,
        )
    else:
        structure = (id(graph),)
    layers = tuple(model.modules())
    if not all(map(has_plain_forward, layers)):
        return None
    if graph is None and any(
        type(layer) not in (nn.Sequential, nn.Linear, nn.GELU) for layer in layers[1:]
    ):
        return None
    tensors = (*model.parameters(), *model.buffers())
    if any(t.device != x.device or torch.is_inference(t) for t in tensors):
        return None
    # Bound the captured projection workspace independently of the physical system.
    width = sum(layer.out_features for layer in layers if type(layer) is nn.Linear)
    if len(x) * (proposals + 1) * width * 8 > 64 << 20:
        return None
    return structure, module_bindings(model, tensors)


def module_bindings(model, tensors):
    """Track the storage read by replay, allowing in-place optimizer updates."""
    return (
        tuple(
            (
                name,
                id(layer),
                type(layer).forward,
                tuple((k, v) for k, v in vars(layer).items() if type(v) in (bool, int, float, str)),
            )
            for name, layer in model.named_modules()
        ),
        tuple((id(t), t.data_ptr(), t.shape, t.stride(), t.dtype) for t in tensors),
    )
