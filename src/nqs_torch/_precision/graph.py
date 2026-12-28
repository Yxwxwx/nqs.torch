"""Qualify ordinary stateless real networks without modifying their modules."""

import operator
from copy import copy, deepcopy
from itertools import product

import torch
from torch import fx, nn
from torch.fx.proxy import TraceError
from torch.nn import functional as F
from torch.nn.modules import module as nn_module

from nqs_torch.wavefunction import (
    amplitude_derivative_factors,
    conditional_log_probs,
    finalize_autoregressive,
    linearize_log_wavefunction,
    log_derivative_factors,
    prepare_autoregressive,
    prepare_log_adjoint,
    prepare_neighbors,
    scaled_amplitude_basis,
)

_LAYERS = (
    nn.Linear,
    nn.GELU,
    nn.SiLU,
    nn.Tanh,
    nn.ReLU,
    nn.Sigmoid,
    nn.Embedding,
    nn.Flatten,
    nn.Unflatten,
    nn.Identity,
)
_FUNCTIONS = (
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.getitem,
    operator.neg,
    torch.tanh,
    torch.sigmoid,
    torch.relu,
    F.gelu,
    F.silu,
    F.relu,
)
_METHODS = ("to", "squeeze", "unsqueeze", "contiguous")
_MODULE_ATTRIBUTES = frozenset(vars(nn.Module()))
_OPTIONAL = (
    amplitude_derivative_factors,
    scaled_amplitude_basis,
    prepare_neighbors,
    prepare_log_adjoint,
    linearize_log_wavefunction,
    log_derivative_factors,
    conditional_log_probs,
    prepare_autoregressive,
    finalize_autoregressive,
)


def _real_arguments(args, kwargs):
    def real(value):
        if isinstance(value, complex):
            return False
        if isinstance(value, (list, tuple)):
            return all(map(real, value))
        return True

    return real(args) and all(map(real, kwargs.values()))


def _trace_stateless(model):
    # Keep live child modules in the retained graph. Probe mode changes on a
    # separate module tree, sharing the same Parameters without copying data.
    tracer = fx.Tracer()
    graph = tracer.trace(copy(model))
    signature = str(graph)
    probe = deepcopy(model, {id(p): p for p in model.parameters()})
    device = next(model.parameters()).device.type
    for training in (False, True):
        for module in probe.modules():
            module.training = training
        for inference, autocast, grad in product((False, True), repeat=3):
            with (
                torch.inference_mode(inference),
                torch.autocast(device, enabled=autocast),
                torch.set_grad_enabled(grad),
            ):
                alternative = fx.Tracer().trace(copy(probe))
            if str(alternative) != signature:
                return None
    return fx.GraphModule(tracer.root, graph)


def real_network(model):
    """Return a qualified graph and its Linear paths, or decline the contract."""
    if (
        not isinstance(model, nn.Module)
        or hasattr(model, "amplitude")
        or any(operation.resolve(model) is not None for operation in _OPTIONAL)
        or model._parameters
        or next(model.buffers(), None) is not None
        or any(
            not isinstance(value, (bool, int, float, str, torch.dtype, type(None)))
            for key, value in vars(model).items()
            if key not in _MODULE_ATTRIBUTES
        )
        or nn_module._global_forward_hooks
        or nn_module._global_forward_pre_hooks
        or nn_module._global_backward_hooks
        or nn_module._global_backward_pre_hooks
    ):
        return None, ()
    if any(
        (child is not model and type(child) not in (*_LAYERS, nn.Sequential))
        or (type(child) is nn.Embedding and child.max_norm is not None)
        or (type(child) is nn.Flatten and child.start_dim <= 0)
        or child._forward_hooks
        or child._forward_pre_hooks
        or child._backward_hooks
        or child._backward_pre_hooks
        or child._compiled_call_impl is not None
        or "forward" in vars(child)
        for child in model.modules()
    ):
        return None, ()
    dtypes = {p.dtype for p in model.parameters()}
    if dtypes not in ({torch.float32}, {torch.float64}):
        return None, ()
    try:
        graph = _trace_stateless(model)
    except torch.OutOfMemoryError:
        raise
    except (TypeError, ValueError, AttributeError, RuntimeError, TraceError):
        return None, ()
    if graph is None or [(k, id(p)) for k, p in graph.named_parameters()] != [
        (k, id(p)) for k, p in model.named_parameters()
    ]:
        return None, ()

    paths = []
    for node in graph.graph.nodes:
        if not _real_arguments(node.args, node.kwargs):
            return None, ()
        if node.op == "call_module":
            if not isinstance(node.target, str):
                return None, ()
            layer = graph.get_submodule(node.target)
            if type(layer) is nn.Linear:
                paths.append(node.target)
            elif type(layer) not in _LAYERS:
                return None, ()
        elif node.op == "call_function" and node.target in _FUNCTIONS:
            continue
        elif node.op == "call_method" and node.target in _METHODS:
            if node.target == "to":
                dtype = node.kwargs.get("dtype") if len(node.args) == 1 else node.args[1]
                if dtype not in (torch.float32, torch.float64):
                    return None, ()
            elif node.target in ("squeeze", "unsqueeze"):
                dim = node.kwargs.get("dim") if len(node.args) == 1 else node.args[1]
                if not isinstance(dim, int) or dim == 0:
                    return None, ()
        elif node.op not in ("placeholder", "output"):
            return None, ()
    return graph, tuple(dict.fromkeys(paths))


def lower_linears(graph, paths, dense):
    """Route qualified affine nodes through the execution context's dense boundary."""
    for node in list(graph.graph.nodes):
        if node.op == "call_module" and node.target in paths:
            result = node
            kwargs = dict(node.kwargs)
            activation = None
            next_layer = None
            if len(node.users) == 1:
                user = next(iter(node.users))
                if user.op == "call_module" and type(graph.get_submodule(user.target)) is nn.GELU:
                    result, activation = user, user.target
                    if len(user.users) == 1:
                        following = next(iter(user.users))
                        if following.op == "call_module" and following.target in paths:
                            next_layer = following.target
            with graph.graph.inserting_before(node):
                layer = graph.graph.get_attr(node.target)
                if activation is not None:
                    kwargs["activation"] = graph.graph.get_attr(activation)
                if next_layer is not None:
                    kwargs["next_layer"] = graph.graph.get_attr(next_layer)
                replacement = graph.graph.call_function(dense, (layer, *node.args), kwargs)
            result.replace_all_uses_with(replacement)
            if result is not node:
                graph.graph.erase_node(result)
            graph.graph.erase_node(node)
    graph.graph.lint()
    graph.recompile()
