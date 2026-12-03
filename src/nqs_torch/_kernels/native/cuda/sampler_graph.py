"""Capture bounded, rank-local Metropolis trajectories on Volta."""

import torch
from torch import nn

from nqs_torch._precision.runtime import uses_precision
from nqs_torch.hilbert import Space
from nqs_torch.models import NNBF
from nqs_torch.models._ops._neighbors import has_plain_forward
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    DoubleExcitationRule,
    ExchangeRule,
    FermionHopRule,
)


def _rule_key(rule, space):
    if type(rule) is CompositeRule:
        children = tuple(_rule_key(child, space) for child in rule.rules)
        if all(child is not None for child in children):
            return id(rule), rule.probabilities, children
    if type(rule) is FermionHopRule:
        return id(rule), rule.pairs
    if type(rule) in (DoubleExcitationRule, ExchangeRule) or (
        type(rule) is ConstrainedRule and not space.axes
    ):
        return id(rule)
    return None


def _model_key(execution, model, x, proposals):
    # The checked FX graph and the built-in determinant forward have no Python side effects.
    graph = execution._graphs.get(id(model))
    if graph is None:
        if (
            type(model) is not NNBF
            or model.orbitals.dtype != torch.float64
            or not 1 <= model.order <= 32
        ):
            return None
        if model.order > 16 and not hasattr(torch.ops.nqs_torch_simt, "cublas_lu"):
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
    return (
        structure,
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


def replay_trajectory(execution, sampler, model, x, n_samples, steps, generator):
    """Replay with live masters and the caller's generator, or use the eager path."""
    proposals = steps * sampler.sweep_size
    # The tested runtime tracks explicit CUDA generators during capture automatically.
    if (
        not "2.14" <= torch.__version__ < "2.15"
        or execution.model is not model
        or not uses_precision(model)
        or not 64 <= len(x) <= 256
        or not 2 <= proposals <= 8
        or not x.is_contiguous()
        or type(sampler.space) is not Space
        or torch.is_autocast_enabled()
        or torch.is_inference_mode_enabled()
        or torch.compiler.is_compiling()
    ):
        return None
    rule = _rule_key(sampler.rule, sampler.space)
    model_key = _model_key(execution, model, x, proposals) if rule is not None else None
    if model_key is None:
        execution.sampler_graph = None
        return None
    current = torch.cuda.current_stream(x.device)
    space = sampler.space
    key = (
        generator,
        current,
        n_samples,
        sampler.sweep_size,
        tuple(x.shape),
        id(space),
        space.dims,
        space.target,
        space.operations,
        rule,
        model_key,
    )
    cached = execution.sampler_graph
    if cached is None or cached[0] != key:
        static = torch.empty_like(x)
        static.copy_(x)
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=x.device)
        rng = generator.get_state()
        try:
            side.wait_stream(current)
            with execution.capture_operands(), torch.cuda.stream(side):
                sampler._trajectory(model, static, None, n_samples, steps, 0, generator, True)
            current.wait_stream(side)
            with (
                torch.cuda.device(x.device),
                execution.capture_operands(),
                torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"),
            ):
                output = sampler._trajectory(
                    model, static, None, n_samples, steps, 0, generator, True
                )
        finally:
            generator.set_state(rng)
        cached = execution.sampler_graph = (key, static, graph, output)
    _, static, graph, output = cached
    static.copy_(x)
    graph.replay()
    batch, logs, chains, *diagnostics = output
    # A subsequent draw may overwrite the pool. Publish independent outputs.
    return batch.clone(), logs.clone(), chains.clone(), *diagnostics
