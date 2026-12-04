"""Capture bounded, rank-local Metropolis trajectories on qualified CUDA devices."""

import torch

from nqs_torch._dispatch import graph_kernels, use_trajectory_graph
from nqs_torch._precision.runtime import uses_precision
from nqs_torch.hilbert import Space
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    DoubleExcitationRule,
    ExchangeRule,
    FermionHopRule,
)

from ._graph import model_graph_key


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


def replay_trajectory(execution, sampler, model, x, n_samples, steps, generator):
    """Replay with live masters and the caller's generator, or use the eager path."""
    proposals = steps * sampler.sweep_size
    # The tested runtime tracks explicit CUDA generators during capture automatically.
    if (
        not use_trajectory_graph(x.device)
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
    model_key = model_graph_key(execution, model, x, proposals) if rule is not None else None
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
            with graph_kernels(), execution.capture_operands(), torch.cuda.stream(side):
                sampler._trajectory(model, static, None, n_samples, steps, 0, generator, True)
            current.wait_stream(side)
            with (
                torch.cuda.device(x.device),
                graph_kernels(),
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
