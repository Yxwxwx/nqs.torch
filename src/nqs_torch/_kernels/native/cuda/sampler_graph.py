"""Capture bounded, rank-local Metropolis trajectories on qualified CUDA devices."""

from contextlib import nullcontext

import torch

from nqs_torch._dispatch import (
    graph_kernels,
    modern_fp64_lu_shape,
    use_modern_inference_graph,
    use_trajectory_graph,
)
from nqs_torch._native import native_operator
from nqs_torch._precision.runtime import uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.hilbert import Space
from nqs_torch.models import NNBF
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    DoubleExcitationRule,
    ExchangeRule,
    FermionHopRule,
)

from ._graph import model_graph_key


def _capture(draw, device, generator, operands=nullcontext):
    """Warm and capture a device operation without advancing the caller's RNG."""
    current = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    rng = generator.get_state()
    try:
        side.wait_stream(current)
        with graph_kernels(), operands(), torch.cuda.stream(side):
            draw()
        current.wait_stream(side)
        with (
            torch.cuda.device(device),
            graph_kernels(),
            operands(),
            torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"),
        ):
            output = draw()
    finally:
        generator.set_state(rng)
    return graph, output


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


def _sampler_graph_eligible(sampler, x):
    return (
        64 <= len(x) <= 256
        and x.is_contiguous()
        and type(sampler.space) is Space
        and not torch.is_autocast_enabled()
        and not torch.is_inference_mode_enabled()
        and not torch.compiler.is_compiling()
    )


def replay_trajectory(execution, sampler, model, x, n_samples, steps, generator):
    """Replay with live masters and the caller's generator, or use the eager path."""
    proposals = steps * sampler.sweep_size
    # The tested runtime tracks explicit CUDA generators during capture automatically.
    if (
        not use_trajectory_graph(x.device)
        or not _sampler_graph_eligible(sampler, x)
        or execution.model is not model
        or not uses_precision(model)
        or not 2 <= proposals <= 8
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

        def draw():
            return sampler._trajectory(model, static, None, n_samples, steps, 0, generator, True)

        graph, output = _capture(draw, x.device, generator, execution.capture_operands)
        cached = execution.sampler_graph = (key, static, graph, output)
    _, static, graph, output = cached
    static.copy_(x)
    graph.replay()
    batch, logs, chains, *diagnostics = output
    # A subsequent draw may overwrite the pool. Publish independent outputs.
    return batch.clone(), logs.clone(), chains.clone(), *diagnostics


def replay_burn_in(sampler, model, x, logs, n_samples, steps, discard, generator):
    """Carry rank-local FP64 chains through capture-sized burn-in blocks."""
    block = 4
    if (
        not use_modern_inference_graph(x.device)
        or not _sampler_graph_eligible(sampler, x)
        or sampler.sweep_size != 1
        or type(model) is not NNBF
        or model.phase is not None
        or model.spin_restricted
        or not modern_fp64_lu_shape(model.order, len(x) * len(model.orbitals))
        or _rule_key(sampler.rule, sampler.space) is None
        or model_graph_key(None, model, x, block) is None
        or native_operator(x.device, "cublas_lu") is None
    ):
        return None

    if logs is None:
        logs = wavefunction_values(model, x)
    static_x, static_logs = x.clone(), logs.clone()

    def warm_chain():
        _, next_logs, next_x, _, failed, _ = sampler._trajectory(
            model, static_x, static_logs, len(x), 1, block - 1, generator, True
        )
        static_x.copy_(next_x)
        static_logs.copy_(next_logs)
        return failed

    graph, failed = _capture(warm_chain, x.device, generator)
    static_x.copy_(x)
    static_logs.copy_(logs)
    invalid = failed.new_zeros(())
    for _ in range(discard // block):
        graph.replay()
        invalid |= failed
    result = sampler._trajectory(
        model, static_x, static_logs, n_samples, steps, discard % block, generator, True
    )
    result[-1][1].bitwise_or_(invalid)
    return result
