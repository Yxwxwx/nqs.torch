"""Capture bounded, rank-local Metropolis trajectories on qualified CUDA devices."""

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

from nqs_torch._dispatch import (
    graph_kernels,
    modern_fp64_lu_shape,
    supports_graph_replay,
    use_fp64_sampler_graph,
    use_modern_inference_graph,
    use_row_amplitude_graph,
    use_trajectory_graph,
)
from nqs_torch._native import native_operator
from nqs_torch._precision.runtime import uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.hilbert import Space
from nqs_torch.memory import _forward_row_bytes
from nqs_torch.models import NNBF
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    DoubleExcitationRule,
    ExchangeRule,
    FermionHopRule,
    SpinExchangeRule,
    UniformExcitationRule,
)

from ._graph import has_plain_forward, model_graph_key, module_bindings, private_pool_bytes

_FP64_MAX_BLOCK_PROPOSALS = 12
_FP64_FALLBACK_BLOCK_PROPOSALS = 8
_TRAJECTORY_CHAINS = 256


def _born_rule_key(rule):
    # Only pure proposals with static shapes can safely be replayed or retried.
    if type(rule) is UniformExcitationRule:
        return (type(rule), rule.include_doubles)
    if type(rule) is SpinExchangeRule:
        return (type(rule),)
    if type(rule) is CompositeRule:
        parts = tuple(_born_rule_key(r) for r in rule.rules)
        if None not in parts:
            return (type(rule), parts, rule.probabilities)
    return None


@dataclass
class RowAmplitudeGraph:
    """One fixed-size deterministic forward, shared by successive Metropolis proposals."""

    entry: tuple | None = None
    captures: int = 0
    replays: int = 0
    budget: int = 0
    reserved_growth: int = 0
    _oversized: dict[str, tuple] = field(default_factory=dict)

    def _fits(self, kind, key, graph, before, *fixed):
        if not self.budget:
            return True
        device = fixed[0].device
        retained = private_pool_bytes(graph, device) + sum(t.nbytes for t in fixed if t is not None)
        growth = max(retained, torch.cuda.memory_reserved(device) - before)
        if growth > self.budget:
            self._oversized[kind] = key
            return False
        self.reserved_growth = growth
        return True

    @property
    def charged_bytes(self):
        return self.budget if self.entry is not None else 0

    def report(self):
        result = dict(
            entries=int(self.entry is not None), captures=self.captures, replays=self.replays
        )
        if self.budget:
            result.update(
                planned_bytes=self.budget,
                charged_bytes=self.charged_bytes,
                reserved_growth_bytes=self.reserved_growth,
            )
        return result

    def _key(self, family, rows, scales, chunk_size):
        from nqs_torch._precision.runtime import precision_identity

        if (
            getattr(family, "cuda_graph_safe", False) is not True
            or len(rows) > chunk_size
            or torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled()
            or torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active()
            or precision_identity() is not None
            or any(not has_plain_forward(m) or "amplitude" in vars(m) for m in family.modules())
        ):
            self.entry = None
            self.reserved_growth = 0
            return None
        tensors = (*family.parameters(), *family.buffers())
        if any(t.device != rows.device or torch.is_inference(t) for t in tensors):
            self.entry = None
            self.reserved_growth = 0
            return None
        with torch.cuda.device(rows.device):
            if torch.cuda.is_current_stream_capturing():
                return None
            stream = torch.cuda.current_stream()
            return (
                stream.cuda_stream,
                rows.device,
                rows.shape,
                None if scales is None else (scales.shape, scales.dtype),
                module_bindings(family, tensors),
            )

    def bind(self, family, rows, scales, chunk_size, evaluate):
        key = self._key(family, rows, scales, chunk_size)
        if key is None or self._oversized.get("rows") == key:
            return None
        with torch.cuda.device(rows.device):
            stream = torch.cuda.current_stream()
            if self.entry is None or self.entry[0] != key:
                if (
                    self.budget
                    and rows.nbytes + (0 if scales is None else scales.nbytes) > self.budget
                ):
                    return None
                self.entry = None
                self.reserved_growth = 0
                before = torch.cuda.memory_reserved(rows.device) if self.budget else 0
                fixed = rows.contiguous().clone()
                shift = None if scales is None else scales.contiguous().clone()
                graph = torch.cuda.CUDAGraph()
                side = torch.cuda.Stream(device=rows.device)
                side.wait_stream(stream)
                with torch.cuda.stream(side):
                    evaluate(family, fixed, shift, chunk_size)
                    with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                        output = evaluate(family, fixed, shift, chunk_size)
                stream.wait_stream(side)
                output.record_stream(stream)
                if not self._fits("rows", key, graph, before, fixed, shift):
                    return None
                self.entry = key, graph, fixed, shift, output
                self.captures += 1
            _, graph, fixed, shift, output = self.entry
            if shift is not None:
                shift.copy_(scales)

        def replay(x):
            fixed.copy_(x)
            graph.replay()
            self.replays += 1
            return output.clone()

        return replay

    def proposals(self, model, rows):
        """Leave proposal generation, RNG and acceptance outside the log graph."""

        def logs(model, x, scale, chunk):
            return wavefunction_values(model, x)

        replay = self.bind(model, rows, None, len(rows), logs)
        if replay is not None:
            return lambda current, log_psi, proposed: replay(proposed)
        return None

    def born_steps(self, family, space, rule, generator, x, lu, phi, scales, chunk, step, count):
        """Run a single retained Born batch. Repeat eagerly on any range risk."""
        if type(space) is not Space or phi.dtype != torch.float64:
            return None
        proposal = _born_rule_key(rule)
        if proposal is None:
            return None
        key = self._key(family, x, scales, chunk)
        if key is None:
            return None
        key = (key, id(space), id(rule), proposal, id(generator))
        if self._oversized.get("steps") == key:
            return None
        inputs = x, lu, phi, scales
        with torch.cuda.device(x.device):
            if self.entry is None or self.entry[0] != key:
                if (
                    self.budget
                    and sum(v.nbytes for v in inputs) + 3 * len(x) * x.element_size() > self.budget
                ):
                    return None
                self.entry = None
                self.reserved_growth = 0
                before = torch.cuda.memory_reserved(x.device) if self.budget else 0
                fixed = tuple(v.contiguous().clone() for v in inputs)
                tally = x.new_zeros(3, len(x))

                def draw():
                    next_state = step(*fixed[:3], None, None, capture=(fixed[3], tally))
                    for dst, value in zip(fixed[:3], next_state[:3], strict=True):
                        dst.copy_(value)

                graph, _ = _capture(draw, x.device, generator, register_generator=True)
                if not self._fits("steps", key, graph, before, *fixed, tally):
                    return None
                # Retain the exact rule and space owning the captured device tables.
                self.entry = key, graph, fixed, tally, (space, rule, generator)
                self.captures += 1
            _, graph, fixed, tally, _ = self.entry
            for dst, src in zip(fixed, inputs, strict=True):
                dst.copy_(src)
            tally.zero_()
            rng = generator.get_state()
            for _ in range(count):
                graph.replay()
            self.replays += count
            accepted, risks = torch.stack((tally[0].sum(), tally[2].sum())).tolist()
            if risks:
                # No graph-owned state or RNG advancement escapes a failed trial.
                generator.set_state(rng)
                return None
            return fixed[0].clone(), fixed[1].clone(), accepted, tally[1].clone()


def _capture(draw, device, generator, operands=nullcontext, *, register_generator=False, pool=None):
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
        # PyTorch 2.14 tracks used generators during capture and registration is a no-op.
        if register_generator and not supports_graph_replay():
            graph.register_generator_state(generator)
        with (
            torch.cuda.device(device),
            graph_kernels(),
            operands(),
            torch.cuda.graph(graph, pool=pool, stream=side, capture_error_mode="thread_local"),
        ):
            output = draw()
    finally:
        generator.set_state(rng)
    return graph, output


@dataclass
class _FP64BlockEntry:
    stream: torch.cuda.Stream
    static_x: torch.Tensor
    static_logs: torch.Tensor
    static_counters: torch.Tensor
    graph: torch.cuda.CUDAGraph
    estimated_bytes: int


@dataclass
class SamplerGraphCache:
    """Bounded LRU cache for FP64 short-block Metropolis CUDA Graphs across RNG streams."""

    budget: int = 64 << 20
    max_entries: int = 4
    entries: OrderedDict = field(default_factory=OrderedDict)
    charged_bytes: int = 0
    reserved_growth: int = 0
    captures: int = 0
    replays: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    invalidations: dict[str, int] = field(default_factory=dict)
    last_decision: dict | None = None

    def clear(self) -> None:
        self.entries.clear()
        self.charged_bytes = 0
        self.reserved_growth = 0

    def set_budget(self, budget: int) -> None:
        self.budget = int(budget)
        self._trim(0)

    def _account(self) -> None:
        # Graphs on the same stream share a private pool. Count it only once.
        pools = {}
        fixed = estimated = 0
        for entry in self.entries.values():
            pool = entry.graph.pool()
            if pool not in pools:
                pools[pool] = private_pool_bytes(entry.graph, entry.static_x.device)
            fixed += entry.static_x.nbytes + entry.static_logs.nbytes + entry.static_counters.nbytes
            estimated += entry.estimated_bytes
        self.reserved_growth = sum(pools.values()) + fixed
        self.charged_bytes = max(self.reserved_growth, estimated)

    def _trim(self, needed_bytes: int) -> None:
        limit = self.max_entries - int(needed_bytes > 0)
        while self.entries and (
            len(self.entries) > limit or self.charged_bytes + needed_bytes > self.budget
        ):
            self.entries.popitem(last=False)
            self.evictions += 1
            self._account()

    def _note_decline(self, reason: str, **extra) -> None:
        self.invalidations[reason] = self.invalidations.get(reason, 0) + 1
        self.last_decision = {"path": "eager", "reason": reason, **extra}

    def _pool_for(self, stream):
        for entry in self.entries.values():
            if entry.stream == stream:
                return entry.graph.pool()
        return torch.cuda.graph_pool_handle()

    def report(self) -> dict:
        return {
            "planned_bytes": self.budget,
            "charged_bytes": self.charged_bytes,
            "reserved_growth_bytes": self.reserved_growth,
            "entries": len(self.entries),
            "max_entries": self.max_entries,
            "captures": self.captures,
            "replays": self.replays,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "invalidations": dict(self.invalidations),
            "last_decision": None if self.last_decision is None else self.last_decision.copy(),
        }


def sampler_graph_workspace(current, device, budget, model, chains, sites):
    """Allocate or resize a bounded FP64 Metropolis graph cache for MCState MemoryPolicy."""
    if budget < (8 << 20) or not use_fp64_sampler_graph(device):
        return None
    if chains > _TRAJECTORY_CHAINS:
        # Long chain batches exceed the trajectory cache. Keep proposals and RNG eager.
        if getattr(model, "cuda_graph_safe", False) is not True or not use_row_amplitude_graph(
            device, chains
        ):
            return None
        requested = (32 << 20) + 4 * chains * _forward_row_bytes(model, sites)
        if requested > budget:
            return None
        if isinstance(current, RowAmplitudeGraph) and current.budget == requested:
            return current
        return RowAmplitudeGraph(budget=requested)
    budget = min(64 << 20, budget)
    if not isinstance(current, SamplerGraphCache):
        return SamplerGraphCache(budget=budget, max_entries=4)
    current.set_budget(budget)
    return current


def _rule_key(rule, space):
    if type(rule) is CompositeRule:
        children = tuple(_rule_key(child, space) for child in rule.rules)
        if all(child is not None for child in children):
            return id(rule), rule.probabilities, children
    if type(rule) is FermionHopRule:
        return id(rule), rule.pairs, rule.active
    if type(rule) in (DoubleExcitationRule, ExchangeRule) or (
        type(rule) is ConstrainedRule and not space.axes
    ):
        return id(rule)
    return None


def _sampler_graph_eligible(sampler, x, *, min_chains=64):
    return (
        min_chains <= len(x) <= _TRAJECTORY_CHAINS
        and x.is_contiguous()
        and type(sampler.space) is Space
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and not torch.is_inference_mode_enabled()
        and not torch.compiler.is_compiling()
    )


def _fp64_block_size(sweep_size: int) -> int:
    if sweep_size <= _FP64_MAX_BLOCK_PROPOSALS:
        return sweep_size
    return _FP64_FALLBACK_BLOCK_PROPOSALS


def _estimate_fp64_block_bytes(model, x: torch.Tensor, logs: torch.Tensor, block: int) -> int:
    static_bytes = x.numel() * x.element_size() + logs.numel() * logs.element_size() + 16
    width = sum(layer.out_features for layer in model.modules() if type(layer) is torch.nn.Linear)
    workspace_bytes = max(4 << 20, len(x) * (block + 1) * max(width, 64) * 8)
    return static_bytes + workspace_bytes


def replay_fp64_trajectory(
    cache: SamplerGraphCache,
    sampler,
    model,
    x: torch.Tensor,
    logs: torch.Tensor | None,
    n_samples: int,
    steps: int,
    discard: int,
    generator: torch.Generator,
):
    """Run FP64 Metropolis trajectories via bounded short-block CUDA Graph replay.

    Supports multiple concurrent RNG streams (e.g. production, endpoint measurement,
    shadow validation) without mutual cache eviction, preserves exact RNG and
    failure-coordination semantics, and preallocates output buffers.
    """
    if not use_fp64_sampler_graph(x.device):
        cache._note_decline("unsupported_device_or_runtime")
        return None
    if not _sampler_graph_eligible(sampler, x, min_chains=32):
        cache._note_decline("ineligible_sampler_or_batch", n_chains=len(x))
        return None
    if uses_precision(model):
        cache._note_decline("mixed_precision_active")
        return None
    rule = _rule_key(sampler.rule, sampler.space)
    if rule is None:
        cache._note_decline("unsupported_rule", rule=type(sampler.rule).__name__)
        return None
    block = _fp64_block_size(sampler.sweep_size)
    model_key = model_graph_key(None, model, x, block)
    if model_key is None:
        cache._note_decline("ineligible_model", model=type(model).__name__)
        return None

    if logs is None:
        logs = wavefunction_values(model, x)
    logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)

    current = torch.cuda.current_stream(x.device)
    space = sampler.space
    stream_key = (
        generator,
        current,
        tuple(x.shape),
        logs.dtype,
        block,
        sampler.sampling_power,
        id(space),
        space.dims,
        space.target,
        space.operations,
        rule,
        model_key,
    )

    entry = cache.entries.get(stream_key)

    from nqs_torch._kernels.triton.sampler.metropolis import advance

    if entry is None:
        cache.misses += 1
        est_bytes = _estimate_fp64_block_bytes(model, x, logs, block)
        if est_bytes > cache.budget or cache.max_entries < 1:
            cache._note_decline(
                "budget_exceeded", required_bytes=est_bytes, budget_bytes=cache.budget
            )
            return None
        cache._trim(est_bytes)
        static_x = x.clone()
        static_logs = logs.clone()
        static_counters = x.new_zeros(2)
        static_count, static_invalid = static_counters.unbind()
        power = sampler.sampling_power

        def run_block():
            cur_x, cur_logs = static_x, static_logs
            for _ in range(block):
                candidate, trial, legal, correction = sampler._proposal(
                    model, cur_x, cur_logs, generator
                )
                u = torch.rand(
                    len(cur_x), device=cur_x.device, dtype=torch.float64, generator=generator
                )
                cur_x, cur_logs = advance(
                    cur_x,
                    candidate,
                    cur_logs,
                    trial,
                    legal,
                    correction,
                    u,
                    power,
                    static_invalid,
                    static_count,
                )
            static_x.copy_(cur_x)
            static_logs.copy_(cur_logs)
            return None

        pool = cache._pool_for(current)
        try:
            graph, _ = _capture(
                run_block,
                x.device,
                generator,
                register_generator=True,
                pool=pool,
            )
        except RuntimeError as exc:
            cache._account()
            cache._trim(0)
            cache._note_decline("capture_failed", error=str(exc))
            return None
        entry = _FP64BlockEntry(
            stream=current,
            static_x=static_x,
            static_logs=static_logs,
            static_counters=static_counters,
            graph=graph,
            estimated_bytes=est_bytes,
        )
        cache.entries[stream_key] = entry
        cache.captures += 1
        cache._account()
        cache._trim(0)
        if stream_key not in cache.entries:
            cache._note_decline("budget_exceeded", budget_bytes=cache.budget)
            return None
    else:
        cache.hits += 1
        cache.entries.move_to_end(stream_key)

    static_x = entry.static_x
    static_logs = entry.static_logs
    static_counters = entry.static_counters
    static_count, static_invalid = static_counters.unbind()
    graph = entry.graph

    static_x.copy_(x)
    static_logs.copy_(logs)
    static_counters.zero_()
    valid = torch.isfinite(logs.real) | (logs.real == -torch.inf)
    if logs.is_complex():
        valid = valid & torch.isfinite(logs.imag)
    static_invalid.copy_(~valid.all())

    n_chains, sites = x.shape
    out_states = x.new_empty((steps, n_chains, sites))
    out_logs = logs.new_empty((steps, n_chains))

    blocks_per_sweep, rem_per_sweep = divmod(sampler.sweep_size, block)
    power = sampler.sampling_power
    total_replays = 0

    for i in range(discard + steps):
        if i == discard and discard > 0:
            # Keep accumulated burn-in invalid flag; count only post-discard acceptances.
            static_count.zero_()
        for _ in range(blocks_per_sweep):
            graph.replay()
            total_replays += 1
        if rem_per_sweep:
            cur_x, cur_logs = static_x, static_logs
            rem_count = static_count if i >= discard else None
            for _ in range(rem_per_sweep):
                candidate, trial, legal, correction = sampler._proposal(
                    model, cur_x, cur_logs, generator
                )
                u = torch.rand(n_chains, device=x.device, dtype=torch.float64, generator=generator)
                cur_x, cur_logs = advance(
                    cur_x,
                    candidate,
                    cur_logs,
                    trial,
                    legal,
                    correction,
                    u,
                    power,
                    static_invalid,
                    rem_count,
                )
            static_x.copy_(cur_x)
            static_logs.copy_(cur_logs)
        if i >= discard:
            out_states[i - discard].copy_(static_x)
            out_logs[i - discard].copy_(static_logs)

    cache.replays += total_replays
    cache.last_decision = {
        "path": "fp64_short_block_graph",
        "block_proposals": block,
        "blocks_per_sweep": blocks_per_sweep,
        "remainder_proposals": rem_per_sweep,
        "replays_this_call": total_replays,
    }

    flat_states = out_states.reshape(steps * n_chains, sites)[:n_samples]
    flat_logs = out_logs.reshape(steps * n_chains)[:n_samples]
    static_invalid |= (flat_logs.real == -torch.inf).any()
    # Publish independent outputs so subsequent replays never overwrite live state/counters.
    counters_out = static_counters.clone()
    count_out, invalid_out = counters_out.unbind()
    return flat_states, flat_logs, static_x.clone(), count_out, invalid_out, counters_out


def replay_trajectory(execution, sampler, model, x, n_samples, steps, discard, generator):
    """Replay with live masters and the caller's generator, or use the eager path."""
    proposals = (steps + discard) * sampler.sweep_size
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
        discard,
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
            return sampler._trajectory(
                model, static, None, n_samples, steps, discard, generator, True
            )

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
