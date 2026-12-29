"""Batched local energy from Hamiltonian rows and a user wavefunction."""

from collections.abc import Callable, MutableMapping
from contextlib import nullcontext
from math import isfinite
from operator import index
from typing import Literal, NamedTuple

import torch

# The profiler exposes its hot-path flag through a private PyTorch API.
from torch.autograd import _profiler_enabled  # pyright: ignore[reportPrivateImportUsage]

from .._dispatch import (
    TRITON_DIRECT_LATTICE_MAX_BATCH,
    packed_direct_value_budget,
    spatial_tile_rows,
    use_nvidia_triton,
    validate_execution,
)
from ..hamiltonian import Connections, PackedRows
from ..hamiltonian._local_rows import (
    configurations_for_rows,
    direct_plan,
    exact_rows,
    semistochastic_rows,
)
from ..hamiltonian._packed import unpack
from ..hamiltonian._providers import _RowOperator
from ..memory import (
    MemoryPolicy,
    _device_policy,
    _forward_chunk,
    _forward_row_bytes,
    _inference_budget,
    _inference_workspace,
    _model_tensors,
    _resource_limit,
    _storage_bytes,
    _ValueTuning,
)
from ..wavefunction import packed_spatial_order, prepare_neighbors
from . import _packed_sampling
from ._amplitudes import AmplitudeCache
from ._packed_sampling import (
    _draw_blocks,
    _join_offsets,
    _join_sampled_rows,
    _occupation_prior,
    _sample_packed_block,
)
from ._reduction import _checked_results, _reduce_exact, _torch_rows
from ._sampling import check_generator, direct_events, event_terms, row_events
from ._values import (
    _distinct_packed_states,
    _evaluate_packed,
    _evaluate_states,
    _neighbor_logs,
    _on_row_device,
    _unique_state_rows,
)

_PACKED_STOCHASTIC_EVENTS = 1 << 20


class _Values(NamedTuple):
    chunk: int
    cache: AmplitudeCache | None
    workspace: int | None
    decode_limit: int | None
    graph: object
    tuning: _ValueTuning | None
    share: Callable | None


def _exact_windows(query, x, blocks_per_window):
    """Combine bounded provider blocks before the deterministic value pass."""
    if blocks_per_window == 1:
        for batch in x.split(query.row_chunk):
            yield batch, query.evaluate(batch)
        return
    for window in x.split(query.row_chunk * blocks_per_window):
        parts = tuple((batch, query.evaluate(batch)) for batch in window.split(query.row_chunk))
        results = [result for _, result in parts]
        if len(results) <= 1:
            yield from parts
            continue
        packed = isinstance(results[0], PackedRows)
        if packed:
            if any(
                not isinstance(result, PackedRows) or result.bits != results[0].bits
                for result in results
            ):
                yield from parts
                continue
            blocks = [result.connections for result in results]
        else:
            if any(isinstance(result, PackedRows) for result in results):
                yield from parts
                continue
            blocks = results
        if any(
            type(block) is not type(blocks[0])
            or block.values.shape[1:] != blocks[0].values.shape[1:]
            for block in blocks
        ):
            yield from parts
            continue
        # Padded rows store a fixed-width value matrix and have no offset field.
        values = [block.values for block in blocks]
        fields = dict(
            diagonal=torch.cat([block.diagonal for block in blocks]),
            states=torch.cat([block.states for block in blocks], dim=-1 if packed else 0),
            values=torch.cat(values),
        )
        if blocks[0].row_offsets is not None:
            fields["row_offsets"] = _join_offsets([block.row_offsets for block in blocks], values)
        joined = blocks[0]._replace(**fields)
        result = (
            PackedRows(torch.cat([r.centers for r in results], dim=-1), joined, results[0].bits)
            if packed
            else joined
        )
        del parts, results, blocks, fields, values
        yield window, result
        del result, joined


def _packed_stochastic(
    provider,
    model,
    x,
    chunk_size,
    threshold,
    n_draws,
    generator,
    *,
    direct,
    evaluation,
    coefficient_size,
):
    from .._kernels.triton.local_energy.reduce import reduce_rows

    energies, statuses = [], []
    slots = provider.packed_slots if direct else provider.slots
    value_budget = packed_direct_value_budget(x.device) if direct else 1 << 24
    draw_slots = getattr(provider, "draw_slots", slots)
    row_chunk = min(chunk_size, max(1, value_budget // max(draw_slots, n_draws)))
    if direct and hasattr(provider, "draw_limit"):
        row_chunk = min(row_chunk, provider.draw_limit(n_draws))
    draw_rows = min(len(x), row_chunk)
    event_limit = _PACKED_STOCHASTIC_EVENTS
    workspace = evaluation.workspace
    if workspace is not None:
        # Account for the producer, selected paths, and old/new event tables.
        code_size = 8 * ((provider.bits * x.shape[1] + 63) // 64)
        event_bytes = 5 * (code_size + coefficient_size + 24)
        strong_slots = min(slots, getattr(provider, "strong_slots", slots))
        row_bytes = (
            slots * (coefficient_size + 8) + n_draws * 16 + (strong_slots + n_draws) * event_bytes
        )
        row_bytes += getattr(provider, "extra_row_bytes", 0)
        peak_block = draw_rows * row_bytes
        tuned = _inference_budget.get() is not None
        if not direct and (peak_block > workspace or (tuned and 1 < draw_rows < len(x))):
            # Keep one CUDA draw per original batch, even if available memory
            # drops between VMC steps. Direct proposals interleave other draws.
            levels_bytes = draw_rows * 16 * n_draws
            capacity = (workspace - levels_bytes) // row_bytes
            # Reserve half for deduplication if the draw still fits in at most four passes.
            if tuned and 4 * (capacity // 2) >= draw_rows:
                capacity //= 2
            row_chunk = min(draw_rows, capacity)
            peak_block = row_chunk * row_bytes + (levels_bytes if row_chunk < draw_rows else 0)
        if row_chunk < 1 or peak_block > workspace:
            raise MemoryError("local energy budget cannot hold the stochastic proposal block")
        available = (workspace - peak_block) // event_bytes
        event_limit = available if tuned else min(event_limit, available)
    record = torch.profiler.record_function if _profiler_enabled() else nullcontext
    candidate_budget = None if workspace is None else workspace // 4
    site_amplitudes = None
    if not direct and (candidate_budget is None or candidate_budget >= provider.slots * 40):
        # The candidate slice size does not constrain the separate frequency reduction.
        site_amplitudes = _occupation_prior(provider, x, workspace)
    blocks, retained, stop = [], 0, 0
    for batch, levels in _draw_blocks(x, draw_rows, row_chunk, n_draws, generator):
        with record("local_energy.connections"):
            block = _sample_packed_block(
                provider,
                batch,
                threshold,
                n_draws,
                generator,
                direct=direct,
                candidate_budget=candidate_budget,
                site_amplitudes=site_amplitudes,
                levels=levels,
            )
            blocks.append(block)
            retained += len(block[4])
            stop += len(batch)
            del levels, block
            # Neighbor amplitudes can be reused across row blocks without sharing draws.
            if stop < len(x) and retained < event_limit:
                continue
            centers, diagonal, offsets, keys, values, reweight, capacity = _join_sampled_rows(
                blocks
            )
            blocks.clear()
            retained = 0
        with record("local_energy.wavefunction"):
            logs, inverse = _evaluate_packed(
                model,
                centers,
                keys,
                x.shape[1],
                provider.bits,
                evaluation.chunk,
                evaluation.cache,
                decode_limit=evaluation.decode_limit,
                graph=evaluation.graph,
                tuning=evaluation.tuning,
                share=evaluation.share,
            )
        with record("local_energy.reduction"):
            energy, code = reduce_rows(
                diagonal, offsets, values, logs, inverse, capacity, reweight, validate=direct
            )
        del centers, diagonal, offsets, keys, values, reweight, logs, inverse
        energies.append(energy)
        statuses.append(code)
    return _checked_results(energies, statuses)


def _tensor_estimate(
    H,
    model,
    x,
    chunk_size,
    execution,
    method,
    threshold,
    n_draws,
    generator,
    dims,
    evaluation,
):
    row_chunk = min(chunk_size, 64, max(1, (1 << 17) // max(1, n_draws)))
    draw_rows = None
    compress = False
    plan = connections = None
    if method == "direct":
        plan, packed_direct = direct_plan(
            H, threshold=threshold, device=x.device, execution=execution
        )
        if packed_direct is not None and 0 < n_draws <= 4096:
            return _packed_stochastic(
                packed_direct,
                model,
                x,
                chunk_size,
                threshold,
                n_draws,
                generator,
                direct=True,
                evaluation=evaluation,
                coefficient_size=H.dtype.itemsize,
            )
        row_chunk = min(row_chunk, getattr(plan, "row_chunk", 64))
    else:
        nvidia = n_draws > 0 and use_nvidia_triton(x.device, execution)
        connections, capacity, logical = semistochastic_rows(H, x, execution, nvidia)
        if logical is not None and logical.slots and 0 < n_draws <= 4096:
            return _packed_stochastic(
                logical,
                model,
                x,
                chunk_size,
                threshold,
                n_draws,
                generator,
                direct=False,
                evaluation=evaluation,
                coefficient_size=H.dtype.itemsize,
            )
        row_chunk = min(row_chunk, max(1, (1 << 20) // max(1, capacity)))
        if (
            nvidia
            and capacity
            and len(x) > row_chunk
            and not torch.are_deterministic_algorithms_enabled()
        ):
            # Two windows can overlap while exchanging provider, event and unique-state buffers.
            available = _packed_sampling._STOCHASTIC_CANDIDATE_BYTES
            if evaluation.workspace is not None:
                available = min(available, evaluation.workspace // 2)
            counted = n_draws >= 4 * capacity
            events = capacity if counted else capacity + n_draws
            per_row = events * (48 * x.shape[1] + 384) + (32 * n_draws if counted else 0)
            limit = min(
                chunk_size,
                1024,
                (1 << (21 if counted else 17)) // n_draws,
                available // per_row,
            )
            if limit >= 2 * row_chunk:
                compress = counted
                draw_rows = row_chunk
                row_chunk *= limit // row_chunk

    energies, statuses = [], []
    record = torch.profiler.record_function if _profiler_enabled() else nullcontext
    for batch in x.split(row_chunk):
        with record("local_energy.connections"):
            packed = None
            if plan is None:
                assert connections is not None
                result = connections(batch)
                if isinstance(result, PackedRows):
                    packed = result
                    exact = packed.connections._replace(
                        states=packed.connections.states.movedim(-1, 0)
                    )
                else:
                    exact = result
                diagonal, strong, weak = row_events(
                    exact, threshold, n_draws, generator, draw_rows=draw_rows, compress=compress
                )
            else:
                diagonal, strong, weak = direct_events(plan, batch, n_draws, generator)
            bra, targets, values, multiplier = event_terms(strong, weak, n_draws)
            # Explicit bra indices replace row offsets for this reduction.
            rows = Connections(diagonal, None, targets, values)  # pyright: ignore[reportArgumentType]
            reduction = dict(bra=bra, log_multiplier=multiplier)
        with record("local_energy.wavefunction"):
            inverse = None
            if packed and len(rows.values):
                # Preserve event order and multiplicities while decoding only distinct kets.
                states, inverse = _distinct_packed_states(
                    packed.centers,
                    targets.movedim(0, -1),
                    x.shape[1],
                    packed.bits,
                    use_nvidia_triton(x.device, execution),
                )
            elif len(rows.values):
                states = torch.cat((batch, rows.states))
                states, inverse = _unique_state_rows(states, dims, execution)
            else:
                states = batch
            logs = _evaluate_states(
                model,
                states,
                evaluation.chunk,
                evaluation.cache,
                execution,
                allow_graph=evaluation.workspace is None,
                graph=evaluation.graph,
            )
        with record("local_energy.reduction"):
            energy, codes = _torch_rows(rows, len(batch), logs, inverse, H.dtype, **reduction)
        energies.append(energy)
        statuses.append(codes)
    return _checked_results(energies, statuses)


@torch.no_grad()
def local_energy(
    H: _RowOperator,
    model: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    chunk_size: int | Literal["auto"] | None = None,
    execution: str = "auto",
    method: str = "exact",
    threshold: float = 0.0,
    n_draws: int = 100,
    generator: torch.Generator | None = None,
    amplitude_cache_bytes: int | Literal["auto"] = 0,
    cache_info: MutableMapping[str, int] | None = None,
    memory: MemoryPolicy | Literal["auto"] | None = "auto",
) -> torch.Tensor:
    """Evaluate per-sample Hψ/ψ from integer site IDs [B,L] and a logψ callable.

    The callable returns log|ψ| plus, for complex output, i times the phase.
    A log magnitude of -inf denotes a node. Center nodes are reported by row;
    neighbors at nodes contribute zero. The model must be deterministic per
    configuration. Amplitudes live only within this call, and train/eval mode
    remains under the caller's control. chunk_size bounds each model forward.
    Exact is the default. Semistochastic draws from weak coalesced matrix elements;
    direct draws from a provider's paths. Both keep the diagonal exact, and a zero
    threshold selects exact evaluation without consuming the caller's generator.
    Compact exact rows in automatic execution can use a model's optional
    ``prepare_neighbors`` method; other paths use its ordinary forward.
    With a MemoryPolicy, the exact evaluator bounds its declared workspaces.
    Set chunk_size or amplitude_cache_bytes to "auto" to let the policy choose.
    """
    device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
    policy = _device_policy(memory, device)
    if chunk_size is None:
        chunk_size = "auto" if policy is not None and device.type == "cuda" else 4096
    return _local_energy(
        H,
        model,
        x,
        chunk_size=chunk_size,
        execution=execution,
        method=method,
        threshold=threshold,
        n_draws=n_draws,
        generator=generator,
        amplitude_cache_bytes=amplitude_cache_bytes,
        cache_info=cache_info,
        memory=policy,
    )


def _energy_workspace(memory, H, model, x, known, chunk_cap, cache_cap, cache_info):
    model_storage = _model_tensors(model)
    resident = _storage_bytes(x.device, (x, *model_storage, *(known or ())))
    limit = memory._limit(x.device, resident, reuse_segments=True)
    # Output, row status, and final concatenation coexist. Center logs may be
    # copied and ordered into full int64 keys even when the optional cache is off.
    retained = len(x) * 2 * (H.dtype.itemsize + 4)
    if known is not None:
        retained += len(known[0]) * 2 * (8 * x.shape[1] + known[1].element_size())
    workspace = limit - resident - retained
    forward = _forward_chunk(model, x.device, x.shape[1], workspace, chunk_cap, tune=memory.tune)
    if forward < 1:
        row_bytes = _forward_row_bytes(model, x.shape[1])
        raise MemoryError(
            f"local energy needs at least {resident + retained + 4 * row_bytes} bytes"
        )
    # The table, lookup and replacement tables may overlap. Leave the other
    # workspace for provider output and deterministic deduplication/decoding.
    cache = min(cache_cap, workspace // 16)
    if cache_info is not None:
        cache_info.update(
            requested_budget_bytes=memory.budget_bytes,
            effective_budget_bytes=limit,
            accounted_resident_bytes=resident,
            forward_chunk=forward,
            cache_capacity_bytes=cache,
        )
    return forward, cache, workspace // 4


@torch.no_grad()
@_on_row_device
def _local_energy(
    H,
    model,
    x,
    *,
    chunk_size,
    execution,
    method,
    threshold,
    n_draws,
    generator,
    amplitude_cache_bytes: int | Literal["auto"] = 0,
    cache_info=None,
    known=None,
    memory: MemoryPolicy | None = None,
    graph=None,
    validated_dims=None,
    tuning=None,
    share=None,
):
    budget = _resource_limit(
        amplitude_cache_bytes, 1 << 62, name="amplitude_cache_bytes", memory=memory, allow_zero=True
    )
    automatic = chunk_size == "auto"
    chunk_size = _resource_limit(chunk_size, 4096, name="chunk_size", memory=memory)
    validate_execution(execution)
    if method != "exact":
        if method not in ("semistochastic", "direct"):
            raise ValueError("method must be 'exact', 'semistochastic' or 'direct'")
        threshold = float(threshold)
        n_draws = index(n_draws)
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if n_draws < 0:
            raise ValueError("n_draws must be nonnegative")
        if threshold == 0:
            method = "exact"
    if validated_dims is None:
        x, dims = configurations_for_rows(H, x, execution)
    else:
        dims = validated_dims
    if method != "exact":
        check_generator(generator, x.device)
    if not len(x):
        return x.new_empty(0, dtype=H.dtype)
    workspace, decode_limit, forward = None, None, chunk_size
    if memory is not None:
        if method != "exact" and amplitude_cache_bytes == "auto":
            budget = 0
        # Proposal layout governs the explicit generator. A deterministic
        # forward budget may not change that layout.
        forward_cap = chunk_size
        if automatic and memory.tune and x.device.type == "cuda":
            forward_cap = 8192 if method == "exact" or tuning is None else chunk_size
            if (
                execution == "auto"
                and (tile := spatial_tile_rows(x.device))
                and packed_spatial_order(model) is not None
                and not torch.are_deterministic_algorithms_enabled()
            ):
                forward_cap = tile
        forward, budget, workspace = _energy_workspace(
            memory, H, model, x, known, forward_cap, budget, cache_info
        )
        decode_limit = max(1, workspace // (8 * max(1, x.shape[1])))
    inference_budget = (
        workspace if memory is not None and memory.tune and x.device.type == "cuda" else None
    )
    if method != "exact":
        cache = (
            AmplitudeCache(getattr(H, "space", None), budget, known, cache_info)
            if budget or known is not None or cache_info is not None
            else None
        )
        with _inference_workspace(inference_budget):
            return _tensor_estimate(
                H,
                model,
                x,
                chunk_size,
                execution,
                method,
                threshold,
                n_draws,
                generator,
                dims,
                _Values(forward, cache, workspace, decode_limit, graph, tuning, share),
            )

    energies, statuses = [], []
    nvidia = use_nvidia_triton(x.device, execution)
    query = exact_rows(H, x, min(chunk_size, forward), execution, nvidia)
    chunk_size = forward
    window_blocks = 1
    # Bound row work using a worst-case unpacked int64 target and its intermediates.
    event_bytes = 4 * (8 * x.shape[1] + H.dtype.itemsize + 24)
    if workspace is not None and memory is not None:
        if query.capacity is not None:
            rows = workspace // (event_bytes * max(1, query.capacity))
            if rows < 1:
                raise MemoryError("local energy budget cannot hold one connection row")
            query = query._replace(row_chunk=min(query.row_chunk, rows))
            if memory.tune:
                window_blocks = min(4, rows // query.row_chunk)
    prepare = prepare_neighbors.resolve(model) if execution == "auto" else None
    if prepare is not None and workspace is not None:
        neighbor_limit = getattr(model, "neighbor_cache_bytes", None)
        if neighbor_limit is not None and not (
            type(neighbor_limit) is int and 0 < neighbor_limit <= workspace
        ):
            prepare = None
        elif amplitude_cache_bytes not in (0, "auto"):
            prepare = None
        else:
            # prepare_neighbors receives all centers in one call.
            window_blocks = min(window_blocks, max(1, chunk_size // query.row_chunk))
    if cache_info is not None and workspace is not None:
        cache_info.update(
            row_chunk=query.row_chunk,
            decode_chunk_bound=decode_limit,
            window_rows=query.row_chunk * window_blocks,
        )
    if amplitude_cache_bytes == "auto" and (
        prepare is not None or len(x) <= query.row_chunk * window_blocks
    ):
        # A single window already coalesces target states before the forward.
        # There is no subsequent window that could reuse its amplitude table.
        budget = 0
        if cache_info is not None:
            cache_info["cache_capacity_bytes"] = 0
    cache = (
        AmplitudeCache(getattr(H, "space", None), budget, known, cache_info)
        if budget or known is not None or cache_info is not None
        else None
    )
    record = torch.profiler.record_function if _profiler_enabled() else nullcontext
    windows = _exact_windows(query, x, window_blocks)
    while True:
        with record("local_energy.connections"):
            event = next(windows, None)
            if event is None:
                break
            batch, result = event
            del event
            packed = result if isinstance(result, PackedRows) else None
            rows = result.connections if isinstance(result, PackedRows) else result
            if workspace is not None and rows.values.numel() * event_bytes > workspace:
                raise MemoryError("local energy connections exceeded the planned row workspace")

        with record("local_energy.wavefunction"), _inference_workspace(inference_budget):
            inverse = None
            states = None
            logs = (
                _neighbor_logs(
                    prepare, batch, rows, chunk_size, bits=packed.bits if packed else None
                )
                if prepare is not None
                else None
            )
            if logs is None and query.stream and packed is not None:
                logs, inverse = _evaluate_packed(
                    model,
                    packed.centers,
                    rows.states,
                    x.shape[1],
                    packed.bits,
                    chunk_size,
                    cache,
                    decode_limit=decode_limit,
                    graph=graph,
                    tuning=tuning,
                )
            elif logs is None:
                if packed is not None and rows.values.numel():
                    if (
                        query.padded_lattice
                        and len(batch) <= TRITON_DIRECT_LATTICE_MAX_BATCH
                        and rows.row_offsets is None
                    ):
                        states = torch.cat((batch, unpack(rows.states, x.shape[1], packed.bits)))
                    else:
                        states, inverse = _distinct_packed_states(
                            packed.centers, rows.states, x.shape[1], packed.bits, nvidia
                        )
                else:
                    states = torch.cat((batch, rows.states)) if len(rows.values) else batch
                    if len(rows.values) and (execution == "auto" or not query.compiled):
                        states, inverse = _unique_state_rows(states, dims, execution)
                logs = _evaluate_states(
                    model,
                    states,
                    chunk_size,
                    cache,
                    execution,
                    allow_graph=workspace is None,
                    graph=graph,
                )
        with record("local_energy.reduction"):
            energy, code = _reduce_exact(
                rows,
                len(batch),
                logs,
                inverse,
                H.dtype,
                query,
                nvidia,
                execution,
                packed is not None,
            )
        energies.append(energy)
        statuses.append(code)
        del result, rows, logs, inverse, packed, states

    return _checked_results(energies, statuses)
