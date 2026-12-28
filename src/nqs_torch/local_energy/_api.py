"""Batched local energy from Hamiltonian rows and a user wavefunction."""

from collections.abc import Callable
from contextlib import nullcontext
from functools import wraps
from itertools import accumulate
from math import isfinite, prod
from operator import index
from typing import Literal, NamedTuple

import numpy as np
import torch

# The profiler exposes its hot-path flag through a private PyTorch API.
from torch.autograd import _profiler_enabled  # pyright: ignore[reportPrivateImportUsage]

from .._dispatch import (
    TRITON_COMPACT_MAX_EDGES_WITHOUT_CAPACITY,
    TRITON_DIRECT_LATTICE_MAX_BATCH,
    packed_direct_value_budget,
    spatial_tile_rows,
    use_balanced_spatial_split,
    use_nvidia_triton,
    use_spatial_inference,
    use_triton_reduction,
    validate_execution,
)
from .._module_guards import has_plain_tree
from .._precision.failure import NumericalValueError
from .._precision.runtime import precision_identity, uses_precision
from .._wavefunction import check_wavefunction_values, wavefunction_values
from ..hamiltonian import Connections, PackedRows, PaddedConnections
from ..hamiltonian._local_rows import (
    configurations_for_rows,
    direct_plan,
    exact_rows,
    semistochastic_rows,
)
from ..hamiltonian._packed import pack_cpu, unpack
from ..hamiltonian._proposal import RNG_STEPS, log_magnitude
from ..hilbert import Space
from ..hilbert._configuration import unique_word_indices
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
from ..wavefunction import SpatialOrder, packed_spatial_order, prepare_neighbors, shared_log_values
from ._amplitudes import AmplitudeCache
from ._sampling import check_generator, direct_events, event_terms, row_events

_PACKED_STOCHASTIC_EVENTS = 1 << 20
_STOCHASTIC_CANDIDATE_BYTES = 128 << 20


class _Values(NamedTuple):
    chunk: int
    cache: AmplitudeCache | None
    workspace: int | None
    decode_limit: int | None
    graph: object
    tuning: _ValueTuning | None
    share: Callable | None


def _evaluate(model, states: torch.Tensor, chunk_size, *, parents=None) -> torch.Tensor:
    size = len(states)
    output = None
    start = 0
    for batch in states.split(chunk_size):
        end = start + len(batch)
        logs = (
            wavefunction_values(model, batch)
            if parents is None
            else check_wavefunction_values(model(batch, parents[start:end]), batch)
        )
        dtype = torch.complex128 if logs.is_complex() else torch.float64
        if len(batch) == size:
            # Device kernels read flat storage and NumPy needs resolved tensor views.
            return logs.detach().to(dtype).resolve_conj().resolve_neg().contiguous()
        if output is None:
            output = logs.new_empty(size, dtype=dtype)
        elif logs.is_complex() and not output.is_complex():
            previous = output
            output = logs.new_empty(size, dtype=dtype)
            output[:start].copy_(previous[:start])
        # A later forward may overwrite the model's returned storage.
        output[start:end].copy_(logs)
        start = end
    assert output is not None
    return output


def _evaluate_states(model, states, chunk_size, cache, execution, *, allow_graph=True, graph=None):
    if cache is None:
        if (
            execution == "auto"
            and states.device.type == "cuda"
            and (graph is not None or (allow_graph and uses_precision(model)))
        ):
            from .._kernels.native.cuda.local_energy.wavefunction_graph import replay_neighbors

            logs = replay_neighbors(
                model, states, chunk_size, external=graph is None, workspace=graph
            )
            if logs is not None:
                return logs
        return _evaluate(model, states, chunk_size)
    return cache.evaluate(cache.encode(states), states, lambda x: _evaluate(model, x, chunk_size))


def _neighbor_logs(prepare, centers, rows, chunk_size, *, bits=None):
    """Try model-provided reuse for compact exact rows, keeping the usual log layout."""
    if rows.row_offsets is None or not len(rows.values):
        return None
    prepared = prepare(centers, n_neighbors=len(rows.values))
    if prepared is None:
        return None
    center_logs, evaluate = prepared
    center_logs = check_wavefunction_values(center_logs, centers).detach().clone()
    parents = torch.repeat_interleave(
        torch.arange(len(centers), device=centers.device),
        rows.row_offsets.diff(),
        output_size=len(rows.values),
    )
    states = rows.states
    if bits is not None:
        if states.ndim == 2:
            states = states.mT

        def evaluate_batch(keys, parent):
            config = unpack(keys.mT if keys.ndim == 2 else keys, centers.shape[1], bits)
            return evaluate(parent, config)
    else:

        def evaluate_unpacked(keys, parent):
            return evaluate(parent, keys)

        evaluate_batch = evaluate_unpacked
    neighbor_logs = _evaluate(evaluate_batch, states, chunk_size, parents=parents)
    return torch.cat((center_logs, neighbor_logs)).resolve_conj().resolve_neg()


def _unique_configurations(states, dims):
    """Sort scalar configuration keys when they fit in signed int64."""
    if prod(dims) > 2**63:
        return torch.unique(states, dim=0, return_inverse=True)
    strides = [1] * len(dims)
    for k in range(len(dims) - 2, -1, -1):
        strides[k] = strides[k + 1] * dims[k + 1]
    if strides[0] == 2**63:  # A leading singleton contributes nothing.
        strides = [0 if d == 1 else s for d, s in zip(dims, strides)]
    radices = states.new_tensor(dims)
    weights = states.new_tensor(strides)
    keys = (states * weights).sum(1)
    unique, inverse = torch.unique(keys, return_inverse=True)
    return (unique[:, None] // weights.clamp_min(1)) % radices, inverse


def _unique_codes(codes):
    if codes.device.type == "cpu":
        codes, inverse = np.unique(codes.numpy(), return_inverse=True)
        return torch.from_numpy(codes), torch.from_numpy(inverse)
    return torch.unique(codes, return_inverse=True)


def _unique_centers(H, x, execution):
    """Validate configurations before using fixed-width keys for exact centers."""
    if (
        not isinstance(getattr(H, "space", None), Space)
        or not isinstance(x, torch.Tensor)
        or not use_nvidia_triton(x.device, execution)
    ):
        return (*torch.unique(x, dim=0, return_inverse=True), None)
    dims = H.space.dims
    bits = {2: 1, 4: 2}.get(dims[0]) if len(set(dims)) == 1 else None
    if bits is None or bits * len(dims) > 64:
        return (*torch.unique(x, dim=0, return_inverse=True), None)

    from .._kernels.triton.hamiltonian.packed import pack_cuda, unpack_cuda

    x = H.space.check(x, execution=execution)
    codes, inverse = _unique_codes(pack_cuda(x, bits))
    return unpack_cuda(codes, x.shape[1], bits), inverse, dims


def _unique_state_rows(states, dims, execution):
    if dims is None:
        if execution == "auto" and states.device.type == "cpu" and states.dtype == torch.int64:
            array = np.ascontiguousarray(states.numpy())
            if array.shape[1]:
                # Bytewise keys compare full rows without requiring local dimension metadata.
                keys = array.view(np.dtype((np.void, array.shape[1] * array.itemsize))).ravel()
                _, unique, inverse = np.unique(keys, return_index=True, return_inverse=True)
                return states[torch.from_numpy(unique)], torch.from_numpy(inverse)
        return torch.unique(states, dim=0, return_inverse=True)
    bits = {2: 1, 4: 2}.get(dims[0]) if len(set(dims)) == 1 else None
    if bits is None or not 64 <= bits * len(dims) <= 128:
        return _unique_configurations(states, dims)
    words = states.split(64 // bits, dim=1)
    if execution == "auto" and states.device.type == "cpu":
        keys = [pack_cpu(part, bits) for part in words]
        order = np.lexsort(keys[::-1])
        heads = np.ones(len(order), dtype=bool)
        heads[1:] = np.logical_or.reduce([key[order[1:]] != key[order[:-1]] for key in keys])
        inverse = np.empty(len(order), dtype=np.int64)
        inverse[order] = heads.cumsum() - 1
        return states[torch.from_numpy(order[heads])], torch.from_numpy(inverse)
    if use_nvidia_triton(states.device, execution):
        from .._kernels.triton.hamiltonian.packed import pack_cuda

        keys = [pack_cuda(part, bits) for part in words]
    else:
        keys = [
            (part << (bits * torch.arange(part.shape[1], device=states.device))).sum(1)
            for part in words
        ]
    unique, inverse = unique_word_indices(keys)
    return states[unique], inverse


def _distinct_packed_states(centers, neighbors, sites, bits, triton):
    if triton and centers.ndim == 1:
        from .._kernels.native.cuda.local_energy.unique import try_unique_states

        result = try_unique_states(centers, neighbors, sites, bits)
        if result is not None:
            return result

    unique, inverse = _distinct_packed_codes(centers, neighbors, triton)
    return unpack(unique, sites, bits), inverse


def _distinct_packed_codes(centers, neighbors, triton):
    codes = torch.cat((centers, neighbors), dim=-1)
    if codes.ndim == 2:
        unique, inverse = unique_word_indices(codes.unbind(0))
        return codes[:, unique], inverse
    if triton:
        from .._kernels.native.cuda.local_energy.unique import try_unique_codes

        packed = try_unique_codes(codes)
        if packed is not None:
            return packed
    return _unique_codes(codes)


def _packed_layout(model, codes, bits, chunk_size):
    if bits != 2 or codes.ndim != 1 or not (codes.numel() > chunk_size >= 1024):
        return None
    order = packed_spatial_order(model)
    if order is None or (isinstance(model, torch.nn.Module) and not has_plain_tree(model)):
        return None
    return order


def _packed_order(model, codes, bits, chunk_size, budget, *, sites=None):
    """Let the wavefunction group equivalent kets across inference tiles."""
    order = _packed_layout(model, codes, bits, chunk_size)
    if order is None:
        return None
    # Bound keys, sort/unique scratch, inverse maps and both copies of the values.
    scratch = codes.numel() * (160 + 32 * getattr(model, "n_states", 1))
    if scratch > budget:
        return None
    return order(codes, sites=sites), scratch


def _ordered_reader(model, codes, chunk_size):
    """Consume the ordered inference tiles once, in order, without per-tile counts."""
    if (
        (
            len(codes) < 4 * chunk_size
            and not (chunk_size >= 65536 and use_balanced_spatial_split(codes))
        )
        or not use_spatial_inference(codes, "auto")
        or precision_identity() is not None
        or (read := shared_log_values.resolve(model)) is None
    ):
        return None
    groups = SpatialOrder.groups(codes, chunk_size)

    def evaluate(batch):
        values = read(batch, cache={SpatialOrder: next(groups)})
        return model(batch) if values is None else values

    return evaluate


def _evaluate_packed(
    model,
    centers,
    keys,
    sites,
    bits,
    chunk_size,
    cache=None,
    *,
    decode_limit=None,
    graph=None,
    tuning=None,
    share=None,
):
    from .._kernels.triton.hamiltonian.packed import unpack_cuda

    codes, inverse = _distinct_packed_codes(centers, keys, True)
    inputs = codes.mT if codes.ndim == 2 else codes

    def evaluate(batch, chunk, *, capture, reader=None):
        # Amortize decoding launches without expanding every unique state at once.
        decode_chunk = max(1, (1 << 19) // (sites * chunk)) * chunk
        if decode_limit is not None:
            decode_chunk = min(decode_chunk, decode_limit)
            if reader is not None:
                decode_chunk -= decode_chunk % chunk

        def decode_and_evaluate(packed):
            states = unpack_cuda(packed.mT if packed.ndim == 2 else packed, sites, bits)
            if (
                capture
                and len(states) >= 2 * chunk
                and (graph is not None or (decode_limit is None and uses_precision(model)))
            ):
                from .._kernels.native.cuda.local_energy.wavefunction_graph import replay_neighbors

                logs = replay_neighbors(model, states, chunk, workspace=graph)
                if logs is not None:
                    return logs
            return _evaluate(model if reader is None else reader, states, chunk)

        return _evaluate(decode_and_evaluate, batch, decode_chunk)

    if tuning is not None and decode_limit is not None:
        chunk_size = tuning.select(
            model,
            inputs,
            chunk_size,
            8 * sites * decode_limit,
            sites,
            bits,
            lambda batch, option: evaluate(batch, option, capture=False),
        )

    # Reserve at most one quarter of the decode workspace for ordering and exchange.
    budget = (512 << 20) if decode_limit is None else 8 * sites * decode_limit // 4

    def ordered_logs(batch, limit=budget):
        plan = _packed_order(model, batch, bits, chunk_size, limit, sites=sites)
        if plan is None:
            return evaluate(batch, chunk_size, capture=True)
        (ordered, restore, phase), scratch = plan
        # The sort workspace is free. Only full, aligned inference tiles can use its groups.
        reader = None
        available = _inference_budget.get()
        if (graph is None and decode_limit is None) or (
            decode_limit is not None and decode_limit >= chunk_size and available is not None
        ):
            reader = _ordered_reader(model, ordered, chunk_size)
        with _inference_workspace(None if available is None else max(0, available - scratch)):
            logs = evaluate(ordered, chunk_size, capture=reader is None, reader=reader)[restore]
        if phase is not None:
            flip = (phase < 0) & ~logs.real.isneginf()
            if not logs.is_complex():
                logs = torch.complex(logs, torch.zeros_like(logs))
            angle = logs.imag
            if getattr(model, "real_amplitudes", False) is True:
                reversed_phase = torch.pi - angle
            else:
                # Negate the complex amplitude, preserving arbitrary log phases.
                reversed_phase = torch.atan2(-angle.sin(), -angle.cos())
            angle.copy_(torch.where(flip, reversed_phase, angle))
        return logs

    def run(batch):
        # Only cache misses may travel. The sampler, bras and edge reductions stay local.
        if (
            share is not None
            and len(batch) >= max(1 << 17, 4 * chunk_size)
            and (decode_limit is None or _inference_budget.get() is not None)
            and use_balanced_spatial_split(batch)
            and use_spatial_inference(batch, "auto")
            and precision_identity() is None
            and (layout := _packed_layout(model, batch, bits, chunk_size)) is not None
            and layout.flip_parity is not None
        ):
            # A standalone sort limit does not include a second rank's transfer buffers.
            limit = MemoryPolicy()._limit(batch.device, 0) // 4 if decode_limit is None else budget
            values = share(batch, sites, layout.flip_parity, limit, ordered_logs)
            if values is not None:
                return values
        return ordered_logs(batch)

    if cache is None:
        return run(inputs), inverse
    keys = inputs.reshape(len(inputs), -1).long()
    if inputs.dtype == torch.int32:
        keys = keys & 0xFFFFFFFF
    return cache.evaluate(keys, inputs, run), inverse


def _restore(scaled, scale):
    # Restore the exponent after reduction so a small prefactor or cancellation
    # can keep the result representable even when an unweighted ratio overflows.
    return torch.sign(scaled) * torch.exp(scale + scaled.abs().log())


def _reduce(rows, centers, neighbors, *, bra=None, log_multiplier=None):
    diagonal, offsets, _, values = rows
    if not len(values):
        return diagonal.to(centers.dtype)
    if bra is None:
        bra = torch.repeat_interleave(
            torch.arange(len(centers), device=centers.device),
            offsets.diff(),
            output_size=len(values),
        )
    delta = neighbors - centers[bra]
    log_abs = delta.real + log_magnitude(values)
    if log_multiplier is not None:
        log_abs += log_multiplier
    scale = torch.zeros_like(diagonal.real)
    scale.scatter_reduce_(0, bra, log_abs, reduce="amax", include_self=False)
    scale.masked_fill_(scale == -torch.inf, 0)
    factors = values.sgn() * (log_abs - scale[bra]).exp()
    if delta.is_complex():
        phase = torch.where(neighbors.real == -torch.inf, 0, delta.imag)
        rotation = torch.polar(torch.ones_like(phase), phase)
        rotation.masked_fill_(phase.abs() == torch.pi, -1)
        factors = factors * rotation
    total = torch.zeros_like(centers).index_add_(0, bra, factors)
    if total.is_complex():
        total = torch.complex(_restore(total.real, scale), _restore(total.imag, scale))
    else:
        total = _restore(total, scale)
    return diagonal + total


def _reduce_cpu(rows, centers, neighbors, *, validate=False, capacity=None):
    """Reduce packed rows by their contiguous segments, skipping empty rows."""
    diagonal, offsets, _, values = rows
    offsets, weights = offsets.numpy(force=True), values.numpy(force=True)
    if validate and (
        offsets.shape != (len(centers) + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(weights)
        or (offsets[1:] < offsets[:-1]).any()
    ):
        raise ValueError("invalid connection offsets")
    if not len(values):
        return diagonal.to(centers.dtype)
    count = np.diff(offsets)
    if validate and capacity is not None and (count > capacity).any():
        raise ValueError("PreparedRows.capacity is too small")
    active = count != 0
    first = offsets[:-1][active]
    bra = np.repeat(np.arange(len(count)), count)
    delta = neighbors.numpy() - centers.numpy()[bra]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        complex_values = np.iscomplexobj(weights)
        if complex_values:
            largest = np.maximum(abs(weights.real), abs(weights.imag))
            safe = np.where(largest > 0, largest, 1)
            r, i = weights.real / safe, weights.imag / safe
            norm = np.hypot(r, i)
            direction = (r + 1j * i) / np.where(largest > 0, norm, 1)
            log_weight = np.log(safe) + np.log(norm)
        else:
            direction = np.sign(weights)
            log_weight = np.log(abs(weights))
        log_abs = delta.real + log_weight
        scale = np.zeros(len(count))
        scale[active] = np.maximum.reduceat(log_abs, first)
        scale[scale == -np.inf] = 0
        terms = direction * np.exp(log_abs - scale[bra])

        def reduce(factor):
            total = np.zeros(len(count))
            total[active] = np.add.reduceat(factor, first)
            return np.copysign(np.exp(scale + np.log(abs(total))), total)

        if delta.dtype.kind != "c":
            return torch.from_numpy(diagonal.numpy(force=True) + reduce(terms))
        phase = np.where(neighbors.numpy().real == -np.inf, 0, delta.imag)
        negative = abs(phase) == np.pi
        data = diagonal.numpy(force=True).astype(np.complex128)
        if complex_values:
            real = np.where(negative, -1, np.cos(phase))
            imag = np.where(negative, 0, np.sin(phase))
            data.real += reduce(terms.real * real - terms.imag * imag)
            data.imag += reduce(terms.imag * real + terms.real * imag)
        elif np.all((phase == 0) | negative):
            data.real += reduce(np.where(negative, -terms, terms))
        else:
            data.real += reduce(terms * np.where(negative, -1, np.cos(phase)))
            data.imag += reduce(terms * np.where(negative, 0, np.sin(phase)))
    return torch.from_numpy(data)


def _torch_rows(rows, n, logs, inverse, dtype, reduce=_reduce, **kwargs):
    bad = torch.isnan(logs.real) | (logs.real == torch.inf)
    if logs.is_complex():
        bad |= ~torch.isfinite(logs.imag) & (logs.real != -torch.inf)
    centers = logs[:n] if inverse is None else logs[inverse[:n]]
    neighbors = logs[n:] if inverse is None else logs[inverse[n:]]
    zero = centers.real == -torch.inf
    code = torch.where(bad.any(), 2, zero.to(torch.uint8))
    centers = torch.where(zero, 0, centers)
    if dtype == torch.complex128 and not logs.is_complex():
        centers, neighbors = centers.to(dtype), neighbors.to(dtype)
    return reduce(rows, centers, neighbors, **kwargs), code


def _reduce_exact(rows, n, logs, inverse, dtype, query, nvidia, execution, packed):
    if query.fused or (packed and nvidia and isinstance(rows, PaddedConnections)):
        from .._kernels.triton.local_energy.reduce import reduce_rows

        return reduce_rows(
            rows.diagonal, rows.row_offsets, rows.values, logs, inverse, query.capacity
        )

    offsets = rows.row_offsets
    compact = (
        not query.compiled
        and execution == "auto"
        and offsets is not None
        and offsets.shape == (n + 1,)
        and offsets.dtype == torch.int64
        and offsets.device == logs.device
        and rows.diagonal.shape == (n,)
        and rows.values.ndim == 1
        and rows.diagonal.device == rows.values.device == logs.device
        and rows.diagonal.dtype in (torch.float64, torch.complex128)
        and rows.values.dtype == dtype
        and dtype in (torch.float64, torch.complex128)
    )
    if compact and nvidia and rows.diagonal.dtype == torch.float64:
        # The edge count bounds a row even without metadata. Keep this case to a small tile.
        capacity = query.capacity if query.capacity is not None else len(rows.values)
        if (
            query.capacity is not None or capacity <= TRITON_COMPACT_MAX_EDGES_WITHOUT_CAPACITY
        ) and use_triton_reduction(nvidia, dtype, capacity, False):
            from .._kernels.triton.local_energy.reduce import reduce_rows

            return reduce_rows(
                rows.diagonal.contiguous(),
                offsets.contiguous(),  # pyright: ignore[reportOptionalMemberAccess]
                rows.values.contiguous(),
                logs,
                inverse,
                capacity,
                validate=True,
            )
    if compact and logs.device.type == "cpu":
        return _torch_rows(
            rows, n, logs, inverse, dtype, _reduce_cpu, validate=True, capacity=query.capacity
        )
    reduce = _reduce_cpu if packed and logs.device.type == "cpu" else _reduce
    return _torch_rows(rows, n, logs, inverse, dtype, reduce)


def _checked_results(energies, statuses):
    codes = statuses[0] if len(statuses) == 1 else torch.cat(statuses)
    status = int(codes.max().item())
    if status == 3:
        raise ValueError("invalid connection offsets or PreparedRows.capacity is too small")
    if status == 2:
        raise NumericalValueError("model returned invalid logψ (NaN, +inf or nonfinite phase)")
    if status == 1:
        raise NumericalValueError(
            f"local energy is undefined at zero-amplitude rows "
            f"{(codes == 1).nonzero().flatten().tolist()}"
        )
    return energies[0] if len(energies) == 1 else torch.cat(energies)


def _join_offsets(offsets, values):
    shifts = accumulate(len(v) for v in values[:-1])
    return torch.cat([offsets[0], *(o[1:] + base for o, base in zip(offsets[1:], shifts))])


def _join_sampled_rows(blocks):
    if len(blocks) == 1:
        return blocks[0]
    centers, diagonal, offsets, keys, values, reweight, capacities = zip(*blocks)
    return (
        torch.cat(centers, dim=-1),
        torch.cat(diagonal),
        _join_offsets(offsets, values),
        torch.cat(keys, dim=-1),
        torch.cat(values),
        torch.cat(reweight),
        max(capacities),
    )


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


def _site_amplitudes(x, bits):
    """Square roots of smoothed one-site frequencies, conditional on the bra batch."""
    labels = torch.arange(1 << bits, device=x.device)
    counts = (x[:, :, None] == labels).sum(dim=0, dtype=torch.float64)
    # The per-site denominator cancels between kets in the same row.
    return ((counts + 0.5) / (len(x) + 0.5)).sqrt()


def _occupation_prior(provider, x, budget):
    """Freeze one proposal across all candidate and evaluation chunks."""
    if (
        provider.bits in (1, 2)
        and provider.bits * x.shape[1] <= 64
        and provider.slots <= 16384
        and 1 < len(x) <= 65536
        and (budget is None or x.numel() * (1 << provider.bits) <= budget // 8)
    ):
        return _site_amplitudes(x, provider.bits)
    return None


def _sample_occupation_block(
    provider,
    batch,
    threshold,
    n_draws,
    generator,
    site_amplitudes,
    width,
    max_events,
    levels,
    systematic,
):
    from .._kernels.triton.local_energy.sample import occupation_mass, sample_rows

    # Partition candidate storage only. A separate CUDA RNG call per slice
    # would change the draws and the generator offset for the next block.
    if levels is None and len(batch) > width:
        levels = torch.randint(
            RNG_STEPS, (len(batch), 2, n_draws), device=batch.device, generator=generator
        )
    blocks = []
    for start in range(0, len(batch), width):
        rows = batch[start : start + width]
        centers, padded = provider.rows(rows, True, padded=True)
        proposal = occupation_mass(
            padded.values,
            padded.states,
            site_amplitudes,
            threshold,
            systematic_draws=n_draws if systematic else 0,
        )
        offsets, keys, values, reweight, capacity = sample_rows(
            padded.values,
            threshold,
            n_draws,
            generator,
            RNG_STEPS,
            max_events=max_events,
            proposal=proposal,
            packed=(centers, padded.states),
            systematic=systematic,
            levels=None if levels is None else levels[start : start + len(rows)],
        )
        blocks.append((centers, padded.diagonal, offsets, keys, values, reweight, capacity))
        if max_events is not None:
            max_events -= len(values)
        del padded, proposal
    return _join_sampled_rows(blocks)


def _draw_blocks(x, draw_rows, work_rows, draws, generator):
    """Keep CUDA random draws together when the event workspace splits a batch."""
    for rows in x.split(draw_rows):
        if len(rows) <= work_rows:
            yield rows, None
            continue
        levels = torch.randint(
            RNG_STEPS, (len(rows), 2, draws), device=x.device, generator=generator
        )
        for start in range(0, len(rows), work_rows):
            part = slice(start, start + work_rows)
            yield rows[part], levels[part]
        del levels


def _sample_packed_block(
    provider,
    batch,
    threshold,
    n_draws,
    generator,
    *,
    direct=False,
    max_events=None,
    candidate_budget=None,
    site_amplitudes=None,
    levels=None,
    systematic=False,
):
    from .._kernels.triton.local_energy.sample import sample_rows, sample_segments

    if direct:
        return provider.sample_packed(
            batch, n_draws=n_draws, generator=generator, max_events=max_events
        )
    limit = _STOCHASTIC_CANDIDATE_BYTES
    if candidate_budget is not None:
        limit = min(limit, candidate_budget)
    if site_amplitudes is not None:
        # Coefficients, CDF, packed ket and FP64 proposal mass per candidate.
        width = limit // (provider.slots * 40)
        if width:
            return _sample_occupation_block(
                provider,
                batch,
                threshold,
                n_draws,
                generator,
                site_amplitudes,
                width,
                max_events,
                levels,
                systematic,
            )

    # The coefficient and CDF buffers hold up to 24 bytes per slot.
    segmented = None
    if len(batch) * provider.slots * 24 > limit:
        segmented = getattr(provider, "sample_segments", None)
    if segmented is None:
        centers, diagonal, orbital, dense_values = provider.sample_data(batch)
        offsets, selected, values, reweight, capacity = sample_rows(
            dense_values,
            threshold,
            n_draws,
            generator,
            RNG_STEPS,
            max_events=max_events,
            levels=levels,
            systematic=systematic,
        )
    else:
        centers, prototype, diagonal, orbital, fill = segmented(batch)
        offsets, selected, values, reweight, capacity = sample_segments(
            prototype,
            len(batch),
            provider.slots,
            fill,
            threshold,
            n_draws,
            generator,
            RNG_STEPS,
            max_events=max_events,
            levels=levels,
            systematic=systematic,
        )
    keys = provider.sample_states(centers, orbital, selected)
    return centers, diagonal, offsets, keys, values, reweight, capacity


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
        if packed_direct and 0 < n_draws <= 4096:
            return _packed_stochastic(
                plan,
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
            available = _STOCHASTIC_CANDIDATE_BYTES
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
    H,
    model,
    x,
    *,
    chunk_size: int | Literal["auto"] | None = None,
    execution="auto",
    method="exact",
    threshold=0.0,
    n_draws=100,
    generator=None,
    amplitude_cache_bytes: int | Literal["auto"] = 0,
    cache_info=None,
    memory: MemoryPolicy | Literal["auto"] | None = "auto",
):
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


def _on_row_device(evaluate):
    """Run the entire row evaluation on the configuration device, including user callbacks."""

    @wraps(evaluate)
    def run(*args, **kwargs):
        x = args[2] if len(args) > 2 else kwargs.get("x")
        with torch.cuda.device_of(x) if isinstance(x, torch.Tensor) else nullcontext():
            return evaluate(*args, **kwargs)

    return run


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
