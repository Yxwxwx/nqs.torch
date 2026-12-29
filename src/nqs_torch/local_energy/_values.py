"""Batch and order physical rows for wavefunction evaluation."""

from contextlib import nullcontext
from functools import wraps
from math import prod

import numpy as np
import torch

from .._dispatch import (
    use_balanced_spatial_split,
    use_nvidia_triton,
    use_spatial_inference,
)
from .._module_guards import has_plain_tree
from .._precision.runtime import precision_identity, uses_precision
from .._wavefunction import check_wavefunction_values, wavefunction_values
from ..hamiltonian._packed import pack_cpu, unpack
from ..hilbert import Space
from ..hilbert._configuration import unique_word_indices
from ..memory import (
    MemoryPolicy,
    _inference_budget,
    _inference_workspace,
)
from ..wavefunction import SpatialOrder, packed_spatial_order, shared_log_values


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


def _ordered_reader(model, codes, chunk_size, *, graph=None):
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
    replay = None
    if graph is not None:
        from .._kernels.native.cuda.local_energy.wavefunction_graph import ordered_spin_reader

        replay = ordered_spin_reader(graph, model, codes, chunk_size)

    def evaluate(batch):
        group = next(groups)
        if replay is not None and (logs := replay(batch, group)) is not None:
            return logs
        values = read(batch, cache={SpatialOrder: group})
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
            reader = _ordered_reader(model, ordered, chunk_size, graph=graph)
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


def _on_row_device(evaluate):
    """Run the entire row evaluation on the configuration device, including user callbacks."""

    @wraps(evaluate)
    def run(*args, **kwargs):
        x = args[2] if len(args) > 2 else kwargs.get("x")
        with torch.cuda.device_of(x) if isinstance(x, torch.Tensor) else nullcontext():
            return evaluate(*args, **kwargs)

    return run
