"""Batched local energy from Hamiltonian rows and a user wavefunction."""

from contextlib import nullcontext
from itertools import accumulate
from math import isfinite, log, prod
from operator import index

import numpy as np
import torch

from .._dispatch import (
    TRITON_COMPACT_MAX_SLOTS,
    TRITON_DIRECT_LATTICE_MAX_BATCH,
    TRITON_PADDED_LATTICE_MIN_SITES,
    use_nvidia_triton,
    use_triton_reduction,
    validate_execution,
)
from .._precision.failure import NumericalValueError
from .._precision.runtime import uses_precision
from .._wavefunction import check_wavefunction_values, wavefunction_values
from ..hamiltonian import Connections, Hamiltonian, _row_query, _uses_compiled_rows, _with_execution
from ..hamiltonian._packed import pack_cpu, unpack
from ..hamiltonian._proposal import RNG_STEPS, log_magnitude
from ..wavefunction import prepare_neighbors
from ._amplitudes import AmplitudeCache
from ._sampling import row_events

_PACKED_STOCHASTIC_EVENTS = 1 << 20


def _evaluate(model, states, chunk_size, *, parents=None):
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
    return output


def _evaluate_states(model, states, chunk_size, cache, execution):
    if cache is None:
        if execution == "auto" and states.device.type == "cuda" and uses_precision(model):
            from .._kernels.native.cuda.local_energy.wavefunction_graph import replay_neighbors

            logs = replay_neighbors(model, states, chunk_size, external=True)
            if logs is not None:
                return logs
        return _evaluate(model, states, chunk_size)
    return cache.evaluate(cache.encode(states), states, lambda x: _evaluate(model, x, chunk_size))


def _neighbor_logs(model, centers, rows, chunk_size, *, bits=None):
    """Try model-provided reuse for compact exact rows, keeping the usual log layout."""
    if rows.row_offsets is None or not len(rows.values):
        return None
    prepared = prepare_neighbors(model, centers, n_neighbors=len(rows.values))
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

        def evaluate_batch(config, parent):
            return evaluate(parent, config)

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


def _unique_state_rows(states, dims, execution):
    if dims is None:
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
    unique, inverse = _unique_word_indices(keys)
    return states[unique], inverse


def _unique_word_indices(keys):
    order = keys[-1].argsort(stable=True)
    for key in reversed(keys[:-1]):
        order = order[key[order].argsort(stable=True)]
    heads = torch.ones(len(order), dtype=torch.bool, device=order.device)
    heads[1:] = keys[0][order[1:]] != keys[0][order[:-1]]
    for key in keys[1:]:
        heads[1:] |= key[order[1:]] != key[order[:-1]]
    inverse = torch.empty_like(order)
    inverse[order] = heads.cumsum(0) - 1
    return order[heads], inverse


def _distinct_packed_states(centers, neighbors, sites, bits, triton):
    if triton:
        from .._kernels.native.cuda.local_energy.unique import try_unique_states

        result = try_unique_states(centers, neighbors, sites, bits)
        if result is not None:
            return result

    unique, inverse = _distinct_packed_codes(centers, neighbors, triton)
    return unpack(unique, sites, bits), inverse


def _distinct_packed_codes(centers, neighbors, triton):
    codes = torch.cat((centers, neighbors), dim=-1)
    if codes.ndim == 2:
        unique, inverse = _unique_word_indices(codes.unbind(0))
        return codes[:, unique], inverse
    if triton:
        from .._kernels.native.cuda.local_energy.unique import try_unique_codes

        packed = try_unique_codes(codes)
        if packed is not None:
            return packed
    return _unique_codes(codes)


def _evaluate_packed(model, centers, keys, sites, bits, chunk_size, cache=None):
    from .._kernels.triton.hamiltonian.packed import unpack_cuda

    codes, inverse = _distinct_packed_codes(centers, keys, True)
    # Amortize decoding launches across forwards without expanding every unique
    # configuration at once. Keep the user's forward batch boundaries intact.
    decode_chunk = max(1, (1 << 19) // (sites * chunk_size)) * chunk_size

    def decode_and_evaluate(batch):
        states = unpack_cuda(batch.mT if batch.ndim == 2 else batch, sites, bits)
        if len(states) >= 2 * chunk_size and uses_precision(model):
            from .._kernels.native.cuda.local_energy.wavefunction_graph import replay_neighbors

            logs = replay_neighbors(model, states, chunk_size)
            if logs is not None:
                return logs
        return _evaluate(model, states, chunk_size)

    inputs = codes.mT if codes.ndim == 2 else codes

    def run(batch):
        return _evaluate(decode_and_evaluate, batch, decode_chunk)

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


def _reduce_cpu(rows, centers, neighbors):
    """Reduce packed rows by their contiguous segments, skipping empty rows."""
    diagonal, offsets, _, values = rows
    if not len(values):
        return diagonal.to(centers.dtype)
    offsets, weights = offsets.numpy(), values.numpy()
    count = np.diff(offsets)
    active = count != 0
    first = offsets[:-1][active]
    bra = np.repeat(np.arange(len(count)), count)
    delta = neighbors.numpy() - centers.numpy()[bra]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        complex_values = np.iscomplexobj(weights)
        if complex_values:
            largest = np.maximum(abs(weights.real), abs(weights.imag))
            r, i = weights.real / largest, weights.imag / largest
            norm = np.hypot(r, i)
            direction = (r + 1j * i) / norm
            log_weight = np.log(largest) + np.log(norm)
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
            return torch.from_numpy(diagonal.numpy() + reduce(terms))
        phase = np.where(neighbors.numpy().real == -np.inf, 0, delta.imag)
        negative = abs(phase) == np.pi
        data = diagonal.numpy().astype(np.complex128)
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


def _checked_results(energies, statuses):
    codes = statuses[0] if len(statuses) == 1 else torch.cat(statuses)
    status = int(codes.max().item())
    if status == 2:
        raise NumericalValueError("model returned invalid logψ (NaN, +inf or nonfinite phase)")
    if status == 1:
        raise NumericalValueError(
            f"local energy is undefined at zero-amplitude rows "
            f"{(codes == 1).nonzero().flatten().tolist()}"
        )
    return energies[0] if len(energies) == 1 else torch.cat(energies)


def _join_sampled_rows(blocks):
    if len(blocks) == 1:
        return blocks[0]
    centers, diagonal, offsets, keys, values, reweight, capacities = zip(*blocks)
    shifts = accumulate(len(v) for v in values[:-1])
    starts = [offsets[0]] + [o[1:] + base for o, base in zip(offsets[1:], shifts)]
    return (
        torch.cat(centers, dim=-1),
        torch.cat(diagonal),
        torch.cat(starts),
        torch.cat(keys, dim=-1),
        torch.cat(values),
        torch.cat(reweight),
        max(capacities),
    )


def _packed_stochastic(
    provider, model, x, chunk_size, threshold, n_draws, generator, *, direct, cache=None
):
    from .._kernels.triton.local_energy.reduce import reduce_rows
    from .._kernels.triton.local_energy.sample import sample_rows

    energies, statuses = [], []
    slots = provider.packed_slots if direct else provider.slots
    source_count = len(provider.occupied_pairs) if direct else 0
    row_chunk = min(chunk_size, max(1, (1 << 24) // max(slots, n_draws)))
    record = torch.profiler.record_function if torch.autograd._profiler_enabled() else nullcontext
    blocks, retained = [], 0
    for start in range(0, len(x), row_chunk):
        with record("local_energy.connections"):
            batch = x[start : start + row_chunk]
            centers, diagonal, orbital, dense_values = provider.sample_data(batch)
            offsets, selected, values, reweight, capacity = sample_rows(
                dense_values, threshold, n_draws, generator, RNG_STEPS, source_count=source_count
            )
            if direct:
                keys = provider.sample_states(
                    centers, orbital, selected, values, reweight, generator
                )
            else:
                keys = provider.sample_states(centers, orbital, selected)
            del dense_values, orbital, selected
            blocks.append((centers, diagonal, offsets, keys, values, reweight, capacity))
            retained += len(values)
            # Neighbor amplitudes can be reused across row blocks without sharing draws.
            if start + row_chunk < len(x) and retained < _PACKED_STOCHASTIC_EVENTS:
                continue
            centers, diagonal, offsets, keys, values, reweight, capacity = _join_sampled_rows(
                blocks
            )
            blocks.clear()
            retained = 0
        with record("local_energy.wavefunction"):
            logs, inverse = _evaluate_packed(
                model, centers, keys, x.shape[1], provider.bits, chunk_size, cache
            )
        with record("local_energy.reduction"):
            energy, code = reduce_rows(diagonal, offsets, values, logs, inverse, capacity, reweight)
        energies.append(energy)
        statuses.append(code)
    return _checked_results(energies, statuses)


def _tensor_estimate(
    H, model, x, chunk_size, execution, method, threshold, n_draws, generator, cache, builtin
):
    if (
        builtin
        and method == "semistochastic"
        and n_draws
        and use_nvidia_triton(x.device, execution)
    ):
        logical = getattr(H._plan, "logical", None)
        if logical is not None and logical.slots and n_draws <= 4096:
            return _packed_stochastic(
                logical,
                model,
                x,
                chunk_size,
                threshold,
                n_draws,
                generator,
                direct=False,
                cache=cache,
            )
    if builtin:
        dims = H.space.dims
        capacity = H._plan.row_capacity if method != "direct" else 0
    else:
        dims, capacity = None, 0
    connections = (
        _row_query(H, execution, validated=True, opaque_keyword=True)
        if method != "direct"
        else None
    )
    plan = None
    if method == "direct":
        prepare = getattr(H, "prepare_connections", None)
        inherited = getattr(prepare, "__func__", None) is Hamiltonian.prepare_connections
        if prepare is None or (
            inherited and getattr(H.connections, "__func__", None) is not Hamiltonian.connections
        ):
            raise ValueError(
                "direct connections are unavailable for this Hamiltonian; "
                "use method='semistochastic' for exact-row sampling"
            )
        plan = (
            prepare(threshold=threshold, device=x.device, execution=execution)
            if inherited
            else _with_execution(prepare, execution)(threshold=threshold, device=x.device)
        )
        if (
            builtin
            and inherited
            and n_draws
            and n_draws <= 4096
            and getattr(plan, "packed_slots", 0)
        ):
            return _packed_stochastic(
                plan, model, x, chunk_size, threshold, n_draws, generator, direct=True, cache=cache
            )
    row_chunk = min(chunk_size, 64, max(1, (1 << 17) // max(1, n_draws)))
    if plan is not None:
        row_chunk = min(row_chunk, getattr(plan, "row_chunk", 64))
    else:
        row_chunk = min(row_chunk, max(1, (1 << 20) // max(1, capacity)))
    energies, statuses = [], []
    record = torch.profiler.record_function if torch.autograd._profiler_enabled() else nullcontext
    for batch in x.split(row_chunk):
        with record("local_energy.connections"):
            reduction = {}
            if method == "exact":
                rows = connections(batch)
            else:
                if plan is None:
                    packed = H._packed_rows(batch, execution) if builtin else None
                    if packed is not None:
                        exact_rows = packed[1]
                    else:
                        exact_rows = H._plan.rows(batch) if builtin else connections(batch)
                    diagonal, strong, weak = row_events(exact_rows, threshold, n_draws, generator)
                    if packed is not None:
                        strong = strong._replace(
                            states=unpack(strong.states, x.shape[1], packed[2])
                        )
                        if weak is not None:
                            weak = weak._replace(states=unpack(weak.states, x.shape[1], packed[2]))
                else:
                    diagonal, strong = plan.deterministic(batch)
                    weak = plan.draw(batch, n_draws=n_draws, generator=generator)
                if weak is None or not len(weak.values):
                    rows = Connections(diagonal, None, strong.states, strong.values)
                    reduction["bra"] = strong.rows
                else:
                    multiplier = -weak.log_probability.to(torch.float64) - log(n_draws)
                    if weak.count is not None:
                        multiplier += weak.count.to(torch.float64).log()
                    rows = Connections(
                        diagonal,
                        None,
                        torch.cat((strong.states, weak.states)),
                        torch.cat((strong.values, weak.values)),
                    )
                    reduction["bra"] = torch.cat((strong.rows, weak.rows))
                    reduction["log_multiplier"] = torch.cat(
                        (multiplier.new_zeros(len(strong.values)), multiplier)
                    )
        with record("local_energy.wavefunction"):
            inverse = None
            logs = (
                _neighbor_logs(model, batch, rows, chunk_size)
                if method == "exact" and execution == "auto"
                else None
            )
            if logs is None:
                states = torch.cat((batch, rows.states)) if len(rows.values) else batch
                if len(rows.values):
                    states, inverse = _unique_state_rows(states, dims, execution)
                logs = _evaluate_states(model, states, chunk_size, cache, execution)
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
    chunk_size=4096,
    execution="auto",
    method="exact",
    threshold=0.0,
    n_draws=100,
    generator=None,
    amplitude_cache_bytes=0,
    cache_info=None,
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
    """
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
    )


@torch.no_grad()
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
    amplitude_cache_bytes=0,
    cache_info=None,
    known=None,
):
    budget = index(amplitude_cache_bytes)
    if budget < 0:
        raise ValueError("amplitude cache budget must be nonnegative")
    cache = (
        AmplitudeCache(getattr(H, "space", None), budget, known, cache_info)
        if budget or known is not None or cache_info is not None
        else None
    )
    chunk_size = index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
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
    builtin = _uses_compiled_rows(H)
    if isinstance(H, Hamiltonian):
        x = H.space.check(x, execution=execution)
    else:
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.is_floating_point()
            or x.is_complex()
            or x.dtype == torch.bool
        ):
            raise TypeError("configurations must be an integer torch tensor [B,L]")
        x = x.to(torch.int64)
    if (
        method != "exact"
        and generator is not None
        and (not isinstance(generator, torch.Generator) or generator.device != x.device)
    ):
        raise ValueError("generator must be a torch.Generator on the input device")
    if not len(x):
        return x.new_empty(0, dtype=H.dtype)
    if method != "exact" or not builtin:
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
            cache,
            builtin,
        )

    energies, statuses = [], []
    # Bound both the padded excitation workspace and each call to the model.
    nvidia = use_nvidia_triton(x.device, execution)
    logical = None
    cpu_packed = x.device.type == "cpu" and x.shape[1] * getattr(H._plan, "bits", 2) <= 64
    if execution == "auto" and (nvidia or cpu_packed):
        logical = getattr(H._plan, "logical", None)
    packed_molecule = logical is not None and logical.supports(x.device, nvidia)
    if packed_molecule:
        capacity = slots = logical.slots
    else:
        capacity = H._plan.row_capacity
        slots = getattr(H._plan, "slot_count", capacity)
    row_limit = max(1, (1 << 21) // max(1, slots))
    row_chunk = min(chunk_size, row_limit)
    stream_packed = (
        packed_molecule
        and nvidia
        and (logical.bits * x.shape[1] > 64 or slots > TRITON_COMPACT_MAX_SLOTS)
    )
    use_fused = use_triton_reduction(nvidia, H.dtype, capacity, packed_molecule)
    if (
        use_fused
        and len(x) > row_chunk
        and x.shape[1] >= TRITON_PADDED_LATTICE_MIN_SITES
        and H._definition is not None
        and H._exchange is not None
    ):
        # Reuse distinct neighbor evaluations across rows while keeping each model chunk bounded.
        row_chunk = min(4 * chunk_size, row_limit)
    padded_molecule = packed_molecule and not stream_packed
    record = torch.profiler.record_function if torch.autograd._profiler_enabled() else nullcontext
    for batch in x.split(row_chunk):
        with record("local_energy.connections"):
            padded_lattice = (
                H._definition is not None and x.shape[1] >= TRITON_PADDED_LATTICE_MIN_SITES
            )
            padded = use_fused and (padded_molecule or padded_lattice)
            packed = H._packed_rows(batch, execution, padded=padded)
            rows = packed[1] if packed is not None else H._plan.rows(batch)

        with record("local_energy.wavefunction"):
            inverse = None
            logs = (
                _neighbor_logs(
                    model, batch, rows, chunk_size, bits=packed[2] if packed is not None else None
                )
                if execution == "auto"
                else None
            )
            if logs is None and stream_packed:
                codes, _, bits = packed
                logs, inverse = _evaluate_packed(
                    model, codes, rows.states, x.shape[1], bits, chunk_size, cache
                )
            elif logs is None:
                if (
                    packed is not None
                    and padded_lattice
                    and len(batch) <= TRITON_DIRECT_LATTICE_MAX_BATCH
                    and rows.row_offsets is None
                    and rows.values.numel()
                ):
                    states = torch.cat((batch, unpack(rows.states, x.shape[1], packed[2])))
                elif packed is not None and rows.values.numel():
                    codes, _, bits = packed
                    states, inverse = _distinct_packed_states(
                        codes, rows.states, x.shape[1], bits, nvidia
                    )
                else:
                    states = torch.cat((batch, rows.states)) if rows.values.numel() else batch
                    if execution == "auto" and len(rows.values):
                        states, inverse = _unique_state_rows(states, H.space.dims, execution)
                logs = _evaluate_states(model, states, chunk_size, cache, execution)
        with record("local_energy.reduction"):
            if use_fused:
                from .._kernels.triton.local_energy.reduce import reduce_rows

                energy, code = reduce_rows(
                    rows.diagonal, rows.row_offsets, rows.values, logs, inverse, capacity
                )
            else:
                reduce = _reduce_cpu if packed is not None and x.device.type == "cpu" else _reduce
                energy, code = _torch_rows(rows, len(batch), logs, inverse, H.dtype, reduce)
            energies.append(energy)
            statuses.append(code)

    return _checked_results(energies, statuses)
