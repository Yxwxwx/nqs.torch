"""Exact batched local energy from Hamiltonian rows and a user wavefunction."""

from contextlib import nullcontext
from math import prod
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
from ..hamiltonian._packed import unpack


def _evaluate(model, states, chunk_size):
    size = len(states)
    output = None
    start = 0
    for batch in states.split(chunk_size):
        logs = model(batch)
        if (
            not isinstance(logs, torch.Tensor)
            or logs.shape != (len(batch),)
            or logs.device != batch.device
            or not (logs.is_floating_point() or logs.is_complex())
        ):
            raise ValueError("model must return a floating or complex logψ[B] on the input device")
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
        end = start + len(batch)
        output[start:end].copy_(logs)
        start = end
    return output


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


def _distinct_packed_states(centers, neighbors, sites, bits, triton):
    if triton:
        from .._kernels.native.cuda.local_energy.unique import try_unique_codes, try_unique_states

        result = try_unique_states(centers, neighbors, sites, bits)
        if result is not None:
            return result
        codes = torch.cat((centers, neighbors))
        packed = try_unique_codes(codes)
        unique, inverse = _unique_codes(codes) if packed is None else packed
    else:
        unique, inverse = _unique_codes(torch.cat((centers, neighbors)))
    return unpack(unique, sites, bits), inverse


def _restore(scaled, scale):
    # Restore the exponent after reduction so a small prefactor or cancellation
    # can keep the result representable even when an unweighted ratio overflows.
    return torch.sign(scaled) * torch.exp(scale + scaled.abs().log())


def _reduce(rows, centers, neighbors):
    diagonal, offsets, _, values = rows
    if not len(values):
        return diagonal.to(centers.dtype)
    bra = torch.repeat_interleave(
        torch.arange(len(centers), device=centers.device),
        offsets.diff(),
        output_size=len(values),
    )
    delta = neighbors - centers[bra]
    log_abs = delta.real + values.abs().log()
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
        log_abs = delta.real + np.log(abs(weights))
        scale = np.zeros(len(count))
        scale[active] = np.maximum.reduceat(log_abs, first)
        scale[scale == -np.inf] = 0
        terms = np.copysign(np.exp(log_abs - scale[bra]), weights)

        def reduce(factor):
            total = np.zeros(len(count))
            total[active] = np.add.reduceat(factor, first)
            return np.copysign(np.exp(scale + np.log(abs(total))), total)

        if delta.dtype.kind != "c":
            return torch.from_numpy(diagonal.numpy() + reduce(terms))
        phase = np.where(neighbors.numpy().real == -np.inf, 0, delta.imag)
        negative = abs(phase) == np.pi
        data = diagonal.numpy().astype(np.complex128)
        if np.all((phase == 0) | negative):
            data.real += reduce(np.where(negative, -terms, terms))
        else:
            data.real += reduce(terms * np.where(negative, -1, np.cos(phase)))
            data.imag += reduce(terms * np.where(negative, 0, np.sin(phase)))
    return torch.from_numpy(data)


@torch.no_grad()
def local_energy(H, model, x, *, chunk_size=4096, execution="auto"):
    """Evaluate per-sample Hψ/ψ from integer site IDs [B,L] and a logψ callable.

    The callable returns log|ψ| plus, for complex output, i times the phase.
    A log magnitude of -inf denotes a node. Center nodes are reported by row;
    neighbors at nodes contribute zero. The model must be deterministic per
    configuration. Amplitudes live only within this call, and train/eval mode
    remains under the caller's control. chunk_size bounds each model forward.
    """
    chunk_size = index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    validate_execution(execution)
    x = H.space.check(x, execution=execution)
    if not len(x):
        return x.new_empty(0, dtype=H.dtype)

    energies, statuses = [], []
    # Bound both the padded excitation workspace and each call to the model.
    capacity = H._plan.row_capacity
    slots = getattr(H._plan, "slot_count", capacity)
    logical = getattr(H._plan, "logical", None)
    nvidia = use_nvidia_triton(x.device, execution)
    packed_molecule = (
        logical is not None and execution == "auto" and logical.supports(x.device, nvidia)
    )
    if packed_molecule:
        slots = logical.slots
    row_chunk = min(chunk_size, max(1, (1 << 21) // max(1, slots)))
    use_fused = use_triton_reduction(nvidia, H.dtype, capacity, packed_molecule)
    padded_molecule = packed_molecule and slots <= TRITON_COMPACT_MAX_SLOTS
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
                    states, inverse = _unique_configurations(states, H.space.dims)
            logs = _evaluate(model, states, chunk_size)
        with record("local_energy.reduction"):
            if use_fused:
                from .._kernels.triton.local_energy.reduce import reduce_rows

                energy, code = reduce_rows(
                    rows.diagonal, rows.row_offsets, rows.values, logs, inverse, capacity
                )
            else:
                bad = torch.isnan(logs.real) | (logs.real == torch.inf)
                if logs.is_complex():
                    bad |= ~torch.isfinite(logs.imag) & (logs.real != -torch.inf)
                centers = logs[: len(batch)] if inverse is None else logs[inverse[: len(batch)]]
                neighbors = logs[len(batch) :] if inverse is None else logs[inverse[len(batch) :]]
                zero = centers.real == -torch.inf
                code = torch.where(bad.any(), 2, zero.to(torch.uint8))
                centers = torch.where(zero, 0, centers)
                if H.dtype == torch.complex128 and not logs.is_complex():
                    centers, neighbors = centers.to(H.dtype), neighbors.to(H.dtype)
                reduce = _reduce_cpu if packed is not None and x.device.type == "cpu" else _reduce
                energy = reduce(rows, centers, neighbors)
            energies.append(energy)
            statuses.append(code)

    codes = statuses[0] if len(statuses) == 1 else torch.cat(statuses)
    status = int(codes.max().item())
    if status == 2:
        raise ValueError("model returned invalid logψ (NaN, +inf or nonfinite phase)")
    if status == 1:
        raise ValueError(
            f"local energy is undefined at zero-amplitude rows "
            f"{(codes == 1).nonzero().flatten().tolist()}"
        )
    return energies[0] if len(energies) == 1 else torch.cat(energies)
