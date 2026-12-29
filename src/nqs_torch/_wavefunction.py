"""Tensor contracts shared by sampling, estimators and differentiation."""

import math

import torch

from ._module_guards import has_plain_tree
from ._precision.failure import NumericalValueError, before_collective
from ._precision.runtime import forward, precision_identity
from .linalg import repeated_rows
from .wavefunction import conditional_log_probs, reusable_signed_logs, sample_physical_rows


def _ar_component(module: torch.nn.Module) -> torch.nn.Module:
    model = getattr(module, "model", None)
    if hasattr(module, "verify_immutable") and isinstance(model, torch.nn.Module):
        return _ar_component(model)
    return module


def _can_sample_ar(module: torch.nn.Module) -> bool:
    raw = _ar_component(module)
    return (
        conditional_log_probs.resolve(raw) is not None
        or sample_physical_rows.resolve(raw) is not None
    )


def _require(condition, message):
    # Derivative transforms receive validated physical rows. Tensor-dependent control
    # flow is unsupported inside vmap; normal CUDA evaluation enqueues the check.
    if not torch._C._are_functorch_transforms_active():
        if condition.device.type == "cpu" and not torch.compiler.is_compiling():
            if not condition:
                raise ValueError(message)
        else:
            torch._assert_async(condition, message)  # pyright: ignore[reportPrivateImportUsage]


class _ScaleAmplitude(torch.autograd.Function):
    """Multiply by a real exponential without intermediate overflow or underflow."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x, log_multiplier):
        power = (log_multiplier / math.log(2)).round()
        fraction = (log_multiplier - power * math.log(2)).exp()
        mantissa, exponent = torch.frexp(x)
        # Apply the fractional factor before rounding the entire result at its final exponent.
        return torch.ldexp(mantissa * fraction, exponent + power.to(exponent.dtype))

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, log_multiplier = inputs
        ctx.input_shape = x.shape
        # The generated vmap rule shares saved batch axes between backward and JVP.
        # Replacing a mapped output with None would try to batch None on backward.
        save_output = ctx.needs_input_grad[1] or torch._C._are_functorch_transforms_active()
        ctx.save_for_backward(log_multiplier, output if save_output else None)
        ctx.save_for_forward(log_multiplier, output)

    @staticmethod
    def backward(ctx, grad):  # pyright: ignore[reportIncompatibleMethodOverride]
        log_multiplier, output = ctx.saved_tensors
        grad_x = _ScaleAmplitude.apply(grad, log_multiplier).sum_to_size(ctx.input_shape)
        grad_scale = (
            (grad * output).sum_to_size(log_multiplier.shape) if ctx.needs_input_grad[1] else None
        )
        return grad_x, grad_scale

    @staticmethod
    def jvp(ctx, d_x, d_log_multiplier):  # pyright: ignore[reportIncompatibleMethodOverride]
        log_multiplier, output = ctx.saved_tensors
        return _ScaleAmplitude.apply(d_x, log_multiplier) + output * d_log_multiplier


def scale_amplitude(value, log_multiplier):
    """Apply a real exponential scale without overflowing the multiplier at a node."""
    # Beyond this interval every nonzero FP64 component already over/underflows.
    bounded = log_multiplier.clamp(-2048.0, 2048.0)
    if value.is_complex():
        parts = torch.view_as_real(value.resolve_conj())
        return torch.view_as_complex(_ScaleAmplitude.apply(parts, bounded[..., None]))
    return _ScaleAmplitude.apply(value, bounded)


def frozen_scale(log_scale, device, dtype=torch.float64):
    """Create scalar gauges on-device, avoiding pageable copies during graph capture."""
    if isinstance(log_scale, (float, int)):
        return torch.full((), log_scale, device=device, dtype=dtype)
    return torch.as_tensor(log_scale, device=device, dtype=dtype).detach()


def log_scale_axes(log_scale, batch: int, n_states: int, device: torch.device) -> torch.Tensor:
    """Normalize a frozen scale to a scalar or explicit, broadcastable [row, state] axes."""
    scale = frozen_scale(log_scale, device)
    if scale.ndim == 0:
        return scale
    if scale.ndim == 1:
        size = len(scale)
        if size == batch == n_states and size > 1:
            raise ValueError("ambiguous 1D log_scale; use [B, 1] for rows or [1, M] for states")
        if size == batch:
            return scale[:, None]
        if size == n_states:
            return scale[None, :]
    if scale.ndim == 2 and scale.shape[0] in (1, batch) and scale.shape[1] in (1, n_states):
        return scale
    raise ValueError("log_scale must be scalar, [B, 1], [1, M], or [B, M]")


def amplitude_from_logs(logs, log_scale):
    """Apply the requested scale before exponentiating a log-only wavefunction."""
    real = logs.real
    nonzero = ~real.isneginf()
    if torch.is_grad_enabled() and logs.requires_grad:
        _require(nonzero.all(), "differentiation at a wavefunction node requires model.amplitude")
    shifted = torch.where(nonzero, real - log_scale, -torch.inf)
    if logs.is_complex():
        phase = torch.where(nonzero, logs.imag, 0.0).to(shifted.dtype)
        # Exponentiate at the requested scale, preserving phase even when it is small.
        return torch.complex(shifted, phase).exp()
    return shifted.exp()


def scaled_family(family, x, scales):
    """Differentiable amplitudes at shared column or explicit row-and-column scales."""
    scale = scales[None, :] if scales.ndim == 1 else scales.reshape(-1, scales.shape[-1])
    amp_fn = getattr(family, "amplitude", None)
    if amp_fn is not None:
        return amp_fn(x, log_scale=scale)
    return amplitude_from_logs(family(x), scale)


def column_log_peaks(family, x, chunk_size, label, *, reuse=False, row_shift=None):
    """Return column peaks and, only for one complete frozen tile, reusable signed logs."""
    if not len(x):
        k = int(getattr(family, "n_states", 1))
        return torch.full((k,), -torch.inf, dtype=torch.float64, device=x.device), None
    cache = None
    peaks = []
    tile = len(x) if chunk_size is None else chunk_size
    for i, batch in enumerate(x.split(tile)):
        logs = family(batch)
        lr = logs.real.to(torch.float64).reshape(len(batch), -1)
        if row_shift is not None:
            lr = lr - row_shift[i * tile : (i + 1) * tile, None]
        if (
            reuse
            and len(batch) == len(x)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and logs.dtype == torch.complex128
            and precision_identity() is None
            and isinstance(family, torch.nn.Module)
            and reusable_signed_logs(family)
            and has_plain_tree(family)
            and not any("amplitude" in vars(m) for m in family.modules())
            and logs.untyped_storage().nbytes() == logs.nbytes
        ):
            cache = logs.detach()
        peaks.append(lr.amax(dim=0))
    # amax propagates NaN and +inf, so all tiles need only one host check.
    peak = peaks[0] if len(peaks) == 1 else torch.stack(peaks).amax(0)
    invalid = (torch.isnan(peak) | torch.isposinf(peak)).any()
    if cache is not None:
        invalid |= ((cache.imag != 0) & (cache.imag.abs() != torch.pi)).any()
    if bool(invalid):
        raise NumericalValueError(
            f"nonfinite (NaN or +inf) log-amplitude or invalid signed phase encountered {label}"
        )
    return peak, cache


def global_amplitude_dtype(
    parallel, first: torch.Tensor, *others: torch.Tensor | None
) -> torch.dtype:
    """Agree on the FP64 work type without letting placeholders on empty ranks decide."""
    complex_values = any(v is not None and v.numel() and v.is_complex() for v in (first, *others))
    if parallel.group is not None:
        flag = torch.tensor(int(complex_values), device=first.device, dtype=torch.int64)
        complex_values = bool(parallel.max_(flag))
    return torch.complex128 if complex_values else torch.float64


def global_column_scales(family, x, chunk_size, parallel, *, reuse=True, row_shift=None):
    """Choose a common finite gauge after all local probes have succeeded."""

    def probe():
        peak, logs = column_log_peaks(
            family, x, chunk_size, "during column peak scaling", reuse=reuse, row_shift=row_shift
        )
        if row_shift is not None:
            # A column can vanish throughout the sample and still have a finite H action.
            baseline = -row_shift.amin().view(1) if len(x) else peak.new_full((1,), -torch.inf)
            peak = torch.cat((peak, baseline))
        return peak, logs

    local, logs = before_collective(probe)
    peak = parallel.max_(local)
    if row_shift is not None:
        return torch.where(peak[:-1].isfinite(), peak[:-1], peak[-1]), logs
    return torch.where(peak.isfinite(), peak, torch.zeros_like(peak)), logs


def rescale_signed_logs(logs, scales):
    """Keep real nodes and phase signs without exponentiating a complex angle."""
    magnitude = (logs.real - scales).exp()
    return torch.where(logs.imag == 0, magnitude, -magnitude)


def frozen_family(family, x, scales, chunk_size, logs):
    if logs is not None:
        return rescale_signed_logs(logs, scales)
    if not len(x):
        return torch.empty((0, len(scales)), dtype=torch.complex128, device=x.device)
    return torch.cat([scaled_family(family, batch, scales) for batch in x.split(chunk_size)])


def _rebalance_amplitude_rows(logs, col_scales):
    """Evaluate extreme rows in a frozen FP64 gauge with room for their finite entries."""
    relative = logs.real.to(torch.float64) - col_scales
    peak = relative.amax(dim=1)
    weakest = relative.masked_fill(relative.isneginf(), torch.inf).amin(dim=1)
    offsets = torch.minimum(peak, weakest + 700.0).maximum(peak - 700.0)
    offsets = offsets.masked_fill(offsets.isneginf(), 0)
    shifted = (
        torch.complex(relative, logs.imag.to(torch.float64)) if logs.is_complex() else relative
    )
    phi = amplitude_from_logs(shifted, offsets[:, None])
    if not bool(
        offsets.isfinite().all()
        & phi.isfinite().all()
        & (~(relative.isfinite() & (phi == 0))).all()
    ):
        raise NumericalValueError("NES amplitude row cannot be represented after scaling")
    return phi, offsets


def recover_amplitude_rows(family, states, phi, col_scales, chunk_size):
    """Recover rows or columns lost at the common gauge, preserving structural nodes."""
    if len(states) == 0:
        return phi, None
    k = phi.shape[-1]
    zero = phi.eq(0)
    lost_columns = zero.reshape(-1, k, k).all(dim=1).any(dim=1)
    nonfinite = ~phi.isfinite().all(dim=1)
    candidates = zero.all(dim=1) | lost_columns.repeat_interleave(k) | nonfinite
    if not bool(candidates.any()):
        return phi, None
    indices = candidates.nonzero().flatten()
    logs = torch.cat([family(chunk) for chunk in states[indices].split(chunk_size)])
    missing = (zero[indices] & logs.real.isfinite()).any(dim=1) | nonfinite[indices]
    if not bool(missing.any()):
        return phi, None
    indices = indices[missing]
    recovered, offsets = _rebalance_amplitude_rows(logs[missing], col_scales)
    phi[indices] = (recovered if phi.is_complex() else recovered.real).to(phi.dtype)
    if not bool(offsets.ne(0).any()):
        return phi, None
    row_scales = phi.real.new_zeros(len(states))
    row_scales[indices] = offsets
    return phi, row_scales


def recover_nes_pivots(family, configurations, phi, col_scales, chunk_size, singular=None):
    """Restore hidden finite pivots in apparently singular tuple matrices."""
    if not len(phi) or phi.shape[-1] == 1:
        return None
    zeros = phi.eq(0)
    candidates = zeros.flatten(1).any(dim=1)
    if singular is not None:
        candidates &= singular
    indices = candidates.nonzero().flatten()
    if not len(indices):
        return None
    indices = indices[~repeated_rows(configurations[indices])]
    if singular is None and len(indices):
        indices = indices[torch.linalg.slogdet(phi[indices]).logabsdet.isneginf()]
    if not len(indices):
        return None

    states = configurations[indices].flatten(0, 1)
    logs = torch.cat([family(chunk) for chunk in states.split(chunk_size)])
    logs = logs.reshape(-1, phi.shape[-1], phi.shape[-1])
    missing = (zeros[indices] & logs.real.isfinite()).flatten(1).any(dim=1)
    if not bool(missing.any()):
        return None
    indices, logs = indices[missing], logs[missing]
    relative = logs.real.to(torch.float64) - col_scales
    if bool((relative.isnan() | relative.isposinf()).any()):
        raise NumericalValueError("nonfinite log amplitudes during NES pivot recovery")

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    k = phi.shape[-1]
    row_offsets, column_offsets, matched = [], [], []
    for i, matrix in enumerate(relative.detach().cpu().numpy()):
        try:
            row_index, permutation = linear_sum_assignment(matrix, maximize=True)
        except ValueError:
            # A sparse finite support can have no full permutation.
            continue
        pivot = matrix[row_index, permutation]
        differences = matrix - pivot[:, None]
        finite = np.isfinite(matrix)
        if not np.isfinite(differences[finite]).all():
            raise NumericalValueError("NES pivot differences exceed the FP64 log range")
        reverse = np.where(finite, -700.0 - differences, -np.inf)
        column = np.zeros(k, dtype=matrix.dtype)
        # Forward constraints cap nonmatched entries. Reverse constraints retain their magnitude.
        for _ in range(k - 1):
            forward_bound = (column[permutation, None] + differences).max(axis=0)
            reverse_bound = (column[None, :] + reverse).max(axis=1)
            column = np.maximum(column, forward_bound)
            column[permutation] = np.maximum(column[permutation], reverse_bound)
        residual = (differences + column[permutation, None] - column[None, :])[finite]
        if (
            not np.isfinite(residual).all()
            or residual.min() < -700.000000001
            or residual.max() > 1e-9
        ):
            raise NumericalValueError("NES pivot scales cannot retain every finite entry in FP64")
        row_offsets.append(pivot - column[permutation])
        column_offsets.append(column)
        matched.append(i)
    if not matched:
        return None
    row = torch.as_tensor(np.stack(row_offsets), device=phi.device)
    column = torch.as_tensor(np.stack(column_offsets), device=phi.device)
    logs = logs[matched].to(torch.complex128 if logs.is_complex() else torch.float64)
    values = amplitude_from_logs(logs, col_scales + row[:, :, None] + column[:, None, :])
    if not phi.is_complex():
        values = values.real
    if bool(~values.isfinite().all() | (logs.real.isfinite() & values.eq(0)).any()):
        raise NumericalValueError("NES pivots cannot share an FP64 gauge with all finite entries")
    return indices[matched], values.to(phi.dtype), row, column


def _nes_axis_gauges(phi, action, dim):
    sizes = phi.abs()
    peaks = sizes.amax(dim=dim)
    gauges = torch.where(peaks > 0, peaks.log(), 0)
    floor = sizes.masked_fill(sizes.eq(0), torch.inf).amin(dim=dim)
    if action is not None:
        action_sizes = action.abs()
        gauges = torch.maximum(gauges, action_sizes.amax(dim=dim).log() - 700.0)
        floor = torch.minimum(
            floor, action_sizes.masked_fill(action_sizes.eq(0), torch.inf).amin(dim=dim)
        )
    # Leave room for finite subnormal entries already present in the current gauge.
    return torch.minimum(gauges, (floor.log() + 740.0).clamp_min(0))


def equilibrate_nes_tuples(phi, recovered, action=None):
    """Balance columns and restore row pivot scale only in recovered tuples."""
    col_gauges = _nes_axis_gauges(phi, action, -2).masked_fill(~recovered[:, None], 0)
    col_phi = scale_amplitude(phi, -col_gauges[:, None, :])
    col_action = None if action is None else scale_amplitude(action, -col_gauges[:, None, :])
    # Column equilibration can leave weak pivot rows even though each column peaks near one.
    row_gauges = _nes_axis_gauges(col_phi, col_action, -1).masked_fill(~recovered[:, None], 0)
    shift = -row_gauges[:, :, None] - col_gauges[:, None, :]
    scaled_phi = scale_amplitude(phi, shift)
    lost = (phi.ne(0) & scaled_phi.eq(0)).any() | ~scaled_phi.isfinite().all()
    if bool(lost):
        raise NumericalValueError("NES tuple cannot retain finite entries after equilibration")
    return scaled_phi, row_gauges, col_gauges


def fill_nes_amplitudes(family, rows, phi, gauges, recovered, chunk_size):
    """Restore entries lost before a recovered tuple had its final gauge."""
    selected = recovered[:, None].expand_as(phi[..., 0])
    configs = rows[selected.flatten()]
    if len(configs) == 0:
        return phi
    scales = gauges[selected]
    logs = torch.cat([family(batch) for batch in configs.split(chunk_size)])
    logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)
    values = amplitude_from_logs(logs, scales)
    if not phi.is_complex():
        values = values.real
    values = values.to(phi.dtype)
    if bool(~values.isfinite().all() | (logs.real.isfinite() & values.eq(0)).any()):
        raise NumericalValueError("NES tuple amplitudes cannot share an FP64 gauge")
    phi[selected] = values
    return phi


def scaled_wavefunction(model, states, log_scale):
    """Evaluate a single state at a frozen scalar or per-row scale, including nodal AD."""
    scale = frozen_scale(log_scale, states.device)
    amp_fn = getattr(model, "amplitude", None)
    if amp_fn is None:
        return amplitude_from_logs(wavefunction_values(model, states), scale)
    if scale.ndim == 0 or getattr(model, "amplitude_supports_row_scale", False):
        return check_wavefunction_values(amp_fn(states, log_scale=scale), states)
    if len(states) == 0:
        return check_wavefunction_values(amp_fn(states, log_scale=0.0), states)
    # The scalar extension point needs the target scale before evaluating each row.
    return torch.cat(
        [
            check_wavefunction_values(amp_fn(row, log_scale=shift), row)
            for row, shift in zip(states.split(1), scale.unbind(), strict=True)
        ]
    )


def wavefunction_values(model, states, *, parameters=None):
    """Read one model batch while retaining its autograd history and dtype."""
    return check_wavefunction_values(forward(model, states, parameters), states)


def check_wavefunction_values(values, states):
    """Validate values from either a forward call or prepared neighbor evaluation."""
    if (
        not isinstance(values, torch.Tensor)
        or values.shape != (len(states),)
        or values.device != states.device
        or not (values.is_floating_point() or values.is_complex())
    ):
        raise ValueError("model must return a floating or complex logψ[B] on the input device")
    return values


def wavefunction_logs(model, states, chunk_size):
    """Evaluate enumerated configurations in FP64 or complex128."""
    if not len(states):
        return states.new_empty(0, dtype=torch.complex128)
    logs = torch.cat([wavefunction_values(model, batch) for batch in states.split(chunk_size)])
    return logs.to(torch.complex128 if logs.is_complex() else torch.float64)


def model_device(model, device=None):
    """Resolve the state device, defaulting to the first model parameter or buffer."""
    if device is not None:
        device = torch.device(device)
        # A bare CUDA generator keeps its unindexed device, unlike the tensors it produces.
        if device.type == "cuda" and device.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return device
    if isinstance(model, torch.nn.Module):
        for tensors in (model.parameters(), model.buffers()):
            first = next(tensors, None)
            if first is not None:
                return first.device
    return torch.device("cpu")
