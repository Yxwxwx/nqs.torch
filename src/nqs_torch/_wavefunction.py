"""Tensor contracts shared by sampling, estimators and differentiation."""

import math

import torch

from ._precision.runtime import forward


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
        ctx.save_for_backward(log_multiplier, output if ctx.needs_input_grad[1] else None)
        ctx.save_for_forward(log_multiplier, output)

    @staticmethod
    def backward(ctx, grad):  # pyright: ignore[reportIncompatibleMethodOverride]
        log_multiplier, output = ctx.saved_tensors
        grad_x = _ScaleAmplitude.apply(grad, log_multiplier).sum_to_size(ctx.input_shape)
        grad_scale = None if output is None else (grad * output).sum_to_size(log_multiplier.shape)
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


def log_scale_axes(log_scale, batch: int, n_states: int, device: torch.device) -> torch.Tensor:
    """Normalize a frozen scale to a scalar or explicit, broadcastable [row, state] axes."""
    scale = torch.as_tensor(log_scale, device=device, dtype=torch.float64).detach()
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


def scaled_wavefunction(model, states, log_scale):
    """Evaluate a single state at a frozen scalar or per-row scale, including nodal AD."""
    scale = torch.as_tensor(log_scale, device=states.device, dtype=torch.float64).detach()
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


def model_device(model):
    """Use the first model parameter or buffer for default state allocation."""
    if isinstance(model, torch.nn.Module):
        for tensors in (model.parameters(), model.buffers()):
            first = next(tensors, None)
            if first is not None:
                return first.device
    return torch.device("cpu")
