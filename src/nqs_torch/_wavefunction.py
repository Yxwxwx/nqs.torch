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


class _Ldexp(torch.autograd.Function):
    """Exact ldexp(x, int_power) with linear JVP and VJP for both positive and negative exponents.

    Works around PyTorch's LdexpBackward0 evaluating integer ``2 ** power == 0`` for ``power < 0``.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, power):
        return torch.ldexp(x, power)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, power = inputs
        ctx.save_for_backward(power)
        ctx.save_for_forward(power)

    @staticmethod
    def backward(ctx, grad):  # pyright: ignore[reportIncompatibleMethodOverride]
        (power,) = ctx.saved_tensors
        return torch.ldexp(grad, power), None

    @staticmethod
    def jvp(ctx, d_x, _d_power):  # pyright: ignore[reportIncompatibleMethodOverride]
        (power,) = ctx.saved_tensors
        return torch.ldexp(d_x, power)


def scale_amplitude(value, log_multiplier):
    """Apply a real exponential scale without overflowing the multiplier at a node."""
    # Beyond this interval every nonzero FP64 component already over/underflows.
    # ldexp scales its mantissa directly, retaining exact zero and representable products.
    bounded = log_multiplier.clamp(-2048.0, 2048.0)
    power = (bounded / math.log(2)).round().detach()
    fraction = (bounded - power * math.log(2)).exp()
    power = power.to(torch.int32)
    if value.is_complex():
        parts = torch.view_as_real(value.resolve_conj())
        return torch.view_as_complex(_Ldexp.apply(parts * fraction[..., None], power[..., None]))
    return _Ldexp.apply(value * fraction, power)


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
