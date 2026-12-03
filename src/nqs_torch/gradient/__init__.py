"""Real-parameter derivatives of real or complex PyTorch wavefunctions."""

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.distributed import SampleParallel


def trainable_parameters(model):
    """Return parameters in module order, shared by VJP, SR and optimizers."""
    params = tuple(p for p in model.parameters() if p.requires_grad)
    if any(not p.is_floating_point() for p in params):
        raise TypeError("VMC trainable parameters must be real floating-point tensors")
    return params


@torch.enable_grad()
def vjp(call, params, x, cotangent, *, chunk_size=4096):
    """Compute Re(Jᴴ cotangent) in real parameter coordinates by chunked VJPs."""
    result = tuple(torch.zeros_like(p) for p in params)
    if not params:
        return result
    for states, target in zip(x.split(chunk_size), cotangent.split(chunk_size), strict=True):
        if not len(states):
            continue
        values = wavefunction_values(call, states)
        if values.requires_grad:
            target = target if values.is_complex() else target.real
            derivatives = torch.autograd.grad(
                values, params, target.to(values.dtype), allow_unused=True
            )
            for accum, grad in zip(result, derivatives, strict=True):
                if grad is not None:
                    accum.add_(grad)
    return result


def energy_gradient(
    model, x, weights, centered_energy, *, chunk_size=4096, parallel=SampleParallel()
):
    """Calculate 2 Re E[O* (E_loc − E)] from globally normalized weights."""
    params = trainable_parameters(model)
    gradient = before_collective(
        vjp, model, params, x, 2 * weights * centered_energy, chunk_size=chunk_size
    )
    for component in gradient:
        parallel.sum_(component)
    return gradient
