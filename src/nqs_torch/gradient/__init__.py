"""Real-parameter derivatives of real or complex PyTorch wavefunctions."""

from collections.abc import Callable, Sequence
from typing import cast

import torch
from torch import Tensor

from nqs_torch._precision.failure import before_collective
from nqs_torch._precision.runtime import uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.distributed import SampleParallel


def trainable_parameters(model: torch.nn.Module) -> tuple[torch.nn.Parameter, ...]:
    """Return parameters in module order, shared by VJP, SR and optimizers."""
    params = tuple(p for p in model.parameters() if p.requires_grad)
    if any(not p.is_floating_point() for p in params):
        raise TypeError("VMC trainable parameters must be real floating-point tensors")
    return params


def _check_cotangent(x: Tensor, cotangent: Tensor) -> None:
    if cotangent.shape != (len(x),) or cotangent.device != x.device:
        raise ValueError("VJP cotangent must be [B] on the configuration device")


@torch.enable_grad()
def vjp(
    call: Callable[[Tensor], Tensor],
    params: Sequence[Tensor],
    x: Tensor,
    cotangent: Tensor,
    *,
    chunk_size: int = 4096,
) -> tuple[Tensor, ...]:
    """Compute Re(Jᴴ cotangent) in real parameter coordinates by chunked VJPs."""
    _check_cotangent(x, cotangent)
    result = tuple(torch.zeros_like(p) for p in params)
    if not params:
        return result
    for states, target in zip(x.split(chunk_size), cotangent.split(chunk_size), strict=True):
        if not len(states):
            continue
        values = wavefunction_values(call, states)
        _accumulate_vjp(result, values, params, target)
    return result


def _accumulate_vjp(result, values, params, target):
    """Pull back through an existing forward pass, including unused parameters."""
    if values.requires_grad:
        target = target if values.is_complex() else target.real
        derivatives = torch.autograd.grad(
            values, params, target.to(values.dtype), allow_unused=True
        )
        for accum, grad in zip(result, derivatives, strict=True):
            if grad is not None:
                accum.add_(grad)


def weighted_vjp(
    model: torch.nn.Module,
    x: Tensor,
    weights: Tensor,
    target: Tensor,
    *,
    chunk_size: int = 4096,
    parallel: SampleParallel = SampleParallel(),
) -> tuple[torch.Tensor, ...]:
    """Calculate Re(Jᴴ W target) from globally normalized weights and a frozen target."""
    params = trainable_parameters(model)
    packed = (
        parallel.group is not None
        and len(params) > 1
        and all(p.dtype == params[0].dtype and p.device == params[0].device for p in params[1:])
    )

    def local_gradient() -> torch.Tensor | tuple[torch.Tensor, ...]:
        # Reject [B,1] inputs before broadcasting could allocate a [B,B] residual.
        if weights.shape != (len(x),) or target.shape != (len(x),):
            raise ValueError("VJP weights and target must be vectors [B]")
        if weights.is_complex() or weights.device != x.device or target.device != x.device:
            raise ValueError("VJP requires real weights and all rows on the same device")
        weighted = weights.detach() * target.detach()
        if packed:
            from ._log_derivatives import flatten

            def compute(rows, cotangent):
                return flatten(vjp(model, params, rows, cotangent, chunk_size=chunk_size))

            if x.device.type == "cuda" and uses_precision(model):
                from nqs_torch._kernels.native.cuda.vjp_graph import replay_vjp

                captured = replay_vjp(model, x, weighted, chunk_size, compute)
                if captured is not None:
                    return captured
            return compute(x, weighted)
        return vjp(model, params, x, weighted, chunk_size=chunk_size)

    gradient = before_collective(local_gradient)
    if packed:
        from ._log_derivatives import unflatten

        return unflatten(parallel.sum_(cast(torch.Tensor, gradient)), params)
    gradient = cast(tuple[torch.Tensor, ...], gradient)
    for component in gradient:
        parallel.sum_(component)
    return gradient


def energy_gradient(
    model: torch.nn.Module,
    x: Tensor,
    weights: Tensor,
    centered_energy: Tensor,
    *,
    chunk_size: int = 4096,
    parallel: SampleParallel = SampleParallel(),
) -> tuple[torch.Tensor, ...]:
    """Calculate 2 Re E[O* (E_loc − E)] from globally normalized weights."""
    return weighted_vjp(
        model, x, weights, 2 * centered_energy, chunk_size=chunk_size, parallel=parallel
    )


from ._amplitude import (  # noqa: E402
    AmplitudeTangentOperator,
    FrozenSnapshot,
    RealParameterLayout,
    det_action,
    node_safe_det,
    node_safe_det_and_cofactors,
    realify_residual,
    row_replacement_det_action,
)

__all__ = [
    "AmplitudeTangentOperator",
    "FrozenSnapshot",
    "RealParameterLayout",
    "det_action",
    "energy_gradient",
    "node_safe_det",
    "node_safe_det_and_cofactors",
    "realify_residual",
    "row_replacement_det_action",
    "trainable_parameters",
    "vjp",
    "weighted_vjp",
]
