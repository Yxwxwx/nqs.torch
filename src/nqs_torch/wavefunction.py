"""Batch-scoped optional operations on ordinary PyTorch wavefunctions."""

from functools import partial, singledispatch, wraps
from inspect import getattr_static
from typing import Callable, NamedTuple

from torch import Tensor


class PreparedNeighbors(NamedTuple):
    """Center logs and evaluate(parent, states) returning absolute neighbor logs."""

    logpsi: Tensor
    evaluate: Callable


class PreparedLogAdjoint(NamedTuple):
    """Center logs, flat real-parameter VJP and device-scalar failure flag."""

    logpsi: Tensor
    vjp: Callable
    invalid: Tensor


class LogLinearization(NamedTuple):
    """Products in flat trainable-parameter order for one frozen batch."""

    jvp: Callable | None = None
    vjp: Callable | None = None


class FactorLayout(NamedTuple):
    """Affine weight/bias blocks, row components and a bounded batch evaluator."""

    widths: tuple
    parameters: tuple
    components: int
    evaluate: Callable


def _operation(function):
    """Resolve once, including before a caller allocates optional workspace."""
    registry = singledispatch(function)

    def resolve(model):
        adapter = registry.dispatch(type(model))
        if adapter is function:
            method = getattr(model, function.__name__, None)
            # A proxy may forward an inner method while transforming its own forward.
            if (
                getattr(method, "__self__", model) is not model
                and getattr_static(model, function.__name__, None) is None
            ):
                return None
        else:
            method = partial(adapter, model)
        return None if method is None else partial(function, method)

    @wraps(function)
    def call(model, *args, **kwargs):
        method = resolve(model)
        return None if method is None else method(*args, **kwargs)

    call.implementation = registry.dispatch
    call.register = registry.register
    call.resolve = resolve
    return call


@_operation
def prepare_neighbors(model, x, *, n_neighbors):
    """Prepare one compact batch. Accept legacy pairs at the operation boundary."""
    value = model(x, n_neighbors=n_neighbors)
    return None if value is None else PreparedNeighbors(*value)


@_operation
def prepare_log_adjoint(model, x, *, chunk_size, memory_budget_bytes):
    """Prepare logs and their adjoint within the supplied workspace."""
    value = model(x, chunk_size=chunk_size, memory_budget_bytes=memory_budget_bytes)
    return None if value is None else PreparedLogAdjoint(*value)


@_operation
def inference_chunk_size(model, *, device, chunk_size):
    """Suggest an inference batch cap on this device."""
    return model(device=device, chunk_size=chunk_size)


@_operation
def linearize_log_wavefunction(model, x, *, memory_budget_bytes):
    """Prepare reusable directional products within the retained workspace budget.

    Return (LogLinearization, retained_bytes), or None to use ordinary autograd.
    """
    return model(x, memory_budget_bytes=memory_budget_bytes)


@_operation
def log_derivative_factors(model):
    """Describe factor dimensions before allocating the sample-space workspace."""
    return model()


@_operation
def conditional_log_probs(model, prefix, *, site):
    """Normalized log Born probabilities for legal local successors at site."""
    return model(prefix, site=site)


@_operation
def prepare_autoregressive(model, *, space, device, cache, memory_budget_bytes):
    """Create an incremental decode session owned by one sample call."""
    return model(space=space, device=device, cache=cache, memory_budget_bytes=memory_budget_bytes)


@_operation
def log_born_normalizer(model, *, space, device):
    """Exact log sum of |ψ|² in this Space for a raw autoregressive wavefunction."""
    return model(space=space, device=device)


@_operation
def finalize_autoregressive(model, x, *, log_probability):
    """Combine accumulated log Born probability with the absolute wavefunction phase."""
    return model(x, log_probability=log_probability)


def _sampling_signature(model, device):
    """Identify deterministic sample logs across the sampler-to-estimator handoff."""
    import torch
    from torch.nn.modules import module

    from ._precision.runtime import precision_identity

    if (
        not getattr(model, "sample_log_reuse", False)
        or not isinstance(model, torch.nn.Module)
        or torch.is_inference_mode_enabled()
        or module._global_forward_hooks
        or module._global_forward_pre_hooks
    ):
        return None
    modules = tuple(model.modules())
    if any(m._forward_hooks or m._forward_pre_hooks for m in modules):
        return None
    adapters = (
        conditional_log_probs,
        prepare_autoregressive,
        finalize_autoregressive,
        log_born_normalizer,
    )
    return (
        id(model),
        id(getattr(model, "space", None)),
        tuple((id(m), m.training, getattr_static(m, "forward")) for m in modules),
        tuple(
            (id(t), t._version, t.dtype, t.device) for t in (*model.parameters(), *model.buffers())
        ),
        tuple(
            (operation.implementation(type(model)), getattr_static(model, operation.__name__, None))
            for operation in adapters
        ),
        torch.is_autocast_enabled(device.type),
        torch.get_autocast_dtype(device.type),
        precision_identity(),
    )
