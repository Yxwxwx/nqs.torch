"""Shared parameter layout, sample Gram and adjoint for affine derivative factors."""

from functools import partial

from ._backend import nvidia_arch
from ._dispatch import use_gram_products, use_triangular_factors
from ._precision.failure import optional_collective


def _factor_gram_kernel(n, device, parallel, *, panel_bytes=0):
    """All replicas must agree on the native product before independent solves."""
    from ._native import native_operator

    def resolve():
        if not use_triangular_factors(device, n):
            return None

        syrk = native_operator(device, "syrk_lower_")
        if syrk is None:
            return None
        from ._kernels.triton.linalg.gram import add_factor_gram

        return partial(add_factor_gram, syrk)

    available = panel_bytes if use_gram_products(device) else 0
    kernel, flags = optional_collective(
        resolve, parallel, device, metadata=(nvidia_arch(device) == (8, 9), available)
    )
    if kernel is None or not all(ada for ada, _ in flags):
        return kernel
    if (shared := min(limit for _, limit in flags)) > 0:
        return partial(kernel, panel_bytes=shared)
    # A worker with an older wheel keeps every replica on the two-buffer path.
    upper, _ = optional_collective(native_operator, parallel, device, device, "syrk_upper_")
    return partial(kernel, upper=upper)


def _parameter_layout(parameters, blocks, widths):
    """Map factor parameters onto the trainable flattened vector."""
    offsets = {}
    start = 0
    for parameter in parameters:
        if parameter.requires_grad:
            stop = start + parameter.numel()
            offsets[id(parameter)] = slice(start, stop)
            start = stop
    references = [
        id(parameter)
        for weight, biases in blocks
        for parameter in (weight, *biases)
        if parameter is not None
    ]
    if (
        len(blocks) != len(widths)
        or len(references) != len(offsets)
        or set(references) != offsets.keys()
    ):
        return None
    return [
        (
            None if weight is None else offsets[id(weight)],
            tuple(offsets[id(bias)] for bias in biases),
        )
        for weight, biases in blocks
    ]


def _factor_adjoint(blocks, target, n_parameters):
    """Apply the transpose for [sample, amplitude/phase] position weights."""
    vector = target.new_empty(n_parameters)
    _write_factor_adjoint(vector, blocks, target)
    return vector


def _write_factor_adjoint(vector, blocks, target, *, panel_bytes=0):
    """Write disjoint parameter slices of an affine adjoint."""
    if panel_bytes:
        from ._kernels.triton.linalg.products import adjoint_product_
    else:
        adjoint_product_ = None

    for activations, delta, weight, biases in blocks:
        if target.shape[1] == 1:
            weighted = delta[:, 0, :] * target[:, 0, None]
        else:
            weighted = (delta * target[:, :, None]).sum(dim=1)
        if weight is not None:
            out = vector[weight]
            if adjoint_product_ is None or not adjoint_product_(
                out, weighted, activations, panel_bytes
            ):
                out.copy_((weighted.T @ activations.to(weighted.dtype)).flatten())
        if biases:
            bias_value = weighted.sum(0)
            for bias in biases:
                vector[bias].copy_(bias_value)
