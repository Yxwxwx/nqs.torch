"""Parameter layout and adjoint for factored log-wavefunction derivatives."""

import torch


def _parameter_layout(derivatives, widths):
    layout = getattr(derivatives.model, "ntk_parameter_blocks", None)
    if layout is None or derivatives.parameters[0].dtype != torch.float64:
        return None
    offsets = {}
    start = 0
    for parameter in derivatives.model.parameters():
        if parameter.requires_grad:
            stop = start + parameter.numel()
            offsets[id(parameter)] = slice(start, stop)
            start = stop
    blocks = layout()
    references = [id(parameter) for weight, biases in blocks for parameter in (weight, *biases)]
    if (
        len(blocks) != len(widths)
        or len(references) != len(offsets)
        or set(references) != offsets.keys()
    ):
        return None
    return [
        (offsets[id(weight)], tuple(offsets[id(bias)] for bias in biases))
        for weight, biases in blocks
    ]


def _factor_adjoint(blocks, target, n_parameters):
    """Apply the transpose for [sample, amplitude/phase] position weights."""
    vector = target.new_empty(n_parameters)
    for activations, delta, weight, biases in blocks:
        weighted = (delta * target[:, :, None]).sum(dim=1)
        vector[weight].copy_((weighted.T @ activations).flatten())
        if biases:
            bias_value = weighted.sum(0)
            for bias in biases:
                vector[bias].copy_(bias_value)
    return vector
