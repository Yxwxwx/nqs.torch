"""Per-configuration log derivatives for real row-wise spatial networks."""

import torch
from torch import nn
from torch.nn.modules import module

from nqs_torch._precision.runtime import precision_identity
from nqs_torch.wavefunction import FactorLayout


def _leaves(net):
    if type(net) is nn.Sequential:
        for child in net:
            yield from _leaves(child)
    else:
        yield net


def spatial_layout(model):
    """Resolve a sequential backbone without installing hooks or changing its state."""
    net = model.backbone
    if (
        type(net) is not nn.Sequential
        or getattr(net, "rowwise_occupations", False) is not True
        or not model.real_amplitudes
        or precision_identity() is not None
        or torch.is_inference_mode_enabled()
        or module._global_forward_hooks
        or module._global_forward_pre_hooks
        or module._global_backward_hooks
        or module._global_backward_pre_hooks
        or any(
            m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
            or "forward" in vars(m)
            or m._compiled_call_impl is not None
            for m in model.modules()
        )
    ):
        return None

    layers = tuple(_leaves(net))
    widths, blocks = [], []
    for i, layer in enumerate(layers):
        if type(layer) is nn.Linear:
            bias = () if layer.bias is None else (layer.bias,)
            widths.append((layer.in_features, layer.out_features, len(bias)))
            blocks.append((layer.weight, bias))
        elif type(layer) is nn.Embedding:
            if (
                i
                or layer.padding_idx is not None
                or layer.max_norm is not None
                or layer.scale_grad_by_freq
                or layer.sparse
            ):
                return None
            widths.append((0, layer.weight.numel(), 1))
            blocks.append((None, (layer.weight,)))
        elif i and (
            type(layer)
            not in (
                nn.Flatten,
                nn.Unflatten,
                nn.Identity,
                nn.SiLU,
                nn.Tanh,
                nn.Sigmoid,
                nn.GELU,
                nn.ReLU,
            )
            or getattr(layer, "inplace", False)
        ):
            return None

    # A parameter-free first layer may encode integer occupations. Reject tied,
    # frozen or unaccounted parameters before constructing the sample Gram.
    params = tuple(model.parameters())
    represented = [id(p) for w, bias in blocks for p in (w, *bias) if p is not None]
    if (
        not blocks
        or represented != list(map(id, params))
        or any(p.dtype != torch.float64 or not p.requires_grad for p in params)
    ):
        return None

    @torch.enable_grad()
    def evaluate(x, *, retain_products=False, log_scale=None):
        inputs, outputs = [], []

        def spatial(rows):
            for layer in layers:
                value = layer(rows)
                if type(layer) in (nn.Linear, nn.Embedding):
                    inputs.append(rows.detach())
                    outputs.append(value)
                rows = value
            return rows

        values = model._evaluate(x, log_scale, orbital_fn=spatial)
        if any(a.ndim != 2 for a in inputs):
            return None
        # The summed VJP preserves the sample axis because rows are independent.
        deltas = torch.autograd.grad(values.real.sum(), outputs)
        factors = []
        for i, (weight, _) in enumerate(blocks):
            a = torch.cat(inputs[i :: len(blocks)])
            d = torch.cat(deltas[i :: len(blocks)])
            if len(a) != len(x):
                return None
            if weight is None:
                # Repeated occupation IDs contribute to the same embedding row.
                table = d.new_zeros(len(x), layers[0].num_embeddings, d.shape[-1])
                table.scatter_add_(1, a.long().unsqueeze(-1).expand_as(d), d)
                a, d = d.new_empty(len(x), 0), table.flatten(1)
            factors.append((a, d[:, None]))
        return factors, None

    return FactorLayout(tuple(widths), tuple(blocks), 1, evaluate)
