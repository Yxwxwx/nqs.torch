"""Row-wise spatial network inference and derivative factors."""

from typing import TypeGuard

import torch
from torch import nn
from torch.nn.modules import module

from nqs_torch._backend import has_triton, nvidia_arch
from nqs_torch._dispatch import use_spatial_inference, use_spatial_products
from nqs_torch._module_guards import has_plain_tree
from nqs_torch._precision.runtime import forward as precision_forward
from nqs_torch._precision.runtime import precision_identity
from nqs_torch._wavefunction import _require
from nqs_torch.memory import _storage_bytes
from nqs_torch.wavefunction import FactorLayout


def _linear_fp64(layer, x, embedding=None) -> TypeGuard[nn.Linear]:
    features = 1 if embedding is None else embedding.shape[1]
    return (
        type(layer) is nn.Linear
        and type(x) is torch.Tensor
        and x.ndim == 2
        and (bias := layer.bias) is not None
        and layer.weight.shape == (bias.numel(), x.shape[1] * features)
        and bias.ndim == 1
        and x.numel() * features < 2**31
        and len(x) * len(bias) < 2**31
        and all(
            t.dtype == torch.float64
            and t.device == x.device
            and t.is_contiguous()
            and not t.is_neg()
            for t in (x if embedding is None else embedding, layer.weight, bias)
        )
    )


def _embedded_projection(layers, x, budget):
    if len(layers) < 4 or len(x) < 256 or nvidia_arch(x.device) != (8, 9):
        return None
    embed, flatten, linear, activation = layers[:4]
    if (
        type(embed) is not nn.Embedding
        or embed.max_norm is not None
        or embed.weight.ndim != 2
        or len(embed.weight) != 3
        or not 1 <= embed.weight.shape[1] <= 16
        or type(flatten) is not nn.Flatten
        or (flatten.start_dim, flatten.end_dim) != (1, -1)
        or type(activation) is not nn.SiLU
        or activation.inplace
        or x.dtype != torch.int64
        or not x.is_contiguous()
        or x.is_neg()
        or not _linear_fp64(linear, x, embed.weight)
        or not 12 <= x.shape[1] <= 32
        or not 128 <= (width := len(linear.bias)) <= 512
        or width % 32
    ):
        return None
    # The table and output coexist, and the input can be a view of a larger batch.
    peak = _storage_bytes(x.device, (x,)) + 8 * (len(x) + 3 * x.shape[1]) * width
    if peak > budget:
        return None
    from nqs_torch._kernels.triton.models.activation import site_silu

    _require(((x >= 0) & (x < 3)).all(), "invalid spatial occupation")
    prefix = 7 if len(x) >= 8192 and budget - peak >= 8 * 3**7 * width else 0
    return site_silu(x, embed.weight, linear.weight, linear.bias, prefix)


def _occupied_projection(layer, reshape, hidden, occupations, order, budget):
    """Only occupied sites of the final spatial orbital tensor will be read."""
    batch, sites = occupations.shape
    size = reshape.unflattened_size
    if len(size) not in (2, 3) or size[-2:] != (sites, order):
        return None
    width = order if len(size) == 2 else order * size[0]
    features = hidden.shape[1]
    if nvidia_arch(hidden.device) == (8, 9):
        if batch < 128 or width < 8 or features < 96:
            return None
    elif (
        len(size) != 3
        or width < 16
        or width % 8
        or features < 256
        or batch < (4096 if width < 32 else 2048)
    ):
        return None
    if (
        reshape.dim not in (1, -1)
        or sites * width != len(layer.bias)
        or order * 2 > sites
        or width > 64
        or features > 512
        or features % 16
        or sites > 65535
        or hidden.numel() >= 2**31
        or layer.weight.numel() >= 2**31
        or len(hidden) != batch
        or occupations.dtype != torch.int64
        or occupations.device != hidden.device
        or not occupations.is_contiguous()
        or occupations.is_neg()
    ):
        return None
    free = (
        budget - _storage_bytes(hidden.device, (occupations, hidden)) - 8 * batch * len(layer.bias)
    )
    if free < 4 * sites * (batch + 1):
        return None
    if use_spatial_products(hidden, sites):
        from nqs_torch._kernels.triton.models.spatial import occupied_projection

        result = occupied_projection(hidden, layer.weight, layer.bias, occupations, order, free)
        if result is not None:
            return reshape(result)
    from nqs_torch._native import native_operator

    op = native_operator(hidden.device, "occupied_projection")
    if op is None:
        return None
    return reshape(
        op(hidden.detach(), layer.weight.detach(), layer.bias.detach(), occupations, order)
    )


def spatial_forward(net, x, execution, *, order=None, budget=0):
    """Apply optional epilogues only to plain sequential inference layers."""
    if type(net) is not nn.Sequential:
        return precision_forward(net, x)
    features = 0
    if order and 8 <= order <= 16 and 256 <= len(x) < 1024 and len(net) >= 2:
        projection = net[-2]
        if type(projection) is nn.Linear:
            features = projection.in_features
    if (
        not use_spatial_inference(x, execution, projection_features=features)
        or precision_identity() is not None
        or not has_plain_tree(net)
    ):
        return precision_forward(net, x)

    from nqs_torch._native import native_operator

    linear = native_operator(x.device, "spatial_linear")
    if linear is None and len(x) < 1024:
        return precision_forward(net, x)
    layers = tuple(net)
    occupations = x
    i = 0
    hidden = _embedded_projection(layers, x, budget)
    if hidden is not None:
        x, i = hidden, 4
        del hidden
    while i < len(layers):
        layer = layers[i]
        if i + 1 < len(layers) and _linear_fp64(layer, x):
            nxt = layers[i + 1]
            if (
                type(nxt) is nn.SiLU
                and not nxt.inplace
                and 32 <= x.shape[1] <= 96
                and 64 <= len(layer.bias) <= 512
            ):
                if linear is not None:
                    x = linear(x.detach(), layer.weight.detach(), layer.bias.detach(), True)
                else:
                    from nqs_torch._kernels.triton.models.activation import bias_silu_

                    x = bias_silu_(x @ layer.weight.T, layer.bias)
                i += 2
                continue
            if i == len(layers) - 2 and type(nxt) is nn.Unflatten:
                if order:
                    y = _occupied_projection(layer, nxt, x, occupations, order, budget)
                    if y is not None:
                        return y
                if (
                    len(x) >= 4096
                    and linear is not None
                    and 64 <= x.shape[1] <= 128
                    and 96 <= len(layer.bias) <= 320
                ):
                    return nxt(
                        linear(x.detach(), layer.weight.detach(), layer.bias.detach(), False)
                    )
        x = layer(x)
        i += 1
    return x


def _embedding_adjoint(a, d, size, execution):
    if (
        execution == "auto"
        and size == 3
        and len(a)
        and 1 <= a.shape[1] <= 32
        and 1 <= d.shape[-1] <= 16
        and max(d.numel(), 3 * len(a) * d.shape[-1]) < 2**31
        and d.dtype == torch.float64
        and a.device == d.device
        and a.is_contiguous()
        and d.is_contiguous()
        and nvidia_arch(d.device) == (8, 9)
        and has_triton()
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    ):
        from nqs_torch._kernels.triton.models.activation import site_adjoint

        return site_adjoint(a, d)
    table = d.new_zeros(len(a), size, d.shape[-1])
    return table.scatter_add_(1, a.long().unsqueeze(-1).expand_as(d), d)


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
            if len(inputs) == len(blocks):
                a, d = inputs[i].contiguous(), deltas[i].contiguous()
            else:
                a = torch.cat(inputs[i :: len(blocks)])
                d = torch.cat(deltas[i :: len(blocks)])
            if len(a) != len(x):
                return None
            if weight is None:
                # Repeated occupation IDs contribute to the same embedding row.
                table = _embedding_adjoint(a, d, layers[0].num_embeddings, model.execution)
                a, d = d.new_empty(len(x), 0), table.flatten(1)
            factors.append((a, d[:, None]))
        return factors, None

    return FactorLayout(tuple(widths), tuple(blocks), 1, evaluate)
