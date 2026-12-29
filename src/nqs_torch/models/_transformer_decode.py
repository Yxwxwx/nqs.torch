"""Batch-local KV storage, precision-aware projections and prefix decoding."""

from contextlib import nullcontext
from functools import partial
from typing import NamedTuple

import torch
from torch import nn

from nqs_torch._dispatch import (
    prefix_projection_rows,
    use_gram_products,
    use_triton_prefix_attention,
    use_triton_transformer_norm,
)
from nqs_torch._precision.runtime import (
    compute_parameter,
    dense,
    dense_dtype,
    dense_parameter,
    precision_identity,
    uses_precision,
)
from nqs_torch.memory import _inference_budget

from .autoregressive import _normalized


def _mixed_projection(x, norm, linear, *, gelu=False, fuse_norm=False):
    weight = compute_parameter(norm.weight, x.dtype)
    bias = compute_parameter(norm.bias, x.dtype)
    if (
        fuse_norm
        and x.dtype == torch.float64
        and x.is_contiguous()
        and weight.is_contiguous()
        and bias.is_contiguous()
    ):
        from nqs_torch._kernels.triton.models.normalization import normalize

        dtype = torch.float32 if dense_dtype(linear) == torch.float32 else x.dtype
        normalized = normalize(x, weight, bias, norm.eps, dtype)
    else:
        normalized = nn.functional.layer_norm(x, norm.normalized_shape, weight, bias, norm.eps)
    return dense(linear, normalized, activation=nn.functional.gelu if gelu else None)


def _reference_normalization(x, norm):
    weight, bias = norm.weight, norm.bias
    if weight.shape == bias.shape == (x.shape[-1],) and all(
        tensor.device == x.device
        and tensor.dtype == torch.float64
        and tensor.is_contiguous()
        and not tensor.is_neg()
        for tensor in (x, weight, bias)
    ):
        from nqs_torch._kernels.triton.models.normalization import normalize

        return normalize(x, weight, bias, norm.eps, torch.float64)
    return norm(x)


def _reference_projection(x, norm, linear, *, gelu=False):
    x = linear(_reference_normalization(x, norm))
    return nn.functional.gelu(x) if gelu else x


class _TreeAffines(torch.overrides.TorchFunctionMode):
    """Keep custom Linear forwards intact, replacing only their dense FP64 operation."""

    def __init__(self, decoder, workspace):
        self.parameters = {id(p) for p in decoder.parameters()}
        self.workspace = workspace

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is nn.functional.linear and len(args) == 3 and not kwargs:
            x, weight, bias = args
            if (
                id(weight) in self.parameters
                and id(bias) in self.parameters
                and type(x) is torch.Tensor
                and type(weight) is type(bias) is nn.Parameter
                and x.ndim == 3
                and x.shape[1] == 1
                and not torch.is_grad_enabled()
                and not torch.is_autocast_enabled()
                and torch.autograd.forward_ad._current_level < 0
                and not torch._C._are_functorch_transforms_active()
            ):
                from nqs_torch._kernels.triton.linalg.products import affine_projection

                out = affine_projection(x[:, 0], weight, bias, self.workspace)
                if out is not None:
                    return out[:, None, :]
        return func(*args, **(kwargs or {}))


def _tree_affines(decoder, tokens, nodes):
    budget = _inference_budget.get()
    if (
        not budget
        or not use_gram_products(tokens.device)
        or torch.overrides.has_torch_function_unary(tokens)
    ):
        return nullcontext()
    length = tokens.shape[1]
    live = nodes * (decoder.full_sequence_workspace(length) // length) + 64 * tokens.numel()
    return _TreeAffines(decoder, budget - live) if live < budget else nullcontext()


def _mixed_decode_projection(x, norm, linear, *, gelu=False, residual=None):
    from nqs_torch._kernels.triton.models.prefix_projection import project

    operands = None
    if dense_dtype(linear) != "reference":
        operands = (
            dense_parameter(linear, linear.weight),
            dense_parameter(linear, linear.bias, dtype=torch.float32),
        )
    norm_operands = None
    if norm is not None:
        norm_operands = (
            compute_parameter(norm.weight, x.dtype),
            compute_parameter(norm.bias, x.dtype),
        )
    return project(
        x,
        norm,
        linear,
        gelu=gelu,
        operands=operands,
        norm_operands=norm_operands,
        residual=residual,
    )


class _Cache(NamedTuple):
    node: torch.Tensor
    layers: tuple
    paths: torch.Tensor | None
    history_bytes: int = 0
    owner: object = None


class _DecodeSession:
    """For shared history each depth owns K,V only for distinct consumed prefixes."""

    def __init__(self, model, device, policy, budget):
        self.model = model
        self.precision = precision_identity()
        self.decoder = model.amplitude_model
        self.fixed_bytes = model.constraint.nbytes
        if self.fixed_bytes > budget:
            raise MemoryError("Transformer prefix tables exceed sampling budget")
        self.tables = model.constraint.tables(device)
        self.device, self.budget = device, budget - self.fixed_bytes
        self.paged = (
            self.decoder.tokens.weight.dtype == torch.float64
            and policy in ("auto", "shared_prefix")
            and use_triton_prefix_attention(
                device, model.execution, self.decoder.width // self.decoder.heads, len(self.tables)
            )
        )
        self.shared, self.uncached = self.paged or policy == "shared_prefix", policy == "none"
        self.owner = object()
        self.project_rows = (
            prefix_projection_rows(self.decoder.width, max(self.decoder.hidden, model.bos))
            if self.paged
            else 0
        )
        self.project = None
        self.mixed = uses_precision(self.decoder)
        if self.project_rows and self.decoder.can_fuse_projections():
            from nqs_torch._kernels.triton.models.prefix_projection import project

            self.project = _mixed_decode_projection if self.mixed else project
            if self.mixed:
                # This path fuses operand conversion with each incremental projection.
                self.project_rows = min(512, 2 * self.project_rows)
        elif (
            not self.paged
            and not self.mixed
            and not self.uncached
            and self.precision is None
            and self.decoder.tokens.weight.dtype == torch.float64
            and 32 <= self.decoder.width <= 128
            and not torch.is_autocast_enabled()
            and use_triton_transformer_norm(device, model.execution, reference=True)
            and self.decoder.can_fuse_projections()
        ):
            self.project = _reference_projection
        self.peak_bytes = self.materialized_bytes = 0

    def initial(self, batch_size):
        if self.uncached:
            return None
        node = torch.zeros(batch_size, dtype=torch.int64, device=self.device)
        return _Cache(
            node, (), node.new_empty((batch_size, 0)) if self.shared else None, owner=self.owner
        )

    def row_bytes(self, site):
        if self.uncached:
            return 0
        decoder = self.decoder
        assert decoder is not None
        return (
            8 * (1 + site * int(self.shared))
            + 2 * len(decoder.blocks) * site * decoder.width * decoder.tokens.weight.element_size()
        )

    def branch_bytes(self, site):
        # A paged child owns its node and addresses, while the parent pages remain live.
        return 8 * (1 + site) if self.paged else self.row_bytes(site)

    @staticmethod
    def _kv_bytes(layers):
        # At the first position K and V are views into the same QKV projection.
        storage = {}
        for pair in layers:
            for tensor in pair:
                buf = tensor.untyped_storage()
                storage[buf.data_ptr()] = buf.nbytes()
        return sum(storage.values())

    def storage_tensors(self, cache):
        if self.paged:
            return (cache.node, cache.paths, *cache.layers)
        data = (cache.node,) if cache.paths is None else (cache.node, cache.paths)
        pages = cache.layers if self.shared else (cache.layers,)
        return (*data, *(t for page in pages for pair in page for t in pair))

    def workspace(self, site):
        dec = self.decoder
        assert dec is not None and self.model is not None
        if self.uncached:
            return dec.full_sequence_workspace(site + 1)
        if self.paged:
            # Two path tables, one new KV page, embeddings, projections and legal logits.
            return 8 * (
                2 * (site + 1)
                + 2 * len(dec.blocks) * dec.width
                + 12 * dec.width
                + 3 * dec.hidden
                + 4 * self.model.bos
                + 16
            )
        return 3 * self.row_bytes(site + 1) + 8 * (
            12 * dec.width + 3 * dec.hidden + 3 * dec.heads * (site + 1)
        )

    def retained(self, cache):
        if cache is None:
            return 0
        size = cache.history_bytes + cache.node.untyped_storage().nbytes()
        return size if cache.paths is None else size + cache.paths.untyped_storage().nbytes()

    @torch.no_grad()
    def step(self, prefix, *, site, cache):
        if self.model is None:
            raise RuntimeError("decode session is closed")
        decoder = self.decoder
        assert decoder is not None
        paged = self.paged
        if self.precision != precision_identity():
            raise RuntimeError("decode session precision changed during sampling")
        if paged:
            if (
                not isinstance(cache, _Cache)
                or cache.owner is not self.owner
                or prefix.device != self.device
                or prefix.dtype != torch.int64
                or prefix.shape != (len(cache.node), site)
                or cache.paths is None
                or cache.paths.shape != prefix.shape
                or not 0 <= site < len(self.tables)
            ):
                raise ValueError(
                    "prefix and KV history must belong to the same decode session and depth"
                )
            if torch.cuda.current_device() != self.device.index:
                with torch.cuda.device(self.device):
                    return self.step(prefix, site=site, cache=cache)
        if len(prefix) * self.workspace(site) + self.retained(cache) > self.budget:
            raise MemoryError("incremental KV history and attention workspace exceed budget")
        if self.uncached:
            return self.model.conditional_log_probs(prefix, site=site), None
        node = cache.node
        if site:
            token = prefix[:, -1:]
            node = self.tables[site - 1][node, token[:, 0]]
        else:
            token = node.new_full((len(prefix), 1), self.model.bos)
        history = cache.layers
        prefix_attention = page = paths = None
        if paged:
            from nqs_torch._kernels.triton.models.prefix_attention import attend, extend_paths

            dec = decoder
            page = dec.tokens.weight.new_empty(
                (len(node), len(dec.blocks), 2, dec.heads, dec.width // dec.heads),
                dtype=dec.activation_dtype() if self.mixed else dec.tokens.weight.dtype,
            )
            paths = extend_paths(cache.paths, page)
            prefix_attention = partial(attend, page=page, paths=paths)
            history = None
        elif self.shared and site:
            assert cache.paths is not None
            history = tuple(
                tuple(
                    torch.stack(
                        [page[layer][kv][cache.paths[:, i]] for i, page in enumerate(cache.layers)],
                        dim=2,
                    )
                    for kv in range(2)
                )
                for layer in range(len(decoder.blocks))
            )
            self.materialized_bytes += len(prefix) * (self.row_bytes(site) - 8 * (1 + site))
        logits, updated = decoder.decode(
            token,
            start=site,
            history=history if site else None,
            prefix_attention=prefix_attention,
            project=self.project
            if self.project is _reference_projection or len(node) <= self.project_rows
            else None,
        )
        if paged:
            assert page is not None and paths is not None
            out = _Cache(
                node, (*cache.layers, page), paths, cache.history_bytes + page.nbytes, self.owner
            )
        elif self.shared:
            assert cache.paths is not None
            # Own only the new token; a view into concatenated history would retain it.
            page = tuple(
                tuple(t[:, :, -1].clone(memory_format=torch.contiguous_format) for t in pair)
                for pair in updated
            )
            paths = torch.cat(
                (cache.paths, torch.arange(len(node), device=node.device)[:, None]), dim=1
            )
            out = _Cache(
                node, (*cache.layers, page), paths, cache.history_bytes + self._kv_bytes(page)
            )
        else:
            out = _Cache(node, updated, None, self._kv_bytes(updated))
        self.peak_bytes = max(self.peak_bytes, self.retained(out))
        table = self.tables[site]
        logits = logits[:, 0, : table.shape[1]]
        if self.paged and table.shape[1] <= 32 and logits.dtype == torch.float64:
            from nqs_torch._kernels.triton.hilbert.prefix import conditional_logs

            return conditional_logs(logits, node, table), out
        return _normalized(logits, table[node] >= 0, sampling=True), out

    def branch(self, cache, parent):
        if self.uncached:
            return None
        if self.shared:
            result = _Cache(
                cache.node[parent],
                cache.layers,
                cache.paths[parent],
                cache.history_bytes,
                cache.owner,
            )
        else:
            layers = tuple(tuple(t[parent] for t in pair) for pair in cache.layers)
            size = cache.history_bytes if isinstance(parent, slice) else self._kv_bytes(layers)
            result = _Cache(cache.node[parent], layers, None, size)
        self.peak_bytes = max(self.peak_bytes, self.retained(result))
        return result

    def close(self):
        self.model = self.decoder = None
