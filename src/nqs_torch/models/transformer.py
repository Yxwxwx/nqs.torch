"""Causal pre-norm Transformer and batch-scoped FP64 autoregressive decoding."""

from functools import partial
from operator import index
from typing import NamedTuple, cast

import torch
from torch import nn

from nqs_torch._dispatch import (
    prefix_projection_rows,
    use_triton_prefix_attention,
    use_triton_transformer_norm,
    use_triton_tree_attention,
)
from nqs_torch._module_guards import has_plain_forward, has_plain_tree
from nqs_torch._precision.runtime import (
    compute_parameter,
    dense,
    dense_dtype,
    dense_parameter,
    precision_identity,
    uses_precision,
)
from nqs_torch.wavefunction import PreparedNeighbors

from .autoregressive import Autoregressive, _normalized

_MAX_LOOKUP_ELEMENTS = 1 << 20


class _TokenEmbedding(nn.Embedding):
    def forward(self, input):
        tokens = input
        if (
            tokens.is_cuda
            and torch.is_grad_enabled()
            and self.weight.requires_grad
            and precision_identity() is not None
            and self.padding_idx is None
            and self.max_norm is None
            and not self.scale_grad_by_freq
            and not self.sparse
            and tokens.numel() * self.weight.numel() <= _MAX_LOOKUP_ELEMENTS
        ):
            # The mask gives autograd a reduction over tokens instead of atomic updates.
            selected = nn.functional.one_hot(tokens, self.num_embeddings).bool()
            return torch.where(selected[..., None], self.weight, 0.0).sum(dim=-2)
        return super().forward(tokens)


class _Block(nn.Module):
    norm: nn.LayerNorm
    qkv: nn.Linear

    def __init__(self, width, heads, hidden, factory):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, **factory)
        self.qkv = nn.Linear(width, 3 * width, **factory)
        self.output = nn.Linear(width, width, **factory)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width, **factory),
            nn.Linear(width, hidden, **factory),
            nn.GELU(),
            nn.Linear(hidden, width, **factory),
        )

    def forward(
        self,
        x,
        history=None,
        mask=None,
        *,
        prefix_attention=None,
        query_rows=None,
        layer=0,
        project=None,
        mixed=False,
    ):
        b, t, w = x.shape
        qkv = self.qkv(self.norm(x)) if project is None else project(x, self.norm, self.qkv)
        if mixed:
            qkv = qkv.to(x.dtype)
        qkv = qkv.reshape(b, t, 3, self.heads, w // self.heads)
        if prefix_attention is None:
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            if history is not None:
                k = torch.cat((history[0], k), dim=2)
                v = torch.cat((history[1], v), dim=2)
            if (
                (x.device.type == "cpu" or (mixed and x.dtype == torch.float32))
                and not torch.is_grad_enabled()
                and not torch._C._are_functorch_transforms_active()
            ):
                attended = nn.functional.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=(~mask if mask is not None and history is not None else None),
                    is_causal=mask is not None and history is None,
                )
            else:
                # Math attention supports forward and reverse AD, including vmap on Volta.
                scores = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-1, -2)
                if mask is not None:
                    scores = scores.masked_fill(mask, -torch.inf)
                attended = scores.softmax(-1) @ v
            history = (k, v)
        else:
            attended = prefix_attention(qkv, layer)
            if query_rows is not None:
                x = x.index_select(0, query_rows)
        attended = attended.transpose(1, 2).reshape(len(x), t, w)
        if project is _mixed_decode_projection:
            x = _mixed_decode_projection(attended, None, self.output, residual=x)
            hidden = _mixed_decode_projection(x, self.mlp[0], self.mlp[1], gelu=True)
            return _mixed_decode_projection(hidden, None, self.mlp[3], residual=x), history
        if mixed:
            assert project is not None
            x = x + dense(self.output, attended).to(x.dtype)
            mlp = dense(self.mlp[3], project(x, self.mlp[0], self.mlp[1], gelu=True))
        else:
            x = x + self.output(attended)
            mlp = (
                self.mlp(x)
                if project is None
                else self.mlp[3](project(x, self.mlp[0], self.mlp[1], gelu=True))
            )
        return x + mlp.to(x.dtype) if mixed else x + mlp, history


def _prefix_tree(tokens):
    """Group adjacent identical prefixes. Each node points to one original token."""
    rows, length = tokens.shape
    first = torch.ones_like(tokens, dtype=torch.bool)
    first[1:] = (tokens[1:] != tokens[:-1]).cumsum(1, dtype=torch.int32) > 0
    starts = first.T.contiguous().flatten()
    nodes = starts.nonzero().flatten()
    depth = nodes // rows
    positions = nodes.remainder(rows) * length + depth
    links = (starts.cumsum(0, dtype=torch.int32) - 1).view(length, rows).T.contiguous()
    return positions, depth, links


class _Decoder(nn.Module):
    def __init__(self, length, dim, width, heads, layers, hidden, factory):
        super().__init__()
        self.width, self.hidden, self.heads = width, hidden, heads
        self.tokens = _TokenEmbedding(dim + 1, width, **factory)
        self.position = nn.Embedding(length, width, **factory)
        self.blocks = nn.ModuleList(_Block(width, heads, hidden, factory) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(width, **factory), nn.Linear(width, dim, **factory))

    def can_fuse_projections(self, *, call_linear=False):
        if not has_plain_tree(self):
            return False
        if type(self.head) is not nn.Sequential or len(self.head) != 2:
            return False

        def supports(linear):
            # Only the path that calls each layer may retain a custom forward.
            return isinstance(linear, nn.Linear) if call_linear else type(linear) is nn.Linear

        pairs = [tuple(self.head)]
        for block in self.blocks:
            if type(block) is not _Block or not supports(block.output):
                return False
            mlp = block.mlp
            if (
                type(mlp) is not nn.Sequential
                or len(mlp) != 4
                or not supports(mlp[3])
                or type(mlp[2]) is not nn.GELU
                or mlp[2].approximate != "none"
            ):
                return False
            pairs.extend(((block.norm, block.qkv), (mlp[0], mlp[1])))
        return all(
            type(norm) is nn.LayerNorm
            and norm.normalized_shape == (self.width,)
            and norm.weight is not None
            and norm.bias is not None
            and supports(linear)
            and linear.bias is not None
            for norm, linear in pairs
        )

    def activation_dtype(self):
        """Use the native residual and K,V dtype when the logit head is protected."""
        if dense_dtype(self.head[1]) != "reference":
            return torch.float32
        return self.tokens.weight.dtype

    def full_sequence_workspace(self, length):
        """Estimate one FP64 sequence's activations, projections and attention."""
        return (
            8
            * length
            * (
                12 * self.width
                + 2 * len(self.blocks) * self.width
                + 3 * self.hidden
                + 3 * self.heads * length
                + 4 * self.tokens.num_embeddings
                + 10
            )
        )

    def decode(
        self, tokens, start=0, history=None, prefix_attention=None, project=None, *, hidden=False
    ):
        mixed = not torch.compiler.is_compiling() and uses_precision(self)
        if mixed and project is None:
            project = _mixed_projection
            identity = precision_identity()
            assert identity is not None
            model = identity[0].model
            if (
                type(model) is Transformer
                and 16 <= self.width <= 128
                and tokens.shape[1] > 1
                and not torch.is_grad_enabled()
                and not torch._C._are_functorch_transforms_active()
                and use_triton_transformer_norm(tokens.device, model.execution)
            ):
                project = partial(_mixed_projection, fuse_norm=True)
        t = tokens.shape[1]
        x = self.tokens(tokens) + self.position.weight[start : start + t]
        if mixed:
            x = x.to(self.activation_dtype())
        mask = None
        if t > 1:
            mask = torch.ones((t, start + t), device=tokens.device, dtype=torch.bool).triu(
                start + 1
            )
        keys = []
        for i, block in enumerate(self.blocks):
            x, kv = block(
                x,
                None if history is None else history[i],
                mask,
                prefix_attention=prefix_attention,
                layer=i,
                project=project,
                mixed=mixed,
            )
            keys.append(kv)
        if hidden:
            return self.head[0](x), tuple(keys)
        logits = self.head(x) if project is None else project(x, self.head[0], self.head[1])
        if mixed:
            logits = logits.to(self.tokens.weight.dtype)
        return logits, tuple(keys)

    def forward(self, tokens, *, project=None):
        return self.decode(tokens, project=project)[0]

    def tree_readout(self, tokens, legal):
        """Project each prefix once and return the hidden state after the final input."""
        from nqs_torch._kernels.triton.models.prefix_attention import tree_attention

        positions, depth, links = _prefix_tree(tokens)
        ids = tokens.flatten()[positions]
        x = (self.tokens(ids) + self.position(depth))[:, None]
        # Forced choices contribute log(1). They still supply K,V to later prefixes.
        emit = nn.functional.pad(legal.sum(-1) != 1, (0, 1), value=True)
        queries = emit.flatten()[positions].nonzero().flatten()
        pos = positions.int()
        for i, block in enumerate(self.blocks):
            final = i == len(self.blocks) - 1
            attend = partial(tree_attention, links=links, positions=pos[queries] if final else pos)
            x, _ = block(
                x,
                prefix_attention=attend,
                query_rows=queries if final else None,
                project=_reference_projection,
            )
        hidden = self.head[0](x[:, 0])
        partial_logits = self.head[1](hidden)
        logits = partial_logits.new_zeros((len(positions), partial_logits.shape[1]))
        logits.index_copy_(0, queries, partial_logits)
        # All terminal nodes form a contiguous suffix in both layouts.
        return logits[links[:, :-1]], hidden[links[:, -1] - len(positions)]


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


def _reference_projection(x, norm, linear, *, gelu=False):
    weight, bias = norm.weight, norm.bias
    if weight.shape == bias.shape == (x.shape[-1],) and all(
        tensor.device == x.device
        and tensor.dtype == torch.float64
        and tensor.is_contiguous()
        and not tensor.is_neg()
        for tensor in (x, weight, bias)
    ):
        from nqs_torch._kernels.triton.models.normalization import normalize

        x = normalize(x, weight, bias, norm.eps, torch.float64)
    else:
        x = norm(x)
    x = linear(x)
    return nn.functional.gelu(x) if gelu else x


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


class _Phase(nn.Module):
    def __init__(self, length, dim, factory):
        super().__init__()
        self.angles = nn.Parameter(torch.empty((length, dim), **factory))
        nn.init.normal_(self.angles, std=0.01)

    def forward(self, x):
        dim = self.angles.shape[1]
        if (
            x.is_cuda
            and torch.is_grad_enabled()
            and self.angles.requires_grad
            and precision_identity() is not None
            and x.numel() * dim <= _MAX_LOOKUP_ELEMENTS
        ):
            selected = nn.functional.one_hot(x.T, dim).bool()
            return torch.where(selected, self.angles[:, None, :], 0.0).sum(-1).sum(0)
        return self.angles.gather(1, x.T).sum(0)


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
        self.tables = model.constraint.tables(device)
        self.device, self.budget = device, budget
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


class Transformer(Autoregressive):
    """Normalized decoder-only model on the declared sites, with optional learned phase."""

    amplitude_model: _Decoder

    def __init__(
        self,
        space,
        *,
        d_model=64,
        n_heads=4,
        n_layers=4,
        dim_feedforward=256,
        complex_phase=True,
        neighbor_cache_bytes=0,
        phase_model=None,
        dtype=torch.float64,
        device=None,
        execution="auto",
    ):
        if min(d_model, n_heads, n_layers, dim_feedforward) < 1 or d_model % n_heads:
            raise ValueError(
                "positive Transformer dimensions and d_model divisible by n_heads required"
            )
        if dtype != torch.float64:
            raise ValueError("autoregressive Transformer requires FP64 parameters")
        factory = dict(dtype=dtype, device=device)
        dim = max(space.dims)
        decoder = _Decoder(
            len(space.dims), dim, d_model, n_heads, n_layers, dim_feedforward, factory
        )
        if phase_model is None and complex_phase:
            phase_model = _Phase(len(space.dims), dim, factory)
        super().__init__(space, decoder, phase_model, execution=execution)
        self.sample_log_reuse = type(self) is Transformer and (
            phase_model is None or type(phase_model) is _Phase
        )
        self.neighbor_cache_bytes = index(neighbor_cache_bytes)
        if self.neighbor_cache_bytes < 0:
            raise ValueError("neighbor cache bytes must be nonnegative")

    def _logits(self, tokens, **kwargs):
        decoder = self.amplitude_model
        if (
            type(self) is Transformer
            and not kwargs
            and type(decoder) is _Decoder
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and decoder.tokens.weight.dtype == torch.float64
            and 32 <= decoder.width <= 128
            and tokens.numel() >= 16384
            and not torch.is_autocast_enabled()
            and torch.autograd.forward_ad._current_level < 0
            and not torch._C._are_functorch_transforms_active()
            and precision_identity() is None
            and use_triton_transformer_norm(tokens.device, self.execution, reference=True)
            and decoder.can_fuse_projections()
        ):
            # The fused reduction and its output both stay in FP64.
            return super()._logits(tokens, project=_reference_projection)
        return super()._logits(tokens, **kwargs)

    def _spatial_readout(self, tokens, legal):
        decoder = self.amplitude_model
        if (
            not torch.is_grad_enabled()
            and tokens.is_cuda
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
            and type(decoder) is _Decoder
            and use_triton_tree_attention(tokens, self.execution, decoder.width, decoder.heads)
            and decoder.tokens.weight.dtype == torch.float64
            and not torch.is_autocast_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and precision_identity() is None
            and type(self) is Transformer
            and type(decoder.tokens) is _TokenEmbedding
            and type(decoder.position) is nn.Embedding
            and has_plain_forward(self)
            and decoder.can_fuse_projections(call_linear=True)
        ):
            return decoder.tree_readout(tokens, legal)
        hidden, _ = decoder.decode(tokens, hidden=True)
        return decoder.head[1](hidden[:, :-1]), hidden[:, -1]

    def _can_reuse_decoder(self):
        return (
            type(self) is Transformer
            and type(self.amplitude_model) is _Decoder
            and has_plain_forward(self)
            and has_plain_tree(self.amplitude_model)
        )

    def prepare_autoregressive(self, *, space, device, cache, memory_budget_bytes):
        if not self._can_reuse_decoder() or cache not in (
            "contiguous",
            "shared_prefix",
            "auto",
            "none",
        ):
            return None
        if space is not self.space or self.amplitude_model.tokens.weight.device != device:
            raise ValueError("decode session requires the model's space and device")
        return _DecodeSession(self, device, cache, memory_budget_bytes)

    def _memory_forward_workspace(self, sites):
        total = self._phase_workspace(sites)
        if type(self) is Transformer and type(self.amplitude_model) is _Decoder:
            total += self.amplitude_model.full_sequence_workspace(sites)
        return total

    def precision_regions(self):
        """Lower feed-forward expansion to FP32 while protecting attention and logits."""
        decoder = self.amplitude_model
        if (
            type(self) is not Transformer
            or self._compiled_call_impl is not None
            or type(decoder) is not _Decoder
            or not decoder.can_fuse_projections()
            or any(
                type(b) is not _Block
                or type(b.output) is not nn.Linear
                or type(b.mlp[3]) is not nn.Linear
                or b.output.bias is None
                or b.mlp[3].bias is None
                for b in decoder.blocks
            )
        ):
            return None
        expansions = {cast(_Block, block).mlp[1] for block in decoder.blocks}
        return {
            f"amplitude_model.{path}": torch.float32 if layer in expansions else False
            for path, layer in decoder.named_modules()
            if type(layer) is nn.Linear
        }

    def prepare_neighbors(self, x, *, n_neighbors):
        """Reuse center K,V up to the first changed token in compact exact rows."""
        if (
            not self.neighbor_cache_bytes
            or not len(x)
            or not n_neighbors
            or not self._can_reuse_decoder()
        ):
            return None
        decoder = self.amplitude_model
        length = x.shape[1]
        per_row = (
            8
            * length
            * (
                6 * decoder.width * len(decoder.blocks)
                + 3 * decoder.heads * length
                + 3 * decoder.hidden
                + 3 * self.bos
                + 8
            )
        )
        capacity = self.neighbor_cache_bytes // per_row - len(x)
        if capacity < 1:
            return None
        allowed = self._masks(x)
        logits, history = decoder.decode(self._tokens(x[:, :-1]))
        chosen = _normalized(logits, allowed)
        partial = chosen.gather(2, x[:, :, None]).squeeze(2).cumsum(1)
        partial = nn.functional.pad(partial, (1, 0))
        centers = self.finalize_autoregressive(x, log_probability=partial[:, -1])

        def suffix(parent, y):
            changed = x[parent] != y
            first = torch.where(changed.any(1), changed.long().argmax(1), length)
            out = partial[parent, -1]
            mask = self._masks(y)
            for k in first.unique().tolist():
                if k == length:
                    continue
                rows = (first == k).nonzero().flatten()
                orig = parent[rows]
                values = partial[orig, k] + chosen[orig, k, y[rows, k]]
                if k + 1 < length:
                    selected = tuple(
                        tuple(t[:, :, : k + 1][orig] for t in pair) for pair in history
                    )
                    logits, _ = decoder.decode(y[rows, k:-1], start=k + 1, history=selected)
                    allowed = mask[k + 1 :] if mask.ndim == 2 else mask[rows, k + 1 :]
                    tail = _normalized(logits, allowed)
                    values = values + tail.gather(-1, y[rows, k + 1 :, None]).squeeze(-1).sum(1)
                out[rows] = values
            return self.finalize_autoregressive(y, log_probability=out)

        def evaluate(parent, y):
            if len(y) <= capacity:
                return suffix(parent, y)
            return torch.cat(
                [
                    suffix(p, b)
                    for p, b in zip(parent.split(capacity), y.split(capacity), strict=True)
                ]
            )

        return PreparedNeighbors(centers, evaluate)
