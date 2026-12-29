"""Plan and accumulate the sample Gram from distributed affine factors."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.distributed as dist

from nqs_torch._dispatch import large_factor_rows, use_gram_overlap
from nqs_torch._precision.failure import before_collective
from nqs_torch._wavefunction_factors import _factor_gram_kernel

from ._gram import GramLayout, _GramOverlap, select_gram_tile

_BUNDLE_LIMIT = 8


@dataclass(frozen=True)
class FactorPlan:
    layout: GramLayout
    counts: tuple[int, ...]
    components: int
    workspace: int
    tile: int
    packed: bool
    complete: bool
    panel_bytes: int
    compact: bool
    bundle_size: int
    overlap: bool
    scatter_tile: int


def _packing(widths, counts, components, layout, tile, minimum, workspace, replicate, reduce):
    """Select full replication or column exchange, reserving the peak of all live packs."""
    n, ranks = sum(counts), layout.parallel.size
    longest, rows = max(counts), n * components
    inputs = sum(i for i, _, _ in widths)
    outputs = sum(o for _, o, _ in widths)
    slots = ((ranks + 2) * longest + n) * (1 + components + inputs)
    peak = minimum + 8 * tile * n * (1 + components**2) if layout.sharded else 48 * rows**2
    if replicate and rows >= 1024 and 4 * outputs <= rows:
        full = 8 * (slots + ((ranks + 2) * longest * components + rows) * outputs)
        # The two feature products expire before Cholesky. One matrix remains for panel scratch.
        replica_peak = 32 * rows**2 if components == 1 and reduce and large_factor_rows(n) else peak
        if replica_peak + full <= workspace:
            return full, True, 8 * rows**2 + workspace - replica_peak - full
    # Sharded exchange may simultaneously own a padded gather, transpose send and receive.
    output_slots = (2 * longest * components + (rows + ranks - 1) // ranks) * outputs
    packing = 8 * (slots + output_slots)
    return (packing if peak + packing <= workspace else 0), False, 0


def _bundle_plan(layout, device, count, components, tile, free, packed, retained):
    """Budget product scratch, in-flight payloads and any retained factor columns."""
    n, parallel = sum(layout.counts), layout.parallel
    item = torch.float64.itemsize
    scratch = item * tile * n * (1 + 2 * components**2)
    free -= scratch
    if free < 0 or _BUNDLE_LIMIT <= 1:
        return 1, False, 0
    capacity = count if packed else 1 + free // max(retained, 1)
    size = min(_BUNDLE_LIMIT, capacity, count)
    if not packed:
        free -= (size - 1) * retained
    overlap = (
        size > 1
        and use_gram_overlap(device)
        and device.type == "cuda"
        and dist.get_backend(parallel.group) == "nccl"
        and free >= item * tile * n * components**2
    )
    scatter = 0
    if overlap and parallel.size >= 2 and n >= 256 and type(layout).tiles is GramLayout.tiles:
        budget = free + scratch
        candidate = select_gram_tile(
            max(layout.counts),
            n,
            parallel.size,
            components,
            budget,
            use_scatter=True,
            max_tile=tile,
        )
        needed = item * candidate * n * ((2 * (parallel.size + 1) + 1) * components**2 + 1)
        if candidate >= 64 and needed <= budget:
            scatter = candidate
    return size, overlap, scatter


def plan_factors(
    policy, parallel, metadata, widths, components, parameters, device, *, root_solve, packable
) -> FactorPlan | None:
    """Choose the same exchange path on every rank before allocating any factor."""
    counts, operand_bytes, budgets, can_pack, can_replicate, can_reduce = zip(
        *metadata, strict=True
    )
    budget = min(budgets)
    n = sum(counts)
    rows = n * components
    width_sum = sum(i + o for i, o, _ in widths)
    input_max = max(i for i, _, _ in widths)
    output_max = max(o for _, o, _ in widths)
    width, extra = divmod(output_max, parallel.size)
    factor_work = 8 * (n + max(counts) * parallel.size) * input_max + max(
        40 * count * components * width_sum + 16 * rows * (width + (rank < extra)) + operand
        for rank, (count, operand) in enumerate(zip(counts, operand_bytes, strict=True))
    )
    if not root_solve:
        factor_work += 2 * parameters * torch.float64.itemsize
    gram_layout = policy._layout(
        counts, parallel, 48 * rows**2 + factor_work, budget, device=device, components=components
    )
    tile = max(n, 1)
    min_gram = 24 * rows**2
    if gram_layout.sharded:
        # Store only owned rows, plus linear-size centering and CG workspace.
        min_gram = 8 * rows * (max(gram_layout.counts) * components + 12)
    if gram_layout.sharded or 48 * rows**2 + factor_work > budget:
        # Keep the full Gram and Cholesky, but bound the two temporary feature products.
        available = budget - min_gram - factor_work
        tile = min(
            tile,
            512,
            max(gram_layout.counts),
            available // (8 * max(n, 1) * (1 + components**2)),
        )
        if tile < 1:
            return None

    workspace = budget - factor_work
    packing, complete, panel_bytes = 0, False, 0
    if (
        parallel.size > 1
        and packable
        and input_max
        and len(widths) > 1
        and all(can_pack)
        and dist.get_backend(parallel.group) == "nccl"
    ):
        packing, complete, panel_bytes = _packing(
            widths,
            counts,
            components,
            gram_layout,
            tile,
            min_gram,
            workspace,
            root_solve and all(can_replicate),
            all(can_reduce),
        )
    size, overlap, scatter = 1, False, 0
    if gram_layout.sharded:
        retained = 8 * (n * input_max + rows * (width + bool(extra)))
        size, overlap, scatter = _bundle_plan(
            gram_layout,
            device,
            len(widths),
            components,
            tile,
            workspace - min_gram - packing,
            bool(packing),
            retained,
        )
    return FactorPlan(
        layout=gram_layout,
        counts=counts,
        components=components,
        workspace=workspace,
        tile=n if complete else tile,
        packed=bool(packing),
        complete=complete,
        panel_bytes=panel_bytes,
        compact=complete and components == 1 and 3072 <= n <= 8192 and all(can_reduce),
        bundle_size=size,
        overlap=overlap,
        scatter_tile=scatter,
    )


def _exchange_factor(factor, counts, derivative_counts, parallel):
    activations, delta, bias = factor
    width = activations.shape[1]
    with torch.profiler.record_function("vmc::factor_exchange"):
        across = (
            parallel.gather_vector(
                activations.flatten(), tuple(c * width for c in counts), prepare=before_collective
            )
            .view(sum(counts), width)
            .to(torch.float64)
            if width
            else None
        )
        columns = parallel.shard_columns(delta, derivative_counts, prepare=before_collective).to(
            torch.float64
        )
    return across, columns, bias


@torch.no_grad()
def _accumulate_factor_tile(update, product, activation, factors, first, last, components):
    """Accumulate [stripe * components, samples * components] in interleaved order."""
    stripe, samples = last - first, update.shape[1] // components
    product = product[: stripe * components]
    activation = activation[:stripe]
    for i, (across, columns, bias) in enumerate(factors):
        # The first product writes directly into the payload. Later products reuse scratch.
        target = product if i else update
        torch.mm(columns[first * components : last * components], columns.T, out=target)
        if across is None or across.shape[1] == 0:
            target.mul_(bias)
        else:
            torch.mm(across[first:last], across.T, out=activation)
            activation.add_(bias)
            target.view(stripe, components, samples, components).mul_(activation[:, None, :, None])
        if i:
            update.add_(target)
    return update


def _exchange_bundle(batch, packed, counts, derivative_counts, parallel):
    if packed is not None:
        return [(*next(packed), bias) for _, _, bias in batch]
    return [_exchange_factor(factor, counts, derivative_counts, parallel) for factor in batch]


def _bundled_gram_scatter(
    gram,
    layout,
    factors,
    packed,
    counts,
    derivative_counts,
    size,
    components,
    scatter_tile,
):
    """Assemble sharded factored Gram via double-buffered async reduce_scatter_tensor."""
    n = sum(counts)
    world = layout.parallel.size
    max_local = max(layout.counts)
    starts = tuple(accumulate(layout.counts, initial=0))
    local_n = layout.counts[layout.parallel.rank]

    def workspace_scatter():
        sends = tuple(gram.new_empty(world * scatter_tile * n * components**2) for _ in range(2))
        recvs = tuple(gram.new_empty((scatter_tile * components, n * components)) for _ in range(2))
        product = gram.new_empty((scatter_tile * components, n * components))
        activation = gram.new_empty((scatter_tile, n))
        pipeline = _GramOverlap(gram, layout.parallel)
        return sends, recvs, product, activation, pipeline

    sends, recvs, product, activation, pipeline = before_collective(workspace_scatter)
    sequence = 0
    try:
        for start in range(0, len(factors), size):
            bundle = _exchange_bundle(
                factors[start : start + size], packed, counts, derivative_counts, layout.parallel
            )
            for offset in range(0, max_local, scatter_tile):
                chunk = min(scatter_tile, max_local - offset)
                slot = sequence % 2
                send_buf = sends[slot][: world * chunk * n * components**2].view(
                    world, chunk * components, n * components
                )
                recv_buf = recvs[slot][: chunk * components, :]

                def produce_wave(bundle=bundle, off=offset, ch=chunk, out=send_buf, s=slot):
                    pipeline.acquire(s)
                    for owner in range(world):
                        own_cnt = layout.counts[owner]
                        valid = max(0, min(ch, own_cnt - off))
                        if valid > 0:
                            first = starts[owner] + off
                            _accumulate_factor_tile(
                                out[owner, : valid * components],
                                product,
                                activation,
                                bundle,
                                first,
                                first + valid,
                                components,
                            )
                        if valid < ch:
                            out[owner, valid * components : ch * components].zero_()
                    return out

                with torch.profiler.record_function("vmc::gram_tile_compute"):
                    payload = before_collective(produce_wave)
                del produce_wave
                owned = max(0, min(chunk, local_n - offset))
                pipeline.submit_scatter(
                    slot, gram, payload, recv_buf, offset * components, owned * components
                )
                sequence += 1
            before_collective(pipeline.raise_pending)
            del bundle
    finally:
        pipeline.drain()


def _bundled_gram(
    gram, layout, factors, packed, counts, derivative_counts, size, tile, components, *, overlap
):
    """Reduce fully accumulated stripes, retaining only the current factor bundle."""
    n = sum(counts)
    shape = (tile * components, n * components)

    def workspace():
        payloads = tuple(gram.new_empty(shape) for _ in range(2 if overlap else 1))
        product = gram.new_empty(shape)
        activation = gram.new_empty((tile, n))
        pipeline = _GramOverlap(gram, layout.parallel) if overlap else None
        return payloads, product, activation, pipeline

    payloads, product, activation, pipeline = before_collective(workspace)
    sequence = 0
    try:
        for start in range(0, len(factors), size):
            bundle = _exchange_bundle(
                factors[start : start + size], packed, counts, derivative_counts, layout.parallel
            )
            for owner, offset, first, last in layout.tiles(tile):
                slot = sequence % len(payloads)
                payload = payloads[slot][: (last - first) * components]

                def produce(bundle=bundle):
                    if pipeline is not None:
                        pipeline.acquire(slot)
                    return _accumulate_factor_tile(
                        payload, product, activation, bundle, first, last, components
                    )

                with torch.profiler.record_function("vmc::gram_tile_compute"):
                    update = before_collective(produce)
                del produce
                if pipeline is None:
                    layout.add(gram, update, owner, offset * components)
                else:
                    assert owner is not None
                    pipeline.submit(slot, gram, update, owner, offset * components)
                sequence += 1
            if pipeline is not None:
                before_collective(pipeline.raise_pending)
            del bundle
    finally:
        if pipeline is not None:
            pipeline.drain()


def _gather_columns(parts, counts, parallel):
    widths = [part.shape[1] for part in parts]
    total = sum(widths)
    local = before_collective(torch.cat, parts, dim=1)
    full = parallel.gather_vector(
        local.flatten(), tuple(n * total for n in counts), prepare=before_collective
    )
    return full.view(sum(counts), total).split(widths, dim=1)


def _packed_factor_views(factors, local_rows, counts, derivative_counts, parallel, replicate=False):
    """Gather sample data, then exchange all or a shard of the cotangent columns."""
    size = parallel.size
    rank = parallel.rank
    with torch.profiler.record_function("vmc::factor_exchange"):
        inputs = [local_rows, *(a for a, _, _ in factors)]
        if replicate and counts == derivative_counts:
            # Real factors have one cotangent row per sample. Exchange the whole row once.
            inputs.extend(d for _, d, _ in factors)
            data, *views = _gather_columns(inputs, counts, parallel)
            n = len(factors)
            return data, zip(views[:n], views[n:], strict=True)
        sample_data, *across = _gather_columns(inputs, counts, parallel)
        if replicate:
            columns = _gather_columns([d for _, d, _ in factors], derivative_counts, parallel)
        elif all(d.shape[1] % size == 0 for _, d, _ in factors):
            shards = tuple(d.shape[1] // size for _, d, _ in factors)
            by_rank = before_collective(
                torch.cat,
                [
                    d.reshape(len(d), size, width)
                    for (_, d, _), width in zip(factors, shards, strict=True)
                ],
                dim=2,
            )
            columns = parallel.shard_columns(
                by_rank.flatten(1), derivative_counts, prepare=before_collective
            ).split(shards, dim=1)
        else:
            # General factor widths (including o=1 complex phase heads): pack per-destination
            # column shards into one contiguous all_to_all_single exchange.
            per_factor_widths = [
                tuple(d.shape[1] // size + (r < d.shape[1] % size) for r in range(size))
                for _, d, _ in factors
            ]
            dest_widths = [sum(fw[r] for fw in per_factor_widths) for r in range(size)]
            local_d_rows = len(factors[0][1])
            total_o = sum(dest_widths)
            my_width = dest_widths[rank]
            total_d_rows = sum(derivative_counts)

            def buffers():
                send = factors[0][1].new_empty(local_d_rows * total_o, dtype=torch.float64)
                return send, send.new_empty(total_d_rows * my_width)

            send, receive = before_collective(buffers)
            col_starts = [0] * len(factors)
            buf_off = 0
            for r in range(size):
                w_r = dest_widths[r]
                span = local_d_rows * w_r
                if span:
                    dest_view = send[buf_off : buf_off + span].view(local_d_rows, w_r)
                    inner_off = 0
                    for fi, (_, d, _) in enumerate(factors):
                        fw = per_factor_widths[fi][r]
                        if fw:
                            c0 = col_starts[fi]
                            dest_view[:, inner_off : inner_off + fw].copy_(d[:, c0 : c0 + fw])
                            col_starts[fi] = c0 + fw
                            inner_off += fw
                buf_off += span
            with torch.profiler.record_function("vmc::communication"):
                dist.all_to_all_single(
                    receive,
                    send,
                    output_split_sizes=[count * my_width for count in derivative_counts],
                    input_split_sizes=[local_d_rows * w for w in dest_widths],
                    group=parallel.group,
                )
            my_shards = tuple(fw[rank] for fw in per_factor_widths)
            columns = receive.view(total_d_rows, my_width).split(my_shards, dim=1)
    return sample_data, zip(across, columns, strict=True)


def _add_replicated_products(gram, views, tile, components, add_factor):
    """Accumulate all resident factors under one failure boundary, before the next collective."""
    n = len(gram) // components
    blocks = gram.view(n, components, n, components).permute(1, 3, 0, 2)
    for across, columns, bias in views:
        if add_factor is not None and add_factor(gram, across, columns, bias):
            continue
        for first in range(0, n, tile):
            last = min(first + tile, n)
            update = (columns[first * components : last * components] @ columns.T).view(
                last - first, components, n, components
            )
            update = update.permute(1, 3, 0, 2)
            if across is None or not across.shape[1]:
                blocks[:, :, first:last].add_(update, alpha=bias)
            else:
                activation = (across[first:last] @ across.T).add_(bias)
                blocks[:, :, first:last].addcmul_(activation, update)
                del activation
            del update


def _factor_product(across, columns, bias, first, last, components):
    """Form one owned stripe without retaining the previous exchanged column storage."""
    update = columns[first * components : last * components] @ columns.T
    if across is None or not across.shape[1]:
        return update.mul_(bias)
    activation = across[first:last] @ across.T
    activation.add_(bias)
    update.view(last - first, components, len(across), components).mul_(
        activation[:, None, :, None]
    )
    return update


def build_factor_gram(plan: FactorPlan, factors, local_rows):
    """Exchange compressed columns and stream each factor bundle into its owned rows."""
    gram_layout, counts, components = plan.layout, plan.counts, plan.components
    parallel, tile = gram_layout.parallel, plan.tile
    n = sum(counts)
    derivative_counts = tuple(count * components for count in counts)
    local_n, _ = gram_layout.shape
    gram = before_collective(
        torch.zeros,
        (local_n * components, n * components),
        dtype=torch.float64,
        device=local_rows.device,
    )
    if plan.packed:
        sample_data, packed = _packed_factor_views(
            factors, local_rows, counts, derivative_counts, parallel, plan.complete
        )
    else:
        packed = None
        sample_data = parallel.gather_vector(
            local_rows.flatten(),
            tuple(count * local_rows.shape[1] for count in counts),
            prepare=before_collective,
        ).view(n, local_rows.shape[1])
    if plan.bundle_size > 1:
        if plan.scatter_tile > 0:
            _bundled_gram_scatter(
                gram,
                gram_layout,
                factors,
                packed,
                counts,
                derivative_counts,
                plan.bundle_size,
                components,
                plan.scatter_tile,
            )
        else:
            _bundled_gram(
                gram,
                gram_layout,
                factors,
                packed,
                counts,
                derivative_counts,
                plan.bundle_size,
                tile,
                components,
                overlap=plan.overlap,
            )
        return gram, sample_data

    add_factor = (
        _factor_gram_kernel(n, gram.device, parallel, panel_bytes=plan.panel_bytes)
        if plan.complete and components == 1 and tile == n
        else None
    )
    if packed is not None and not gram_layout.sharded:
        views = ((*next(packed), bias) for _, _, bias in factors)
        before_collective(_add_replicated_products, gram, views, tile, components, add_factor)
    else:
        for activations, delta, bias_count in factors:
            # Replicate narrow activations and sum wide cotangent products once.
            if packed is not None:
                across, columns = next(packed)
            else:
                across, columns, _ = _exchange_factor(
                    (activations, delta, bias_count), counts, derivative_counts, parallel
                )
            if gram_layout.sharded:
                for owner, offset, first, last in gram_layout.tiles(tile):
                    update = before_collective(
                        _factor_product, across, columns, bias_count, first, last, components
                    )
                    gram_layout.add(gram, update, owner, offset * components)
                    del update
            else:
                before_collective(
                    _add_replicated_products,
                    gram,
                    ((across, columns, bias_count),),
                    tile,
                    components,
                    None,
                )
            across = columns = None

    return gram, sample_data
