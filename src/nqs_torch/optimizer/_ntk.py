"""Sample-space MinSR from row-wise factored log derivatives."""

from itertools import accumulate

import torch
import torch.distributed as dist

from nqs_torch._dispatch import (
    large_factor_rows,
    use_gram_overlap,
    use_gram_reductions,
    use_replicated_factors,
    use_root_gram,
    use_sharded_ntk,
    use_triton_gram_center,
)
from nqs_torch._precision.failure import (
    NumericalSolverError,
    before_collective,
    optional_collective,
)
from nqs_torch._wavefunction_factors import _factor_adjoint, _factor_gram_kernel, _parameter_layout
from nqs_torch.gradient._log_derivatives import flatten
from nqs_torch.memory import _inference_workspace

from ._gram import GramLayout, _GramOverlap, select_gram_tile
from ._gram_solve import solve_repeated_gram
from ._qgt import diagonal_shift, relative_shift
from .solver import SolveResult, positive_definite, relative_residual


def _factor_bundle_limit(device):
    # Bundle all eligible NNBF factors into one Gram reduction wave within memory budget.
    return 8


def _factor_overlap_enabled(device):
    return use_gram_overlap(device)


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
            batch = factors[start : start + size]
            if packed is None:
                bundle = [
                    _exchange_factor(factor, counts, derivative_counts, layout.parallel)
                    for factor in batch
                ]
            else:
                bundle = [(*next(packed), bias) for _, _, bias in batch]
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
            batch = factors[start : start + size]
            if packed is None:
                bundle = [
                    _exchange_factor(factor, counts, derivative_counts, layout.parallel)
                    for factor in batch
                ]
            else:
                bundle = [(*next(packed), bias) for _, _, bias in batch]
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


def _factor_project(blocks, vector):
    """Apply the realified Jacobian without recomputing a model forward."""
    projected = blocks[0][1].new_zeros(blocks[0][1].shape[:2])
    for activations, delta, weight, biases in blocks:
        if weight is None:
            tangent = vector.new_zeros((len(delta), delta.shape[-1]))
        else:
            matrix = vector[weight].view(delta.shape[-1], activations.shape[-1])
            tangent = activations @ matrix.T
        for bias in biases:
            tangent.add_(vector[bias])
        projected.add_((delta * tangent[:, None, :]).sum(dim=-1))
    return projected


def _center_gram(gram, weights, components):
    n = len(weights)
    blocks = gram.view(n, components, n, components).permute(1, 3, 0, 2)
    projection = blocks @ weights
    mean = projection @ weights
    root_w = weights.sqrt()
    if use_triton_gram_center(gram, weights, components):
        from nqs_torch._kernels.triton.linalg.gram import center_gram_

        center_gram_(gram, projection, mean, root_w)
    else:
        blocks.sub_(projection[..., :, None]).sub_(projection.transpose(0, 1)[..., None, :])
        blocks.add_(mean[..., None, None])
        blocks.mul_(root_w[:, None]).mul_(root_w[None, :])


def _sample_coefficients(
    gram, weights, rhs, shift, components, parallel, *, replica=None, compact=False
):
    """Center the global Gram, then solve on the ranks that own it."""

    def solve():
        _center_gram(gram, weights, components)
        gram.diagonal().add_(shift)
        with torch.profiler.record_function("vmc::sample_space_solve"):
            return positive_definite(gram, rhs)

    if replica is not None:
        before_collective(_center_gram, gram, weights, components)
        if compact and replica.solver != "refine32":
            with torch.profiler.record_function("vmc::repeated_gram"):
                result, _ = optional_collective(
                    solve_repeated_gram, parallel, gram.device, gram, rhs, shift, replica.tolerance
                )
            if result is not None:
                return result, 1
        return replica._solve_replicated(gram, rhs, shift, parallel)
    group = parallel.group
    if not use_root_gram(gram, group):
        parallel.sum_(gram)
        return before_collective(solve), 1

    root = dist.get_global_rank(group, 0)
    with torch.profiler.record_function("vmc::communication"):
        dist.reduce(gram, dst=root, group=group)
    # Broadcast the failure flag with the coefficients so peers cannot wait on a failed solve.
    packet = rhs.new_empty(len(rhs) + 1)
    error = None
    if parallel.rank == 0:
        try:
            packet[:-1].copy_(solve())
            packet[-1] = 0
        except RuntimeError as exc:
            error = exc
            packet.zero_()
            packet[-1] = 1 if isinstance(exc, NumericalSolverError) else 2
    with torch.profiler.record_function("vmc::communication"):
        dist.broadcast(packet, src=root, group=group)
    status = packet[-1].item()
    if status == 1:
        raise NumericalSolverError("MinSR Gram factorization failed on group rank zero") from error
    if status == 2:
        raise RuntimeError("MinSR Gram factorization failed on group rank zero") from error
    return packet[:-1], 1


def factor_metadata(x, budget, operand_bytes):
    """Agree on the exchange path and smallest workspace in the existing handshake."""
    return (
        len(x),
        operand_bytes,
        budget,
        use_sharded_ntk(x.device),
        use_replicated_factors(x.device),
        use_gram_reductions(x.device),
    )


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


def factored_minsr(
    derivatives,
    layout,
    metadata,
    estimate,
    gradient,
    shift,
    parallel,
    *,
    policy,
    target=None,
    euclidean=False,
):
    """Solve on global samples while communicating factor columns instead of Jacobian rows.

    Factors (A,D) encode weight derivatives D[b] ⊗ A[b]. Their Gram is the
    elementwise product of two feature Grams. Bias and base-orbital blocks add
    D Dᵀ once per associated parameter vector.
    """
    shift = diagonal_shift(shift)
    widths, components = layout.widths, layout.components
    parameter_layout = (
        _parameter_layout(derivatives.model.parameters(), layout.parameters, widths)
        if derivatives.parameters[0].dtype == torch.float64
        else None
    )
    if gradient is None and parameter_layout is None:
        return None
    x = estimate.samples.configurations
    counts, operand_bytes, budgets, can_pack, can_replicate, can_reduce = zip(
        *metadata, strict=True
    )
    budget = min(budgets)
    n = sum(counts)
    rows = n * components
    derivative_counts = tuple(count * components for count in counts)
    width_sum = sum(i + o for i, o, _ in widths)
    input_max = max(i for i, _, _ in widths)
    output_max = max(o for _, o, _ in widths)
    width, extra = divmod(output_max, parallel.size)
    factor_work = 8 * (n + max(counts) * parallel.size) * input_max + max(
        40 * count * components * width_sum + 16 * rows * (width + (rank < extra)) + operand
        for rank, (count, operand) in enumerate(zip(counts, operand_bytes, strict=True))
    )
    root_solve = policy._replicated_cholesky and policy.damping_mode == "absolute"
    if not root_solve:
        factor_work += 2 * derivatives.n_parameters * torch.float64.itemsize
    gram_layout = policy._layout(
        counts, parallel, 48 * rows**2 + factor_work, budget, device=x.device, components=components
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
    # Gram storage is not live yet. Reserve the affine buffers before lending scratch.
    with (
        torch.profiler.record_function("vmc::log_derivative_factors"),
        _inference_workspace(budget - factor_work),
    ):
        factors, _ = optional_collective(
            derivatives.factors,
            parallel,
            x.device,
            layout,
            retain_products=parameter_layout is None,
        )
    if factors is None:
        return None

    root_mass = estimate.weights.sqrt()[:, None]
    if target is None:
        centered = 2 * estimate.centered_values
        energy = (
            torch.view_as_real(centered.to(torch.complex128))
            if components == 2
            else centered.real[:, None]
        )
        rhs = root_mass * energy
        force_cotangent = estimate.weights[:, None] * energy
    elif euclidean:
        residual = target.to(torch.complex128 if target.is_complex() else torch.float64)
        root_w = estimate.weights.sqrt()
        # Project out the constant-mode component <sqrt(w), r> without dividing by sqrt(w).
        alpha = parallel.sum_((root_w * residual).sum())
        r_perp = residual - root_w * alpha
        rhs = (
            torch.view_as_real(r_perp.to(torch.complex128))
            if components == 2
            else r_perp.real[:, None]
        )
        force_cotangent = root_mass * rhs
    else:
        target = target.to(torch.complex128 if target.is_complex() else torch.float64)
        mean_target = parallel.sum_((estimate.weights * target).sum())
        centered = target - mean_target
        energy = (
            torch.view_as_real(centered.to(torch.complex128))
            if components == 2
            else centered.real[:, None]
        )
        rhs = root_mass * energy
        force_cotangent = estimate.weights[:, None] * energy
    local_rows = before_collective(torch.cat, (estimate.weights[:, None], rhs), dim=1)
    with torch.profiler.record_function("vmc::kernel_gram"):
        local_n, _ = gram_layout.shape
        gram = before_collective(
            torch.zeros, (local_n * components, rows), dtype=torch.float64, device=x.device
        )
        blocks = gram.view(local_n, components, n, components).permute(1, 3, 0, 2)
        packed = None
        packed_bytes = 0
        sample_data = None
        complete = False
        panel_bytes = 0
        if (
            parallel.size > 1
            and parameter_layout is not None
            and sum(i for i, _, _ in widths) > 0
            and len(widths) > 1
            and all(can_pack)
            and dist.get_backend(parallel.group) == "nccl"
        ):
            # Both input packs, padded gathers, transpose send and receive may coexist.
            longest = max(counts)
            rows_per_rank = (rows + parallel.size - 1) // parallel.size
            input_slots = ((parallel.size + 2) * longest + n) * (
                local_rows.shape[1] + sum(i for i, _, _ in widths)
            )
            outputs = sum(o for _, o, _ in widths)
            output_slots = (2 * longest * components + rows_per_rank) * outputs
            packing = 8 * (input_slots + output_slots)
            peak_gram = (
                min_gram + 8 * tile * n * (1 + components**2)
                if gram_layout.sharded
                else 48 * rows**2
            )
            # The full gather holds the local pack, rank padding, receive buffer
            # and the unpadded copy. Retain the cheaper sharded fallback.
            full_slots = ((parallel.size + 2) * longest * components + rows) * outputs
            full_bytes = 8 * (input_slots + full_slots)
            # The two feature products expire before Cholesky. A fourth matrix
            # covers panel scratch alongside the Gram and both products.
            replica_peak = peak_gram
            if components == 1 and all(can_reduce) and large_factor_rows(n):
                replica_peak = 32 * rows**2
            if (
                root_solve
                and all(can_replicate)
                and rows >= 1024
                and 4 * outputs <= rows
                and replica_peak + factor_work + full_bytes <= budget
            ):
                sample_data, packed = _packed_factor_views(
                    factors, local_rows, counts, derivative_counts, parallel, True
                )
                complete = True
                tile = n
                panel_bytes = 8 * rows**2 + budget - replica_peak - factor_work - full_bytes
            elif peak_gram + factor_work + packing <= budget:
                sample_data, packed = _packed_factor_views(
                    factors, local_rows, counts, derivative_counts, parallel
                )
                packed_bytes = packing
        if packed is None:
            sample_data = parallel.gather_vector(
                local_rows.flatten(),
                tuple(count * local_rows.shape[1] for count in counts),
                prepare=before_collective,
            ).view(n, local_rows.shape[1])
        bundle_size = 1
        overlap = False
        scatter_budget = 0
        if gram_layout.sharded and (limit := _factor_bundle_limit(x.device)) > 1:
            item = torch.float64.itemsize
            # Baseline already budgets one factor and two tile products. Fusing adds
            # an independent delta product while retaining the accumulated payload.
            free = (
                budget
                - min_gram
                - factor_work
                - packed_bytes
                - item * tile * n * (1 + 2 * components**2)
            )
            if free >= 0:
                retained = item * (n * input_max + rows * (width + bool(extra)))
                capacity = len(factors) if packed is not None else 1 + free // max(retained, 1)
                bundle_size = min(limit, capacity, len(factors))
                resident = 0 if packed is not None else (bundle_size - 1) * retained
                overlap = (
                    _factor_overlap_enabled(x.device)
                    and x.device.type == "cuda"
                    and dist.get_backend(parallel.group) == "nccl"
                    and free - resident >= item * tile * n * components**2
                )
                if overlap:
                    scatter_budget = free - resident + item * tile * n * (1 + 2 * components**2)
        if bundle_size > 1:
            scatter_tile = 0
            if (
                overlap
                and parallel.size >= 2
                and n >= 256
                and type(gram_layout).tiles is GramLayout.tiles
                and scatter_budget > 0
            ):
                cand = select_gram_tile(
                    max(gram_layout.counts),
                    n,
                    parallel.size,
                    components,
                    scatter_budget,
                    use_scatter=True,
                    max_tile=tile,
                )
                needed = (
                    torch.float64.itemsize
                    * cand
                    * n
                    * ((2 * (parallel.size + 1) + 1) * (components**2) + 1)
                )
                if cand >= 64 and needed <= scatter_budget:
                    scatter_tile = cand
            if scatter_tile > 0:
                _bundled_gram_scatter(
                    gram,
                    gram_layout,
                    factors,
                    packed,
                    counts,
                    derivative_counts,
                    bundle_size,
                    components,
                    scatter_tile,
                )
            else:
                _bundled_gram(
                    gram,
                    gram_layout,
                    factors,
                    packed,
                    counts,
                    derivative_counts,
                    bundle_size,
                    tile,
                    components,
                    overlap=overlap,
                )
        add_factor = (
            _factor_gram_kernel(n, x.device, parallel, panel_bytes=panel_bytes)
            if complete and components == 1 and tile == n
            else None
        )
        if packed is not None and not gram_layout.sharded:
            views = ((*next(packed), bias) for _, _, bias in factors)
            before_collective(_add_replicated_products, gram, views, tile, components, add_factor)
            del views
        elif bundle_size == 1:
            for activations, delta, bias_count in factors:
                width = activations.shape[1]
                # Replicate narrow activations and sum wide cotangent products once.
                if packed is not None:
                    across, columns = next(packed)
                else:
                    across, columns, _ = _exchange_factor(
                        (activations, delta, bias_count), counts, derivative_counts, parallel
                    )
                if gram_layout.sharded:
                    for owner, offset, first, last in gram_layout.tiles(tile):

                        def product(columns: torch.Tensor = columns):
                            gathered = across
                            update = columns[first * components : last * components] @ columns.T
                            if not width:
                                return update.mul_(bias_count)
                            assert gathered is not None
                            activation_gram = gathered[first:last] @ gathered.T
                            activation_gram.add_(bias_count)
                            update.view(last - first, components, n, components).mul_(
                                activation_gram[:, None, :, None]
                            )
                            return update

                        update = before_collective(product)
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
        del packed
    assert sample_data is not None
    weights = sample_data[:, 0].contiguous()
    epsilon = sample_data[:, 1:].flatten().contiguous()
    mass = None
    if parameter_layout is None:

        def adjoint(local):
            target = torch.view_as_complex(local.contiguous()) if components == 2 else local[:, 0]
            return parallel.sum_(flatten(before_collective(derivatives.adjoint, target)))

        def metric(vector):
            projection = before_collective(derivatives.jvp, vector)
            if components == 1:
                projection = projection.real
            mean = parallel.sum_((estimate.weights * projection).sum())
            centered = estimate.weights * (projection - mean)
            return (
                parallel.sum_(flatten(before_collective(derivatives.adjoint, centered)))
                + shift * vector
            )

    else:
        layout = [
            (activations, delta.reshape(len(x), components, delta.shape[-1]), weight, biases)
            for (activations, delta, _), (weight, biases) in zip(
                factors, parameter_layout, strict=True
            )
        ]
        n_parameters = derivatives.n_parameters

        def adjoint(local):
            return parallel.sum_(before_collective(_factor_adjoint, layout, local, n_parameters))

        mass = estimate.weights[:, None]

        def metric(vector):
            projection = before_collective(_factor_project, layout, vector)
            mean = parallel.sum_((mass * projection).sum(dim=0))
            target = mass * (projection - mean)
            return (
                parallel.sum_(before_collective(_factor_adjoint, layout, target, n_parameters))
                + shift * vector
            )

    def energy_force():
        if gradient is not None:
            return flatten(gradient)
        assert mass is not None
        with torch.profiler.record_function("vmc::force_from_factors"):
            return adjoint(force_cotangent)

    offset = sum(counts[: parallel.rank])

    def lift(coef):
        coef = coef.view(n, components) * weights.sqrt()[:, None]
        coef.sub_(weights[:, None] * coef.sum(0))
        return adjoint(coef[offset : offset + len(x)])

    if root_solve:
        compact = complete and components == 1 and 3072 <= n <= 8192 and all(can_reduce)
        coef, iterations = _sample_coefficients(
            gram,
            weights,
            epsilon,
            shift,
            components,
            parallel,
            replica=policy if complete else None,
            compact=compact,
        )
        dual = None
        force = None
    else:
        force = energy_force()
        if not gram_layout.sharded:
            parallel.sum_(gram)
        # The projection against w has only n*q*q elements. Exchange it in
        # sample order, retaining all amplitude/phase cross components.
        projection = before_collective(torch.matmul, blocks, weights)
        all_projection = (
            parallel.gather_vector(
                projection.permute(2, 0, 1).flatten(),
                tuple(c * components**2 for c in gram_layout.counts),
            )
            .view(n, components, components)
            .permute(1, 2, 0)
            if gram_layout.sharded
            else projection
        )
        samples_first = gram_layout.offset
        blocks.sub_(projection[..., :, None])
        blocks.sub_(all_projection.transpose(0, 1)[..., None, :])
        blocks.add_((all_projection @ weights)[..., None, None])
        root_w = weights.sqrt()
        blocks.mul_(root_w[samples_first : samples_first + local_n, None]).mul_(root_w[None, :])
        derivative_layout = GramLayout(
            tuple(c * components for c in gram_layout.counts), parallel, gram_layout.sharded
        )
        if policy.damping_mode == "relative":
            trace = gram.diagonal(offset=derivative_layout.offset).sum()
            if derivative_layout.sharded:
                parallel.sum_(trace)
            shift = relative_shift(shift, trace, n)
        coef, iterations, dual = policy._solve_gram(
            derivative_layout, gram, epsilon, shift, lift, force
        )
    del blocks, gram
    solution = lift(coef)
    if force is None:
        force = energy_force()
    residual = relative_residual(metric, solution, force)
    if not residual <= 1e-6:
        raise NumericalSolverError(
            f"factored MinSR failed the primal residual check ({residual:.3e})"
        )
    policy._check_primal(residual)
    result = SolveResult(solution, residual, iterations, dual)
    return (result, force) if gradient is None else result
