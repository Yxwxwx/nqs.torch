"""Bounded, deterministic routing of row-local evaluations."""

from itertools import accumulate, pairwise
from math import isfinite

import torch
import torch.distributed as dist

from nqs_torch._precision.failure import (
    before_collective,
    coordinated,
    coordination_scope,
    optional_collective,
)
from nqs_torch.wavefunction import SpatialOrder


def _exchange(evaluate, outgoing, incoming, sent, receive, group):
    """Evaluate routed inputs and return complex128 pairs in send order."""
    with torch.profiler.record_function("vmc::task_route"):
        dist.all_to_all_single(incoming, outgoing, receive, sent, group=group)

    def values():
        result = evaluate(incoming)
        if result.shape != (len(incoming),) or result.device != incoming.device:
            raise ValueError("routing evaluator must return [B] on the input device")
        pairs = torch.view_as_real(result.to(torch.complex128).resolve_conj().resolve_neg())
        return pairs.contiguous(), pairs.new_empty((len(outgoing), 2))

    with torch.profiler.record_function("vmc::task_evaluate"):
        evaluated, returned = before_collective(values)
    with torch.profiler.record_function("vmc::task_return"):
        dist.all_to_all_single(returned, evaluated, sent, receive, group=group)
    return returned


def evaluate_shared_logs(evaluate, parallel, device):
    """Send equal spatial charges to one owner for one frozen value window."""
    if parallel.size != 2 or device.type != "cuda" or not coordinated():
        return evaluate(None)

    joined = False

    def share(codes, sites, parity, budget, run):
        nonlocal joined
        if joined or 64 * len(codes) > budget:
            return None
        # Multiplicative hashing sends both spin orders of a charge to the same rank.
        charges = SpatialOrder._charges(codes).long()
        owner = (charges * -7046029254386353131 < 0).to(torch.uint8)
        second = int(owner.sum())
        del charges
        meta = (len(codes) - second, second, budget, sites, codes.element_size(), parity)
        joined = True
        ready, records = optional_collective(lambda: True, parallel, device, metadata=meta)
        if not ready or any(row[3:] != meta[3:] for row in records):
            return None
        received = [sum(row[i] for row in records) for i in range(2)]
        # Keep at most 9/16 of the input on one worker. Charge the exchange
        # and inverse permutation alongside the destination's sort and value buffers.
        if 16 * max(received) > 9 * sum(received) or any(
            64 * (a + b) + 200 * n > limit
            for n, (a, b, limit, *_) in zip(received, records, strict=True)
        ):
            return None
        sent = list(meta[:2])
        recv = [row[parallel.rank] for row in records]

        def buffers():
            order = owner.argsort(stable=True)
            return order, codes[order], codes.new_empty(sum(recv))

        order, outgoing, incoming = before_collective(buffers)

        def local(batch):
            return run(batch, budget - 64 * len(codes) - 8 * len(batch))

        returned = _exchange(local, outgoing, incoming, sent, recv, parallel.group)
        restored = torch.empty_like(returned)
        restored[order] = returned
        return torch.view_as_complex(restored)

    try:
        return evaluate(share)
    finally:
        # A failed, empty or incompatible worker must decline its peer's offer.
        if not joined:
            optional_collective(lambda: None, parallel, device, metadata=(0,) * 6)


def _schedule(counts, costs, block_rows, capacity):
    """Assign contiguous blocks to ranks using a common stable least-cost schedule."""
    blocks = [
        (origin, start, min(start + block_rows, count))
        for origin, count in enumerate(counts)
        for start in range(0, count, block_rows)
    ]
    load = [0.0] * len(counts)
    rows = [0] * len(counts)
    destinations = []
    for block, cost in sorted(zip(blocks, costs, strict=True), key=lambda item: -item[1]):
        origin, start, stop = block
        length = stop - start
        eligible = [rank for rank, used in enumerate(rows) if used + length <= capacity]
        if not eligible:
            return None
        rank = min(eligible, key=lambda rank: (load[rank], rank != origin, rank))
        destinations.append((block, rank))
        rows[rank] += length
        load[rank] += cost
    return sorted(destinations)


@torch.no_grad()
def evaluate_exact_balanced(
    evaluate, x, costs, parallel, *, block_rows, capacity, minimum_saving=0.2
):
    """Evaluate pure exact rows remotely and return complex128 values to original owners.

    Costs estimate the work of contiguous blocks on an unchanged model and H. The
    evaluator must be configuration-local and must take no RNG or persistent state.
    Capacity bounds the number of configurations admitted to one destination.
    """
    if parallel.group is None:
        return evaluate(x)
    if block_rows < 1 or capacity < 1 or not 0 <= minimum_saving < 1:
        raise ValueError("invalid exact routing bounds")
    group = parallel.group
    rank = parallel.rank

    def validate():
        if x.ndim != 2 or x.dtype != torch.int64:
            raise ValueError("exact routing requires int64 configurations [B, L]")
        if len(costs) != (len(x) + block_rows - 1) // block_rows or any(
            not isfinite(cost) or cost < 0 for cost in costs
        ):
            raise ValueError("expected one finite nonnegative cost per center block")
        return torch.tensor(costs, dtype=torch.float64, device=x.device)

    with coordination_scope(parallel, x.device):
        local_costs = before_collective(validate)
        counts = parallel.row_counts(len(x), x.device)
        block_counts = tuple((count + block_rows - 1) // block_rows for count in counts)
        costs = parallel.gather_vector(local_costs, block_counts).tolist()
        splits = tuple(pairwise(accumulate(block_counts, initial=0)))
        old = max(sum(costs[start:stop]) for start, stop in splits)
        plan = _schedule(counts, costs, block_rows, capacity)
        if plan is None or old == 0:
            return before_collective(evaluate, x)
        cost_by_block = dict(zip((block for block, _ in plan), costs, strict=True))
        load = [0.0] * parallel.size
        for block, target in plan:
            load[target] += cost_by_block[block]
        if max(load) >= old * (1 - minimum_saving):
            return before_collective(evaluate, x)

        def prepare():
            send = [[] for _ in counts]
            receive = [0] * parallel.size
            for (origin, start, stop), target in plan:
                if origin == rank:
                    send[target].append((start, stop))
                if target == rank:
                    receive[origin] += stop - start
            ordered = [part for parts in send for part in parts]
            config = torch.cat([x[start:stop] for start, stop in ordered]) if ordered else x
            sent = [sum(stop - start for start, stop in parts) for parts in send]
            return ordered, sent, receive, config, x.new_empty((sum(receive), x.shape[1]))

        ordered, sent, receive, outgoing, incoming = before_collective(prepare)
        returned = _exchange(evaluate, outgoing, incoming, sent, receive, group)

        def restore():
            output = torch.empty_like(returned)
            offset = 0
            for start, stop in ordered:
                length = stop - start
                output[start:stop].copy_(returned[offset : offset + length])
                offset += length
            return torch.view_as_complex(output)

        return before_collective(restore)
