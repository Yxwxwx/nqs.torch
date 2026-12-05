"""Bounded, deterministic routing of exact center evaluations."""

from itertools import accumulate, pairwise
from math import isfinite

import torch
import torch.distributed as dist

from nqs_torch._precision.failure import before_collective, coordination_scope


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
        with torch.profiler.record_function("vmc::task_route"):
            dist.all_to_all_single(incoming, outgoing, receive, sent, group=group)

        def values():
            result = evaluate(incoming)
            if result.shape != (len(incoming),) or result.device != x.device:
                raise ValueError("exact routing evaluator must return [B] on the input device")
            return torch.view_as_real(result.to(torch.complex128).resolve_conj().contiguous())

        with torch.profiler.record_function("vmc::task_evaluate"):
            evaluated = before_collective(values)
        returned = before_collective(evaluated.new_empty, (len(x), 2))
        with torch.profiler.record_function("vmc::task_return"):
            dist.all_to_all_single(returned, evaluated, sent, receive, group=group)

        def restore():
            output = torch.empty_like(returned)
            offset = 0
            for start, stop in ordered:
                length = stop - start
                output[start:stop].copy_(returned[offset : offset + length])
                offset += length
            return torch.view_as_complex(output)

        return before_collective(restore)
