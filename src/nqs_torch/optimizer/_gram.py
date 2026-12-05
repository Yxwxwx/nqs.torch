"""Sample-space Gram ownership and solves for realified MinSR systems."""

from dataclasses import dataclass
from itertools import accumulate, pairwise

import torch
import torch.distributed as dist

from .._backend import nvidia_arch
from .._precision.failure import NumericalSolverError, before_collective
from ..distributed import SampleParallel
from .solver import conjugate_gradient, positive_definite, relative_residual


def _reuse_cg_workspace(matrix, sharded, group):
    return (
        sharded
        and matrix.dtype == torch.float64
        and nvidia_arch(matrix.device) in ((7, 0), (8, 9))
        and group is not None
        and dist.get_backend(group) == "nccl"
    )


def _reused_matvec(matrix, counts, parallel, sharded):
    """Reuse one padded all-gather input and its output for a single CG solve."""
    rows = len(matrix)
    width = max(counts) if sharded else rows
    padded = matrix.new_zeros(width)
    local = padded[:rows]
    if not sharded:
        return lambda vector: torch.mv(matrix, vector, out=local)
    gathered = matrix.new_empty(len(counts) * width)
    sources = [part[:count] for part, count in zip(gathered.split(width), counts, strict=True)]
    ragged = not all(count == width for count in counts)
    result = matrix.new_empty(sum(counts)) if ragged else gathered
    copies = tuple(zip(result.split(counts), sources, strict=True)) if ragged else ()
    group = parallel.group
    assert group is not None
    nccl = dist.get_backend(group) == "nccl"
    outputs = list(gathered.split(width))
    gather_tensor = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor

    def apply(vector):
        with torch.profiler.record_function("vmc::cg_local_matvec"):
            before_collective(torch.mv, matrix, vector, out=local)
        with torch.profiler.record_function("vmc::cg_gather"):
            if nccl:
                gather_tensor(gathered, padded, group=group)
            else:
                dist.all_gather(outputs, padded, group=group)
            for target, source in copies:
                target.copy_(source)
        return result

    return apply


def _add_owner_rows(matrix, update, offset):
    with torch.profiler.record_function("vmc::owner_accumulate"):
        matrix[offset : offset + len(update)].add_(update)


class _GramOverlap:
    """Two borrowed payload slots on the caller stream and one owner-write stream."""

    def __init__(self, gram, parallel):
        self.parallel = parallel
        self.compute = torch.cuda.current_stream(gram.device)
        self.comm = torch.cuda.Stream(device=gram.device)
        self.ready = (torch.cuda.Event(), torch.cuda.Event())
        self.consumed = (torch.cuda.Event(), torch.cuda.Event())
        self.work: list[dist.Work | None] = [None, None]
        self.pending_error = None
        self.comm.wait_stream(self.compute)
        gram.record_stream(self.comm)

    def acquire(self, slot):
        self.raise_pending()
        if self.work[slot] is not None:
            self.compute.wait_event(self.consumed[slot])

    def submit(self, slot, gram, payload, owner, offset):
        group = self.parallel.group
        assert group is not None
        self.ready[slot].record(self.compute)
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(self.ready[slot])
            payload.record_stream(self.comm)
            root = dist.get_global_rank(group, owner)
            with torch.profiler.record_function("vmc::gram_payload"):
                work = dist.reduce(payload, dst=root, group=group, async_op=True)
                assert work is not None
                self.work[slot] = work
                work.wait()
            if self.parallel.rank == owner:
                try:
                    _add_owner_rows(gram, payload, offset)
                except (MemoryError, torch.OutOfMemoryError, ValueError) as error:
                    self.pending_error = error
            # This includes the NCCL input dependency on ranks that don't own the output.
            self.consumed[slot].record(self.comm)

    def raise_pending(self):
        if self.pending_error is not None:
            raise self.pending_error

    def drain(self):
        self.compute.wait_stream(self.comm)
        # Work.wait has already enqueued each dependency on self.comm.
        self.comm.synchronize()
        self.work[:] = (None, None)


@dataclass(frozen=True)
class GramLayout:
    """Rank-ordered sample/derivative rows, with no padding in the matrix."""

    counts: tuple[int, ...]
    parallel: SampleParallel
    sharded: bool

    @property
    def shape(self):
        n = sum(self.counts)
        return (self.counts[self.parallel.rank] if self.sharded else n, n)

    @property
    def offset(self):
        return sum(self.counts[: self.parallel.rank]) if self.sharded else 0

    def tiles(self, tile):
        counts = self.counts if self.sharded else (sum(self.counts),)
        for rank, (start, stop) in enumerate(pairwise(accumulate(counts, initial=0))):
            for lo in range(start, stop, tile):
                yield rank if self.sharded else None, lo - start, lo, min(lo + tile, stop)

    def add(self, matrix, update, owner, offset):
        if owner is not None:
            group = self.parallel.group
            assert group is not None
            root = dist.get_global_rank(group, owner)
            with torch.profiler.record_function("vmc::gram_payload"):
                dist.reduce(update, dst=root, group=group)
        if owner is None or owner == self.parallel.rank:
            _add_owner_rows(matrix, update, offset)

    def solve(self, matrix, rhs, shift, method, *, tolerance, max_steps, accept_residual):
        """Apply the diagonal shift once and solve without gathering Gram rows."""
        offset = self.offset
        diagonal = matrix[:, offset : offset + len(matrix)].diagonal().add_(shift)
        with torch.profiler.record_function("vmc::sample_space_solve"):
            if method == "cholesky":
                direction = before_collective(positive_definite, matrix, rhs)
                dual = relative_residual(matrix.mv, direction, rhs)
                if not dual <= tolerance:
                    raise NumericalSolverError(f"MinSR Cholesky dual residual {dual:.3e}")
                return direction, 1, dual

            def apply(vector):
                with torch.profiler.record_function("vmc::cg_local_matvec"):
                    local = before_collective(torch.mv, matrix, vector)
                if self.sharded:
                    with torch.profiler.record_function("vmc::cg_gather"):
                        return self.parallel.gather_vector(local, self.counts)
                return local

            inverse = before_collective(torch.reciprocal, diagonal)
            if self.sharded:
                inverse = self.parallel.gather_vector(inverse, self.counts)
            reuse = _reuse_cg_workspace(matrix, self.sharded, self.parallel.group)
            if reuse:
                apply = before_collective(
                    _reused_matvec, matrix, self.counts, self.parallel, self.sharded
                )
            result = conjugate_gradient(
                apply,
                rhs,
                tolerance=tolerance,
                max_steps=max_steps,
                precondition=lambda residual: residual * inverse,
                accept_residual=accept_residual,
                reuse_workspace=reuse,
            )
            return result.direction, result.iterations, result.residual
