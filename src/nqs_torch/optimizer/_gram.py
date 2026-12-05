"""Sample-space Gram ownership and solves for realified MinSR systems."""

from dataclasses import dataclass
from itertools import accumulate, pairwise

import torch
import torch.distributed as dist

from .._precision.failure import NumericalSolverError, before_collective
from ..distributed import SampleParallel
from .solver import conjugate_gradient, positive_definite, relative_residual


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
            with torch.profiler.record_function("vmc::communication"):
                dist.reduce(update, dst=root, group=group)
        if owner is None or owner == self.parallel.rank:
            matrix[offset : offset + len(update)].add_(update)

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
                local = before_collective(torch.mv, matrix, vector)
                return self.parallel.gather_vector(local, self.counts) if self.sharded else local

            inverse = before_collective(torch.reciprocal, diagonal)
            if self.sharded:
                inverse = self.parallel.gather_vector(inverse, self.counts)
            result = conjugate_gradient(
                apply,
                rhs,
                tolerance=tolerance,
                max_steps=max_steps,
                precondition=lambda residual: residual * inverse,
                accept_residual=accept_residual,
            )
            return result.direction, result.iterations, result.residual
