"""Finite population quadrature for shared physical rows, including amplitude nodes."""

from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from operator import index
from random import Random

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.distributed import SampleParallel

from ._multistate import MeasureBatch


def _subset(size, count, rng):
    """Floyd sampling uses O(count) memory even for a large implicit complement."""
    selected = set()
    for last in range(size - count, size):
        i = rng.randrange(last + 1)
        selected.add(last if i in selected else i)
    return sorted(selected)


@dataclass(frozen=True)
class StratifiedMeasure:
    """One global sample without replacement, partitioned after drawing.

    The deterministic core and each stratum use sector indices. Layers are
    disjoint in priority order. Remaining indices form an implicit uniform tail.
    We store log inclusion probabilities in MeasureBatch, hence a physical sum
    divides by each probability exactly once.
    """

    dimension: int
    core: tuple[int, ...]
    layers: tuple[tuple[tuple[int, ...], int], ...]
    n_samples: int
    mode = "stratified"

    def __post_init__(self):
        size = index(self.dimension)
        if not self.core or not len(self.core) <= index(self.n_samples) < size:
            raise ValueError("a stochastic panel requires a core and fewer rows than the sector")
        used = set(map(index, self.core))
        if len(used) != len(self.core):
            raise ValueError("duplicate core row")
        strata = []
        free = self.n_samples - len(used)
        for rows, quota in self.layers:
            if index(quota) < 0:
                raise ValueError("negative stratum quota")
            members = tuple(sorted(set(map(index, rows)) - used))
            if members and (members[0] < 0 or members[-1] >= size):
                raise ValueError("invalid sector index")
            if len(members) < 2 or not quota:
                continue
            count = min(quota, 2 * len(members) // 3)
            strata.append((members, count))
            used.update(members)
            free -= count
        if min(used) < 0 or max(used) >= size:
            raise ValueError("invalid sector index")
        tail = size - len(used)
        if free < int(tail > 0):
            raise ValueError("panel would omit a nonempty stratum")
        object.__setattr__(self, "core", tuple(sorted(self.core)))
        object.__setattr__(self, "layers", tuple(strata))

    @property
    def allocation(self):
        groups = [(len(self.core), len(self.core)), *((len(x), n) for x, n in self.layers)]
        tail = self.dimension - sum(d for d, _ in groups)
        return (*groups, (tail, min(tail, self.n_samples - sum(n for _, n in groups))))

    def checkpoint_metadata(self):
        return {
            "mode": self.mode,
            "allocation": self.allocation,
            "sha256": sha256(repr(self).encode()).hexdigest(),
        }

    def indices(self, seed):
        rng = Random(index(seed))
        ids = list(self.core)
        weights = [1.0] * len(ids)
        used = ids.copy()
        for group, n in self.layers:
            ids.extend(group[i] for i in _subset(len(group), n, rng))
            weights.extend([len(group) / n] * n)
            used.extend(group)
        size, n = self.allocation[-1]
        if n:
            gaps = [x - i for i, x in enumerate(sorted(used))]
            ids.extend(i + bisect_right(gaps, i) for i in _subset(size, n, rng))
            weights.extend([size / n] * n)
        return ids, weights

    def draw(self, space, seed, *, device: str | torch.device = "cpu", parallel=SampleParallel()):
        """Replay a global panel from one stream key, unpacking only the local slice."""
        if space.index.dimension != self.dimension:
            raise ValueError("wrong physical sector dimension")
        ids, weights = self.indices(seed)
        start, count = parallel.partition(len(ids))
        sl = slice(start, start + count)
        ranks = torch.tensor(ids[sl], device=device, dtype=torch.int64)
        x = space.index.unrank(ranks)
        w = torch.tensor(weights[sl], device=device, dtype=torch.float64)
        return MeasureBatch(
            x, -w.log(), guide_identity=self.mode, n_draws_local=count, n_draws_global=len(ids)
        )

    def sample_measure(
        self, space, target_components, *, n_samples, generator, state, parallel, chunk_size
    ):
        device = generator.device

        def key():
            if n_samples != parallel.partition(self.n_samples)[1]:
                raise ValueError("inconsistent global panel size")
            return int(
                torch.empty((), device=device, dtype=torch.int64).random_(generator=generator)
            )

        with coordination_scope(parallel, device):
            seed = parallel.broadcast_object(before_collective(key))
            batch = before_collective(self.draw, space, seed, device=device, parallel=parallel)
        return batch, None
