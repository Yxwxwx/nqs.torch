"""Finite edge marginals with an implicit uniform complement."""

from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.distributed import SampleParallel

from ._multistate import MeasureBatch


@dataclass
class EdgePanel:
    """Deterministic sector ranks plus IID external draws with replacement."""

    dimension: int
    core: torch.Tensor
    keys: torch.Tensor
    mass: torch.Tensor
    eta: float
    edges: int

    @classmethod
    @torch.no_grad()
    def build(cls, h, parents, q, core, *, eta=0.05, chunk=16):
        index = h.space.index
        core = torch.as_tensor(core, dtype=torch.long, device="cpu").sort().values
        if (
            not 0 < eta <= 1
            or not 0 < len(core) < index.dimension
            or core[0] < 0
            or core[-1] >= index.dimension
            or core.diff().eq(0).any()
        ):
            raise ValueError("invalid deterministic ranks or exploration probability")
        if (
            q.ndim != 2
            or len(q) != len(parents)
            or not q.isfinite().all()
            or len(parents.unique(dim=0)) != len(parents)
        ):
            raise ValueError("expected distinct parents and finite block amplitudes")
        strength = q.abs().double().square().sum(1)
        children = []
        weights = []
        edges = 0
        for i, x in enumerate(parents.split(chunk)):
            if not len(x):
                continue
            diag, offsets, dst, v = h.connections(x)
            b = torch.arange(len(x), device=x.device)
            ids = torch.cat([b, b.repeat_interleave(offsets.diff(), output_size=len(dst))])
            # Coalesce before squaring, including any diagonal contribution.
            ranks = index.rank(torch.cat([x, dst]))
            if index.dimension > 2**63 // len(x):
                raise OverflowError("edge parent key exceeds int64 range")
            pairs, inv = torch.unique(ranks * len(x) + ids, return_inverse=True)
            values = torch.cat([diag, v])
            sums = values.new_zeros(len(pairs)).index_add_(0, inv, values)
            children.append(pairs // len(x))
            weights.append(sums.abs().double().square() * strength[i * chunk + pairs % len(x)])
            edges += len(v)
        if not children:
            return cls(index.dimension, core, core[:0], torch.empty(0, dtype=torch.float64), eta, 0)
        keys, inv = torch.unique(torch.cat(children), return_inverse=True)
        mass = strength.new_zeros(len(keys)).index_add_(0, inv, torch.cat(weights))
        if not mass.isfinite().all():
            raise ArithmeticError("nonfinite edge marginal")
        mask = (mass > 0) & ~torch.isin(keys, core.to(keys.device))
        keys, mass = keys[mask].cpu(), mass[mask].cpu()
        if len(mass):
            mass /= mass.sum()
        return cls(index.dimension, core, keys, mass, eta, edges)

    def probability(self, ids):
        eta = self.eta if len(self.mass) else 1.0
        p = torch.full(ids.shape, eta / (self.dimension - len(self.core)), dtype=torch.float64)
        if len(self.keys):
            pos = torch.searchsorted(self.keys, ids).clamp_max(len(self.keys) - 1)
            p += torch.where(self.keys[pos] == ids, (1 - eta) * self.mass[pos], 0.0)
        return p.masked_fill_(torch.isin(ids, self.core), 0.0)

    def indices(self, n_samples, seed):
        n = n_samples - len(self.core)
        if n <= 0:
            raise ValueError("external draws required")
        rng = torch.Generator().manual_seed(seed)
        outside = torch.randint(self.dimension - len(self.core), (n,), generator=rng)
        ids = outside + torch.searchsorted(
            self.core - torch.arange(len(self.core)), outside, right=True
        )
        if len(self.mass):
            use = torch.rand(n, generator=rng, dtype=torch.float64) >= self.eta
            if use.any():
                ids[use] = self.keys[
                    torch.multinomial(self.mass, int(use.sum()), replacement=True, generator=rng)
                ]
        ids, counts = ids.unique(return_counts=True)
        w = counts / (n * self.probability(ids))
        return (
            torch.cat([self.core, ids]),
            torch.cat([torch.ones_like(self.core, dtype=torch.float64), w]),
            torch.cat([torch.ones_like(self.core), counts]),
        )

    def draw(
        self,
        space,
        n_samples,
        seed,
        *,
        device: str | torch.device = "cpu",
        parallel=SampleParallel(),
    ):
        if space.index.dimension != self.dimension:
            raise ValueError("sector mismatch")
        ids, weights, counts = self.global_indices(n_samples, seed, parallel)
        return self.partition(space, ids, weights, counts, device=device, parallel=parallel)

    def global_indices(self, n_samples, seed, parallel):
        """Partition one realized sample, even when rank-local reductions round differently."""

        def select():
            return self.indices(n_samples, seed) if parallel.rank == 0 else None

        sample = parallel.broadcast_object(before_collective(select))
        if sample is None:
            raise RuntimeError("Missing edge sample from rank zero")
        return sample

    def partition(self, space, ids, weights, counts, *, device, parallel):
        start, size = parallel.partition(len(ids))
        sl = slice(start, start + size)
        # Multiplicity is included exactly once in log_measure, including for PhysicalPanel.
        return MeasureBatch(
            space.index.unrank(ids[sl].to(device)),
            -weights[sl].to(device).log(),
            guide_identity="edge_iid",
            n_draws_local=int(counts[sl].sum()),
            n_draws_global=int(counts.sum()),
        )
