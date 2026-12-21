"""Optional physical center proposals for paired molecular transport."""

from dataclasses import dataclass, field
from hashlib import sha256
from math import comb

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import StratifiedMeasure
from nqs_torch.sampler._edge_panel import EdgePanel

from ._ipi_path import _occupation, _partners


def _frame(values):
    u, s, _ = torch.linalg.svd(values, full_matrices=False)
    if len(s) != values.shape[1] or s[-1] <= s[0] * 1e-10:
        raise ArithmeticError("parent frame rank loss")
    return u


def _extend(core, groups, ms, limit, cap):
    seen = set(map(tuple, _occupation(core).tolist()))
    rows = core.tolist()
    skipped = added = 0
    for group in groups:
        group = tuple(group)
        if added >= limit:
            break
        if group in seen:
            continue
        seen.add(group)
        n = group.count(1)
        if comb(n, (n - ms) // 2) > cap - len(rows):
            skipped += 1
            continue
        rows.extend(_partners(group, ms))
        added += 1
    return torch.tensor(rows, dtype=torch.long, device=core.device), skipped


@dataclass(frozen=True)
class CenterPanels(StratifiedMeasure):
    """Paired arms share the same independent, fixed anchor-edge validation law."""

    audit: EdgePanel = field(repr=False)
    initial: tuple
    groups: int | None
    cap: int = 256
    refresh: int = 8
    cache: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def create(cls, support, base, groups, device):
        audit = EdgePanel.build(
            support.path.final, support.core.to(device), support.coefficients.to(device), base.core
        )
        return cls(
            base.dimension,
            base.core,
            base.layers,
            base.n_samples,
            audit,
            tuple(k for k, _ in support.first[:128]),
            groups,
        )

    def checkpoint_metadata(self):
        result = super().checkpoint_metadata()
        result.update(
            eta=self.audit.eta,
            scheme="paired_edge_v2",
            groups=self.groups,
            cap=self.cap,
            refresh=self.refresh,
            initial_sha256=sha256(repr(self.initial).encode()).hexdigest(),
        )
        return result

    def draw(self, space, seed, *, device: str | torch.device = "cpu", parallel=SampleParallel()):
        return self.audit.draw(space, self.n_samples, seed, device=device, parallel=parallel)

    @torch.no_grad()
    def draw_fit(self, path, model, segment, seed, device, parallel):
        if self.groups is None:
            return super().draw(path.space, seed, device=device, parallel=parallel), dict(
                proposal="stratified"
            )
        table, info = before_collective(self._table, path, model, segment, device)
        ids, weights, mult = table.global_indices(self.n_samples, seed, parallel)
        previous = segment.get("recent", ids[:0])
        segment["recent"] = torch.cat((previous.cpu(), ids))[-self.n_samples * self.refresh :].to(
            device
        )
        batch = table.partition(path.space, ids, weights, mult, device=device, parallel=parallel)
        info.update(merged=len(ids), max_multiplicity=int(mult.max()))
        return batch, info

    def _table(self, path, model, segment, device):
        epoch = segment["hits"] // self.refresh
        fresh = segment.get("parent_epoch") != epoch
        if fresh:
            core = path.space.index.unrank(torch.tensor(self.core, dtype=torch.long, device=device))
            candidates = list(self.initial)
            recent = segment.get("recent")
            if recent is not None and self.groups:
                # Re-evaluate the visited support at the current frozen parameters.
                x = path.space.index.unrank(recent.to(device).unique())
                q = _frame(model.amplitude(x))
                ids = path.space.index.rank(x).cpu()
                score = q.abs().square().sum(1).cpu() + self.audit.probability(ids)
                candidates = (
                    _occupation(x[score.argsort(descending=True).to(device)]).tolist() + candidates
                )
            parents, skipped = _extend(core, candidates, path.ms, self.groups, self.cap)
            q = _frame(model.amplitude(parents))
            segment.update(
                parent_epoch=epoch, parents=parents, parent_frame=q, parent_skipped=skipped
            )
        parents = segment["parents"].to(device)
        q = segment["parent_frame"].to(device)
        key = sha256(parents.cpu().numpy().tobytes() + q.cpu().numpy().tobytes()).hexdigest()
        rebuilt = self.cache.get("key") != key or fresh
        if rebuilt:
            self.cache.clear()
            table = EdgePanel.build(path.final, parents, q, self.core, eta=self.audit.eta)
            self.cache.update(key=key, table=table)
        table = self.cache["table"]
        return table, dict(
            proposal="edge",
            epoch=epoch,
            rebuilt=rebuilt,
            parents=len(parents),
            skipped=segment["parent_skipped"],
            parent_sha=key,
            table_edges=table.edges if rebuilt else 0,
            children=len(table.keys),
            uniform_fallback=not len(table.keys),
            draws=self.n_samples,
        )
