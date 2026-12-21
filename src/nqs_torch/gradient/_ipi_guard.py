"""Physical motion on unique visited kets in the globally fitted horizontal gauge."""

from __future__ import annotations

from math import sqrt

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.local_energy._api import _unique_state_rows

from ._amplitude import parameter_jacobian_rows
from ._ipi import real_rows


def _gather(x, parallel):
    counts = parallel.row_counts(len(x), x.device)
    width = x.shape[1:].numel()
    return parallel.gather_vector(x.flatten(), [n * width for n in counts]).view(
        sum(counts), *x.shape[1:]
    )


class KetSource:
    """Keep the one-hop row set and optionally reuse its streamed affine derivatives."""

    def __init__(self, rows, dims, seed):
        self.rows = rows
        self.dims = dims
        self.seed = seed
        self.states = []
        self.cached = []
        self.cache_limit = None

    def capture(self, block, j, cols, d):
        if self.rows.cache is block and self.rows.parallel.size == 1:
            self.cached.append((j, cols, d))

    def select(self, limit):
        rows = self.rows
        parallel = rows.parallel
        centers = _gather(rows.x, parallel)
        local = torch.cat(self.states) if self.states else rows.x
        keys = _gather(local, parallel)
        if parallel.size == 1 and len(self.states) == 1:
            unique = keys
            idx = rows.cache.centers
        else:
            unique, inverse = _unique_state_rows(
                torch.cat((centers, keys)), self.dims, rows.execution
            )
            idx = inverse[: len(centers)].unique()
        n = len(unique)
        weights = rows.scale.new_ones(n)
        selected = None
        outside = n - len(idx)
        if limit is not None and limit < outside:
            mask = torch.ones(n, dtype=torch.bool, device=keys.device)
            mask[idx] = False
            pool = torch.where(mask)[0]
            # Draw only from actually visited outside rows. The RNG is local.
            order = torch.randperm(outside, generator=torch.Generator().manual_seed(self.seed))[
                :limit
            ]
            selected = torch.cat((idx, pool[order.to(pool.device)]))
            weights = weights[selected]
            weights[len(idx) :] = sqrt(outside / limit)
            unique = unique[selected]
        start, count = parallel.partition(len(unique))
        shard = slice(start, start + count)
        return (
            unique[shard],
            weights[shard],
            selected,
            dict(unique_kets=n, guard_kets=len(unique), center_kets=len(idx)),
        )

    def build(self, z, c, limit, budget):
        x, w, sel, stats = self.select(limit)
        if self.cache_limit is not None:
            if limit != self.cache_limit:
                self.cached.clear()
            else:
                sel = None
        return before_collective(GuardDesign, self, x, w, sel, z, c, stats, budget)


class GuardDesign:
    """Apply J and J* in blocks, retaining cross-head and shared parameter terms."""

    def __init__(self, source, x, w, sel, z, c, stats, budget):
        rows = source.rows
        self.parallel = rows.parallel
        self.z, self.c = z, c
        self.stats = stats
        self.x, self.weights = x, w
        self.p, self.m = len(c), len(z)
        self.budget = budget
        self.pieces = []
        self.rows = rows
        self.q = z.new_empty((len(x), len(z)))
        for i in range(0, len(x), rows.chunk):
            sl = slice(i, i + rows.chunk)
            self.q[sl] = rows._values(rows.layout.model, x[sl]).to(z.dtype) @ z
        size = sum(d.numel() * d.element_size() for _, _, d in source.cached)
        if budget is not None and size > budget:
            raise MemoryError("guard derivative cache exceeds solver workspace")
        if source.cached:
            self.pieces = [(j, cols, d if sel is None else d[sel]) for j, cols, d in source.cached]
        if self.budget is not None:
            self.budget -= size
        self.stats.update(
            guard_reused=bool(self.pieces),
            guard_cache_bytes=size,
            guard_calls=0,
            guard_extra_rows=0,
        )

    def _blocks(self, x, indices=None):
        if self.pieces:
            for j, cols, d in self.pieces:
                yield j, cols, d if indices is None else d[indices]
            return
        rows = self.rows
        self.stats["guard_extra_rows"] += len(x)
        stream = getattr(
            getattr(rows.layout.model, "module", rows.layout.model),
            "amplitude_jacobian_blocks",
            None,
        )
        if stream is not None:
            yield from stream(x, rows.scale, rows.layout, rows.chunk)
        else:
            jac = parameter_jacobian_rows(
                lambda a: rows._values(rows.layout.model, a),
                x,
                rows.layout,
                chunk_size=rows.chunk,
                functional_eval=rows._values,
            )
            for j, d in enumerate(jac.reshape(len(x), self.m, self.p).unbind(1)):
                yield j, slice(None), d.to(self.z.dtype)

    def _dense(self, idx):
        # Only materialize small guards or the leading preconditioning rows.
        x = self.x[idx]
        jac = self.z.new_zeros((len(x), self.m, self.p))
        if len(x):
            for j, cols, d in self._blocks(x, idx):
                jac[:, j, cols] = d
            jac = (jac.movedim(-1, 0) @ self.z - self.q[idx] @ self.c).movedim(0, -1)
        return real_rows(jac * self.weights[idx, None, None])

    def direct(self):
        count = self.stats["guard_kets"] * self.m * (2 if self.z.is_complex() else 1)
        need = 8 * (5 * count * self.p + 3 * count * count)
        if count > 2048 or need > min(2 << 30, self.budget if self.budget is not None else 2 << 30):
            return None
        idx = torch.arange(len(self.x), device=self.x.device)
        return _gather(before_collective(self._dense, idx), self.parallel)

    def column_tiles(self, tile):
        """Yield horizontal guard columns including all shared-parameter contributions."""
        for i in range(0, self.p, tile):
            end = min(self.p, i + tile)
            jac = self.z.new_zeros((len(self.x), self.m, end - i))
            for j, cols, d in self.pieces:
                lo, hi = max(i, cols.start), min(end, cols.stop)
                if lo < hi:
                    jac[:, j, lo - i : hi - i] = d[:, lo - cols.start : hi - cols.start]
            horizontal = (jac.movedim(-1, 0) @ self.z - self.q @ self.c[i:end]).movedim(0, -1)
            yield slice(i, end), real_rows(horizontal * self.weights[:, None, None])

    def projected_tiles(self):
        """Keep the small guard Gram on device when the whole design cannot fit."""
        n = self.stats["guard_kets"] * self.m * (2 if self.z.is_complex() else 1)
        if not self.pieces or self.parallel.size != 1 or not n:
            return None
        # Limit by the remaining workspace after subtracting the cached rows.
        # For large low-rank designs CG can stagnate even when the dual fits.
        cap = min(4 << 30, self.budget if self.budget is not None else 1 << 30)
        tile = min(4096, (cap - 64 * n * n) // (96 * n))
        if tile < 64:
            return None
        return lambda: self.column_tiles(tile)

    def leading(self):
        # Select a low-rank preconditioner only. The CG operator still sees all rows.
        width = self.m * (2 if self.z.is_complex() else 1)
        capacity = min(2048, (self.budget if self.budget is not None else 2 << 30) // (48 * self.p))
        n = min(len(self.x), capacity // (width * self.parallel.size))

        def select():
            if not n:
                return self.z.real.new_empty((0, self.p))
            score = self.q.abs().square().sum(1)
            for _, _, d in self._blocks(self.x):
                score.add_(torch.linalg.vector_norm(d, dim=1).square())
            return self._dense((score * self.weights.square()).topk(n).indices)

        return _gather(before_collective(select), self.parallel)

    def _apply(self, d):
        # Columns of d are simultaneous real right hand sides.
        out = torch.zeros_like(d)
        z, c = self.z, self.c
        k = d.shape[1]
        gauge = (d.T.to(z.dtype) @ c.flatten(1)).view(k, self.m, self.m)
        vertical = torch.zeros_like(gauge)
        tile = len(self.x) if self.pieces else min(1024, self.rows.chunk)
        for i in range(0, len(self.x), max(tile, 1)):
            sl = slice(i, i + tile)
            x, q = self.x[sl], self.q[sl]
            parts = list(self._blocks(x))
            push = z.new_zeros((k, len(x), self.m))
            for j, cols, b in parts:
                push[:, :, j].add_((b @ d[cols].to(b.dtype)).T)
            h = (push @ z - q @ gauge) * self.weights[sl, None].square()
            vertical.add_(q.mH @ h)
            pull = h @ z.mH
            for j, cols, b in parts:
                out[cols].add_((b.mH @ pull[:, :, j].T.to(b.dtype)).real)
        return out - (c.flatten(1).conj() @ vertical.flatten(1).T).real

    def normal(self, d):
        self.stats["guard_calls"] += 1
        return self.parallel.sum_(before_collective(self._apply, d))
