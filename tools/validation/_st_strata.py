"""Frozen full-support importance proposals and exact-core IID statistics."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from nqs_torch.sampler import MeasureBatch


@dataclass(frozen=True)
class CoreBatch(MeasureBatch):
    """The first core_size centers have unit quadrature mass, not a sampling density."""

    core_size: int = 0

    def quadrature_weights(self):
        """Unit deterministic masses and inverse-probability IID tail weights."""
        q = self.proposal_log_prob
        if q is None or not 0 <= self.core_size <= len(q):
            raise ValueError("missing proposal or invalid deterministic size")
        weights = torch.ones_like(q)
        m = len(q) - self.core_size
        if m:
            weights[self.core_size :] = (-q[self.core_size :]).exp() / m
        return weights


class FrozenCore:
    """Reuse deterministic rows for one immutable operator and neural bank.

    The caller supplies their precomputed [Psi, H Psi] on the ordered core,
    plus a callback evaluating the identical bank on new weighted tail rows.
    Build a new instance on any change to the operator or feature functions.
    """

    def __init__(self, rows, values, evaluate):
        if values.ndim != 3 or values.shape[:2] != (2, len(rows)) or not len(rows):
            raise ValueError("expected both channels on every deterministic row")
        self.rows = rows.detach().clone()
        self.values = values.detach().clone()
        self.evaluate = evaluate

    def __call__(self, batch: CoreBatch):
        n = batch.core_size
        x = batch.configurations
        if n != len(self.rows) or not torch.equal(x[:n], self.rows):
            raise ValueError("deterministic rows or ordering changed")
        if n == len(x):
            return self.values.clone()
        tail = self._replay(x[n:], batch.quadrature_weights()[n:])
        return torch.cat((self.values, tail), 1)

    def _replay(self, rows, weights):
        data = self.evaluate(rows, weights)
        if (
            data.shape != (2, len(rows), self.values.shape[-1])
            or data.dtype != self.values.dtype
            or data.device != self.values.device
        ):
            raise ValueError("incompatible replay channels")
        return data

    def extend(self, batch: CoreBatch, index):
        """Replay a frozen bank on a larger core and a freshly drawn tail.

        The old core can be interleaved with new rows in sector rank order.
        Only its unit-weight measurements can survive a change of proposal.
        """
        x, n = batch.configurations, batch.core_size
        if not len(self.rows) <= n <= len(x):
            raise ValueError("expected an enlarged deterministic core")
        ranks = index.rank(x[:n])
        if (ranks[1:] <= ranks[:-1]).any():
            raise ValueError("expected unique deterministic rows in rank order")
        at = torch.searchsorted(ranks, index.rank(self.rows))
        if (at >= n).any() or not torch.equal(x[at], self.rows) or len(at.unique()) != len(at):
            raise ValueError("the new core must contain the old rows exactly once")
        fresh = torch.ones(len(x), dtype=torch.bool, device=x.device)
        fresh[at] = False
        data = self.values.new_empty((2, len(x), self.values.shape[-1]))
        data[:, at] = self.values
        if len(x) > len(at):
            data[:, fresh] = self._replay(x[fresh], batch.quadrature_weights()[fresh])
        return data, at


class CoreGuide:
    """Uniform complement by compressed sector ranks, even for a one-row tail."""

    def __init__(self, space, x):
        space.index.require_int64()
        space.check(x)
        self.space = space
        self.ranks = space.index.rank(x).sort().values
        if not len(x) or len(self.ranks.unique()) != len(x):
            raise ValueError("nonempty unique core required")
        self.tail = space.index.dimension - len(x)
        self.offsets = self.ranks - torch.arange(len(x), device=x.device)

    def fingerprint(self):
        return "core:" + hashlib.sha256(self.ranks.cpu().numpy().tobytes()).hexdigest()

    def draw(self, n, generator):
        size = len(self.ranks)
        m = n - size
        if m < 0 or (self.tail and (m < 32 or m % 16)):
            raise ValueError("reserve 16 equal random blocks in addition to the core")
        ids = self.ranks.to(generator.device)
        if not self.tail:
            m = 0
        if m:
            r = torch.randint(self.tail, (m,), generator=generator, device=generator.device)
            tail = r + torch.searchsorted(self.offsets.to(r.device), r, right=True)
            ids = torch.cat((ids, tail))
        x = self.space.index.unrank(ids)
        # LinearRows uses a common 1/n and exp(-log_measure). The relative
        # factor m on deterministic centers recovers core + tail / m.
        q = torch.zeros(len(ids), device=ids.device, dtype=torch.float64)
        if m:
            q[size:] = -math.log(self.tail)
        measure = q.clone()
        measure[:size] = -math.log(max(m, 1))
        return CoreBatch(
            x, measure, proposal_log_prob=q, guide_identity=self.fingerprint(), core_size=size
        )


def delete_blocks(tail_blocks, core):
    """Tail blocks contain contributions divided by the full random sample size."""
    count = tail_blocks.shape[-2]
    if count < 2:
        raise ValueError("at least two blocks required")
    total = tail_blocks.sum(-2, keepdims=True)
    return np.concatenate(
        (total, (total - tail_blocks) * (count / (count - 1))), axis=-2
    ) + np.expand_dims(core, -2)


def stratified_health(data, minimum):
    d = data.diagnostics
    k = getattr(data.batch, "core_size", 0)
    if not k:
        return (
            not d["near_pole"]
            and min(d["physical_ess"], d["action_ess"]) >= minimum
            and max(d["physical_max_share"], d["action_max_share"]) < 0.5
        )
    ok = not d["near_pole"]
    d.update(core_size=k, random_draws=len(data.f) - k, exact_core_only=len(data.f) == k)
    for name, x in (("physical", data.f), ("action", data.a)):
        weights = x.abs().square()
        mass = float(weights.sum())
        tail = weights[k:]
        value = float(tail.sum())
        d[name + "_tail_fraction"] = value / mass if mass else None
        if len(tail):
            p = tail / value if value else tail
            ess = float(1 / p.square().sum()) if value else 0.0
            peak = float(p.max())
            d[name + "_tail_ess"] = ess
            d[name + "_tail_max"] = peak
            ok = ok and ess >= minimum and peak < 0.5
    return ok


class ShellGuide:
    """Small CPU C1 control. Uniform singles/doubles from a frozen weighted table."""

    def __init__(self, space, x, weight, alpha, beta):
        bits, ne, ms = space.fermion_layout
        n = len(space.dims)
        if bits != 2 or ms is None:
            raise ValueError("spin-resolved occupations required")
        up, down = (ne + ms) // 2, (ne - ms) // 2
        if space.index.dimension != math.comb(n, up) * math.comb(n, down):
            raise ValueError("additional restrictions make this shell irregular")
        space.check(x)
        if (
            not 0 < alpha <= 1
            or not 0 <= beta <= 1 - alpha
            or weight.shape != (len(x),)
            or not torch.isfinite(weight).all()
            or (weight < 0).any()
            or not weight.sum() > 0
        ):
            raise ValueError("invalid mixture")
        self.space = space
        self.x = x.clone()
        self.mass = weight.double() / weight.double().sum()
        self.alpha, self.beta = alpha, beta
        # Each class is indexed by a mixed radix of occupied / empty combinations.
        self.classes = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
        self.lengths = [
            math.comb(up, i) * math.comb(n - up, i) * math.comb(down, j) * math.comb(n - down, j)
            for i, j in self.classes
        ]
        self.degree = sum(self.lengths)
        if not self.degree:
            raise ValueError("empty shell")

    def fingerprint(self):
        h = hashlib.sha256(repr((self.alpha, self.beta, self.degree)).encode())
        for x in (self.x, self.mass):
            h.update(x.numpy().tobytes())
        return "shell:" + h.hexdigest()

    def log_probability(self, x):
        self.space.check(x)
        uniq, inv = x.unique(dim=0, return_inverse=True)
        out = self.mass.new_full((len(uniq),), self.alpha / self.space.index.dimension)
        for block, prob in zip(self.x.split(128), self.mass.split(128), strict=True):
            for start in range(0, len(uniq), 256):
                z = uniq[start : start + 256, None, :] ^ block[None, :, :]
                dist = ((z & 1) + (z >> 1)).sum(-1)
                marginal = (dist == 0).double() * self.beta + (
                    (dist == 2) | (dist == 4)
                ).double() * ((1 - self.alpha - self.beta) / self.degree)
                out[start : start + len(z)] += marginal @ prob
        return out[inv].log()

    def sample(self, n, *, generator):
        if generator.device.type != "cpu":
            raise ValueError("shell control is CPU-only")
        choice = torch.rand(n, generator=generator, dtype=torch.float64)
        ids = torch.multinomial(self.mass, n, replacement=True, generator=generator)
        x = self.x[ids]
        broad = choice < self.alpha
        x[broad] = self.space.index.unrank(
            torch.randint(self.space.index.dimension, (int(broad.sum()),), generator=generator)
        )
        mask = choice >= self.alpha + self.beta
        ranks = torch.randint(self.degree, (int(mask.sum()),), generator=generator)
        x[mask] = self.decode(x[mask], ranks)
        return x, self.log_probability(x)

    def decode(self, source, ranks):
        if ((ranks < 0) | (ranks >= self.degree)).any() or len(source) != len(ranks):
            raise ValueError("invalid shell rank")
        result = source.clone()
        lower = 0
        for pair, width in zip(self.classes, self.lengths, strict=True):
            ids = torch.where((ranks >= lower) & (ranks < lower + width))[0]
            code = ranks[ids] - lower
            lower += width
            if not len(ids):
                continue
            for bit, order in zip((1, 2), pair, strict=True):
                if not order:
                    continue
                for occupied in (True, False):
                    slots = torch.where(((source[ids] & bit) > 0) == occupied)[1].reshape(
                        len(ids), -1
                    )
                    table = (
                        torch.arange(slots.shape[1])[:, None]
                        if order == 1
                        else torch.triu_indices(slots.shape[1], slots.shape[1], 1).T
                    )
                    take = slots.gather(1, table[code % len(table)])
                    code = code // len(table)
                    result[ids[:, None], take] ^= bit
        return result


class TableCoreGuide(CoreGuide):
    """Mix a frozen sparse law and uniform sampling on the complement only."""

    def __init__(self, space, core, table_ranks, mass, *, uniform):
        super().__init__(space, core)
        if (
            not self.tail
            or not 0 < uniform < 1
            or table_ranks.ndim != 1
            or mass.shape != table_ranks.shape
            or mass.device != self.ranks.device
            or table_ranks.device != self.ranks.device
        ):
            raise ValueError("expected a nonempty complement and a normalized mixture")
        if not torch.isfinite(mass).all() or (mass < 0).any() or table_ranks.dtype != torch.long:
            raise ValueError("invalid frozen masses")
        unique, inv = table_ranks.unique(sorted=True, return_inverse=True)
        if (unique < 0).any() or (unique >= space.index.dimension).any():
            raise ValueError("table rank outside the physical sector")
        values = torch.zeros_like(unique, dtype=torch.float64).index_add_(0, inv, mass.double())
        keep = ~torch.isin(unique, self.ranks) & (values > 0)
        if not keep.any():
            raise ValueError("no table mass outside the core")
        self.ids = unique[keep]
        total = values[keep].sum()
        if not torch.isfinite(total):
            raise ValueError("nonfinite table normalization")
        self.mass = values[keep] / total
        self.cdf = self.mass.cumsum(0)
        self.cdf[-1] = 1
        self.uniform = uniform
        h = hashlib.sha256(repr((super().fingerprint(), uniform)).encode())
        for t in (self.ids, self.mass):
            h.update(t.cpu().numpy().tobytes())
        self._id = "table_core:" + h.hexdigest()

    @torch.no_grad()
    def with_leverage(self, pilot, features, *, chunk=8192):
        """Cover all linear combinations of a frozen bank on this sparse table.

        Whiten the pilot on unit-weight core rows. For any readout with
        unit core norm, its squared amplitude at a table row is bounded
        by the squared norm of that whitened row. Mix the normalized
        bounds equally with the old table and retain the full-support
        uniform component. The returned total L gives the per-draw bound
        2 L / ((1-uniform) m) on the table for m exterior draws, not on
        unseen rows or H actions. Draw fresh tails after changing guides.
        """
        from _st_block import whiten

        if chunk < 1 or pilot.ndim != 2 or len(pilot) != len(self.ranks):
            raise ValueError("expected one frozen feature row per deterministic configuration")
        z, _ = whiten(pilot)

        def evaluate(ids):
            x = self.space.index.unrank(ids.to(pilot.device))
            value = features(x)
            if (
                value.shape != (len(x), len(z))
                or value.dtype != z.dtype
                or value.device != z.device
            ):
                raise ValueError("inconsistent frozen neural columns")
            return value

        for ids, expected in zip(self.ranks.split(chunk), pilot.split(chunk), strict=True):
            if not torch.allclose(evaluate(ids), expected, rtol=1.0e-7, atol=1.0e-9):
                raise ValueError("pilot must replay in deterministic rank order")
        score = torch.cat(
            [(evaluate(ids) @ z).abs().square().sum(1) for ids in self.ids.split(chunk)]
        )
        total = score.sum()
        if not torch.isfinite(total) or total <= 0:
            raise ArithmeticError("no finite exterior leverage on the table")
        updated = TableCoreGuide(
            self.space,
            self.space.index.unrank(self.ranks),
            self.ids,
            0.5 * (self.mass + (score / total).to(self.mass.device)),
            uniform=self.uniform,
        )
        return updated, total

    @torch.no_grad()
    def with_exterior(self, h, rows, amplitudes, *, limit, max_bytes, tile=128):
        """Refresh the sparse proposal using a frozen neural pilot on core rows.

        The pilot may cover a subset of the deterministic stratum. Scatter
        H† times its orthonormal columns to every physical ket and remove the
        entire core before ranking. Keep the uniform mixture unchanged and
        mix three parts exterior mass with one part existing sparse law.
        Truncation affects only the proposal. Draw fresh tails after a change.

        max_bytes bounds the retained stencil. The pull also needs a
        ket-by-rank buffer. Return None if the stencil cannot be retained.
        """
        from _st_block import whiten
        from _st_response import FrozenRows

        if (
            limit < 1
            or rows.ndim != 2
            or not len(rows)
            or amplitudes.ndim != 2
            or amplitudes.device != rows.device
            or len(rows) != len(amplitudes)
            or h.space.charges != self.space.charges
            or h.space.axes != self.space.axes
            or h.space.target != self.space.target
        ):
            raise ValueError("expected one neural pilot per core row and a positive table limit")
        rank = self.space.index.rank(rows)
        core = self.ranks.to(rows.device)
        if rank.unique().numel() != len(rows) or not torch.isin(rank, core).all():
            raise ValueError("pilot rows must be distinct members of the deterministic core")
        q = amplitudes @ whiten(amplitudes, truncate=True)[0]
        # Spin inversion would merge the cotangents of distinct physical kets.
        cache = FrozenRows.prepare(
            h, rows, q.real.new_ones(len(rows)), tile=tile, max_bytes=max_bytes
        )
        if cache is None:
            return None
        action = cache.pull(torch.stack((torch.zeros_like(q), -q)))
        mass = action.abs().square().sum(1)
        del action
        excluded = (self.space.index.unrank(core) * cache.strides).sum(1)
        pos = torch.searchsorted(cache.keys, excluded).clamp_max(len(cache.keys) - 1)
        mass[pos[cache.keys[pos] == excluded]] = 0
        total = mass.sum()
        if not torch.isfinite(total) or total <= 0:
            raise ArithmeticError("no finite nonzero exterior mass")
        scores, order = mass.topk(min(limit, len(mass)))
        valid = scores > 0
        scores = scores[valid]
        keys = cache.keys[order[valid]]
        ids = torch.cat([self.space.index.rank(cache._decode(k)) for k in keys.split(65536)])
        kept = scores.sum()
        updated = TableCoreGuide(
            self.space,
            self.space.index.unrank(self.ranks),
            torch.cat((self.ids, ids.to(self.ids.device))),
            torch.cat((self.mass, (3 * scores / kept).to(self.mass.device))),
            uniform=self.uniform,
        )
        return updated, kept / total

    def fingerprint(self):
        return self._id

    def draw(self, n, generator):
        size = len(self.ranks)
        m = n - size
        if m < 32 or m % 16 or generator.device != self.ranks.device:
            raise ValueError("expected aligned random tail and generator")
        return self.draw_iid(n, generator)

    def draw_iid(self, n, generator):
        """Unblocked quadrature for independent whole-pool replicates."""
        size = len(self.ranks)
        m = n - size
        if m < 1 or generator.device != self.ranks.device:
            raise ValueError("expected a positive random tail and aligned generator")
        z = torch.rand((2, m), device=generator.device, dtype=torch.float64, generator=generator)
        i = torch.randint(self.tail, (m,), device=z.device, generator=generator)
        broad = i + torch.searchsorted(self.offsets, i, right=True)
        tail = torch.where(
            z[0] < self.uniform, broad, self.ids[torch.searchsorted(self.cdf, z[1], right=True)]
        )
        pos = torch.searchsorted(self.ids, tail).clamp_max(len(self.ids) - 1)
        p = self.uniform / self.tail + (1 - self.uniform) * self.mass[pos] * (self.ids[pos] == tail)
        q = p.new_zeros(n)
        q[size:] = p.log()
        measure = q.clone()
        measure[:size] = -math.log(m)
        return CoreBatch(
            self.space.index.unrank(torch.cat([self.ranks, tail])),
            measure,
            proposal_log_prob=q,
            guide_identity=self._id,
            core_size=size,
        )
