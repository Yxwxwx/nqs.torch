"""Validation-only physical quadrature for a frozen Block ST training step."""

import hashlib
from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.estimator._shifted import _physical_layout, _validate_batch
from nqs_torch.gradient._block_rows import BlockRows
from nqs_torch.gradient._grassmann import whiten
from nqs_torch.models.multistate import _ColumnStateView
from nqs_torch.objective._block_shifted import _measure, _support_size, _trace
from nqs_torch.sampler import MeasureBatch


def inclusion(scores, budget):
    """Water-fill positive scores, with certainty units removed before rescaling."""
    if scores.ndim != 1 or not 0 < budget <= len(scores):
        raise ValueError("invalid inclusion budget")
    if scores.dtype != torch.float64 or not ((scores > 0) & scores.isfinite()).all():
        raise ValueError("positive finite FP64 scores required")
    if budget == len(scores):
        return torch.ones_like(scores)
    ordered = scores.sort(descending=True).values
    remaining = ordered.flip(0).cumsum(0).flip(0)
    slots = budget - torch.arange(budget, device=scores.device)
    tau = (slots / remaining[:budget]).amax()
    pi = (tau * scores).clamp_max(1.0)
    if not (pi > 0).all() or abs(float(pi.sum()) - budget) > 1e-10 * budget:
        raise ArithmeticError("unresolved inclusion probabilities")
    return pi


def systematic(pi, budget, generator):
    """One random offset after a fresh permutation. Rows are correlated."""
    order = torch.randperm(len(pi), device=pi.device, generator=generator)
    offset = torch.rand((), dtype=torch.float64, device=pi.device, generator=generator)
    grid = torch.arange(budget, device=pi.device, dtype=torch.float64)
    ticks = torch.minimum(offset + grid, torch.nextafter(grid + 1, grid))
    edges = pi[order].cumsum(0)
    edges[-1] = budget
    if not (edges.diff() > 0).all():
        raise ArithmeticError("unresolved cumulative inclusion probabilities")
    chosen = order[torch.searchsorted(edges, ticks, right=True)]
    if len(chosen.unique()) != budget:
        raise ArithmeticError("unstable systematic draw")
    return chosen


def _score_columns(components, rows):
    """Avoid re-evaluating every head once per column of a shared network."""
    if components and all(type(view) is _ColumnStateView for view in components):
        parent = components[0]._parent
        if all(view._parent is parent for view in components):
            return parent(rows)[:, [view._col for view in components]]
    return torch.stack([model(rows) for model in components], 1)


def _mass(x):
    mass = x.abs().square().sum(1)
    return mass / mass.sum().clamp_min(torch.finfo(torch.float64).tiny)


def scores_for(x, proxy, core):
    """x and proxy already include the square roots of the first-stage masses."""
    tail = slice(core, None)
    floor = 1.0 / len(x[tail])
    try:
        physical = _mass((x @ whiten(x)[0])[tail])
    except ArithmeticError:
        return x.real.new_ones(len(x[tail])), "uniform"
    if proxy is not None:
        try:
            z = whiten(proxy)[0]
            q, u = proxy @ z, x.to(z.dtype) @ z
            e = u - q @ (q.mH @ u)
            if e[tail].norm() > 1e-12 * u.norm():
                mix = 0.25 * physical + 0.25 * _mass(q[tail]) + 0.5 * _mass(e[tail])
                return 0.25 * floor + 0.75 * mix, "proxy"
        except ArithmeticError:
            pass
    return 0.25 * floor + 0.75 * physical, "physical"


def core_proxy(h, omega, rows, amplitudes, core, diagonal=None):
    """Hermitian reverse edges from the core. Never used in the training action."""
    diag, offsets, dst, coeff = h.connections(rows[:core])
    tail = rows[core:]
    tail_diag = diagonal(tail) if diagonal is not None else h.connections(tail)[0]
    result = (omega - torch.cat((diag, tail_diag)))[:, None] * amplitudes
    if not len(coeff):
        return result
    idx = h.space.index
    keys, order = idx.rank(rows).sort()
    neighbor = idx.rank(dst)
    slots = torch.searchsorted(keys, neighbor).clamp_max(len(keys) - 1)
    bra = torch.arange(core, device=rows.device).repeat_interleave(
        offsets.diff(), output_size=len(dst)
    )
    keep = (keys[slots] == neighbor) & (order[slots] != bra)
    contribution = coeff[keep, None].conj() * amplitudes[bra[keep]]
    return result.to(torch.promote_types(result.dtype, contribution.dtype)).index_add_(
        0, order[slots[keep]], -contribution
    )


@dataclass
class Pool:
    ranks: torch.Tensor
    counts: torch.Tensor
    masses: torch.Tensor
    pi: torch.Tensor
    selected: torch.Tensor
    scheme: str
    draws: int


class CandidatePool:
    """Single global core and uniform complement, followed by fixed-size thinning.

    Global selection is performed once on the first rank. Only selected sector
    ranks and final masses are broadcast. The parent pool stays on rank zero.
    Use deterministic model evaluation. Set singlet only for spin-scalar
    Hamiltonians and certified singlet states in the spatial electron basis.
    A sector with zero spin projection alone does not justify this reduction.
    """

    def __init__(
        self,
        h,
        core,
        *,
        scheme="uniform",
        multiple=4,
        iid=False,
        omega=None,
        diagonal=None,
        singlet=False,
    ):
        if scheme not in ("uniform", "physical", "proxy") or (scheme == "proxy" and omega is None):
            raise ValueError("invalid scoring scheme or missing proxy shift")
        if not isinstance(multiple, int) or multiple < 1:
            raise ValueError("positive integer pool multiple required")
        h.space.index.require_int64()
        self.core = h.space.index.rank(core).sort().values
        if len(self.core.unique()) != len(core):
            raise ValueError("duplicate deterministic rows")
        self.h, self.omega, self.diagonal = h, omega, diagonal
        self.scheme, self.multiple, self.iid = scheme, multiple, iid
        self.singlet = singlet
        self.last = None
        digest = hashlib.sha256(self.core.cpu().numpy().tobytes()).hexdigest()
        self._key = f"pool-v1:{digest}:{scheme}:{multiple}:{iid}:{omega}:singlet={singlet}"

    def fingerprint(self):
        return self._key

    def _draw(self, components, n, generator, chunk):
        device = generator.device
        core = self.core.to(device)
        k = len(core)
        total = self.h.space.index.dimension - k
        if n < k or (total and n == k):
            raise ValueError("reserve a positive complement budget")
        budget = n - k
        draws = budget * self.multiple
        # A permutation is only materialized if bounded by the candidate budget.
        if not total:
            ids = counts = core[:0]
            mass = core[:0].double()
            draws = 0
        elif self.iid or total > 8 * draws:
            ids, counts = torch.randint(total, (draws,), device=device, generator=generator).unique(
                return_counts=True
            )
            mass = counts.double() * (total / draws)
        else:
            draws = min(total, draws)
            ids = torch.randperm(total, device=device, generator=generator)[:draws]
            counts = torch.ones_like(ids)
            mass = counts.double() * (total / draws)
        offsets = core - torch.arange(k, device=device)
        ranks = torch.cat((core, ids + torch.searchsorted(offsets, ids, right=True)))
        if self.singlet and len(ids):
            # Only coalesce observed tail partners. Core rows always retain
            # unit mass. The caller certifies spin-scalar H and singlet columns.
            if __package__:
                from ._st_singlet import singlet_orbits
            else:
                from _st_singlet import singlet_orbits

            reps, inverse, _ = singlet_orbits(self.h.space.index.unrank(ranks[k:]))
            mass = mass.new_zeros(len(reps)).index_add_(0, inverse, mass)
            counts = counts.new_zeros(len(reps)).index_add_(0, inverse, counts)
            ids = ids[reps]
            ranks = torch.cat((core, ranks[k:][reps]))
        masses = torch.cat((core.new_ones(k, dtype=torch.float64), mass))
        scheme = self.scheme
        if len(ids) <= budget:
            pi = torch.ones_like(mass)
            selected = torch.arange(len(ids), device=device)
            scheme = "all"
        else:
            score = torch.ones_like(mass)
            if scheme != "uniform":
                rows = self.h.space.index.unrank(ranks)
                logs = torch.cat([_score_columns(components, part) for part in rows.split(chunk)])
                scale = logs.real.amax(0)
                amp = (logs - torch.where(scale.isfinite(), scale, 0.0)).exp()
                proxy = None
                if scheme == "proxy" and k:
                    proxy = (
                        core_proxy(self.h, self.omega, rows, amp, k, self.diagonal)
                        * masses.sqrt()[:, None]
                    )
                score, scheme = scores_for(amp * masses.sqrt()[:, None], proxy, k)
            pi = inclusion(score, budget)
            selected = systematic(pi, budget, generator)
        picked = torch.cat((torch.arange(k, device=device), selected + k))
        return Pool(ranks, counts, masses, torch.cat((masses[:k], pi)), picked, scheme, draws)

    @torch.no_grad()
    def sample_measure(
        self, space, components, *, n_samples, generator, parallel, chunk_size, **kwargs
    ):
        device = generator.device
        with coordination_scope(parallel, device):
            n = sum(parallel.row_counts(n_samples, device))

            def prepare():
                if space is not self.h.space:
                    raise ValueError("quadrature belongs to a different space")
                ids = torch.full((n,), -1, dtype=torch.long, device=device)
                mass = torch.zeros(n, dtype=torch.float64, device=device)
                if not parallel.rank:
                    pool = self._draw(components, n, generator, chunk_size)
                    self.last = pool
                    pick = pool.selected
                    ids[: len(pick)] = pool.ranks[pick]
                    mass[: len(pick)] = pool.masses[pick] / pool.pi[pick]
                return ids, mass

            ranks, weights = before_collective(prepare)
            if parallel.group is not None:
                import torch.distributed as dist

                for v in (ranks, weights):
                    dist.broadcast(
                        v, src=dist.get_global_rank(parallel.group, 0), group=parallel.group
                    )
            total = int((ranks >= 0).sum())
            start, size = parallel.partition(total)

            def finish():
                w = weights[start : start + size]
                x = space.index.unrank(ranks[start : start + size])
                return MeasureBatch(
                    x,
                    torch.zeros_like(w),
                    weights=w,
                    guide_identity=self._key,
                    n_draws_local=size,
                    n_draws_global=total,
                )

            return before_collective(finish), None


@torch.no_grad()
def measure_block_values(h, state, batch, omega):
    """Evaluate one supplied physical pool without constructing any parameter derivatives."""
    parallel = state.parallel
    with coordination_scope(parallel, state.device):
        if state.action_method != "exact":
            raise ValueError("exact action required")
        before_collective(_validate_batch, state, batch)
        weights = batch.normalized_weights(parallel)
        if _support_size(batch, weights, parallel) <= state.n_states:
            raise ValueError("support_saturated")
        layout = before_collective(_physical_layout, state)
        rows = BlockRows(h, state, batch, weights, omega, layout)
        x, y = rows.forward()
        loss, _, zx, metric, info, _ = _trace(x, y, parallel.group, horizontal=True)
        info.update(_measure(x, y, zx, metric.z, omega, parallel, batch))
        info.update(work=rows.stats, column_log_scales=rows.scale)
        return loss, (x, y), info
