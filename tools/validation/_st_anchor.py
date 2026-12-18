"""Experimental frozen-core and explicit exterior quadrature for Block ST.

Build the support on a separate pilot, freeze it for an epoch and generate fresh
batches. No wavefunction values from the pilot enter the training action.
"""

from __future__ import annotations

import hashlib
import math
from typing import TypedDict

import torch

from nqs_torch.gradient._grassmann import whiten
from nqs_torch.hamiltonian._local_rows import _row_capacity
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.sampler import MeasureBatch

if __package__:
    from ._st_pool import CandidatePool, Pool, _score_columns, inclusion, scores_for, systematic
else:
    from _st_pool import CandidatePool, Pool, _score_columns, inclusion, scores_for, systematic


def _top(ids, scores, k):
    if not scores.isfinite().all():
        raise ArithmeticError("nonfinite pilot score")
    by_id = ids.argsort(stable=True)
    return by_id[scores[by_id].argsort(descending=True, stable=True)[:k]]


@torch.no_grad()
def choose_core(space, rows, x, k, *, y=None, previous=None, retain=0):
    """Select from UNWEIGHTED pilot rows only. A change of column gauge is allowed.

    y, if supplied, is the exact shifted action on the same rows as x. Use
    y=None when only amplitudes are available. The pilot must span all heads.
    """
    ids = space.index.rank(rows)
    if x.ndim != 2 or not x.shape[1] or x.shape[0] != len(ids) or len(ids.unique()) != len(ids):
        raise ValueError("one pilot column vector per distinct row required")
    if not 0 <= retain <= k or not x.shape[1] <= k <= len(rows):
        raise ValueError("invalid core or retention budget")
    qx = x @ whiten(x)[0]
    s = qx.abs().square().mean(1)
    if y is not None:
        if y.shape != x.shape or (x.is_complex() and not y.is_complex()):
            raise ValueError("unmatched pilot action")
        z = whiten(y)[0]
        q, u = y @ z, x.to(z.dtype) @ z
        e = u - q @ (q.mH @ u)
        s = 0.5 * (s + q.abs().square().mean(1))
        if e.norm() > 1e-12 * u.norm():
            mass = e.abs().square().sum(1)
            s = 0.5 * (s + mass / mass.sum())
    if retain:
        if previous is None:
            raise ValueError("previous rows required")
        eligible = torch.where(torch.isin(ids, space.index.rank(previous)))[0]
        if len(eligible) < retain:
            raise ValueError("previous core not represented in pilot")
        keep = eligible[_top(ids[eligible], s[eligible], retain)]
        s[keep] += 2.0
    subset = _top(ids, s, k)
    # Reject a rank-deficient selection before refreshing the live snapshot.
    zx = whiten(x[subset])[0]
    if y is not None:
        poles = torch.linalg.svdvals(y[subset] @ zx.to(y.dtype))
        if poles[-1] <= 1e-12 * poles[0].clamp_min(1):
            raise ArithmeticError("unresolved anchor pole")
    return subset


def exterior_budget(h, rows, heads, limit, *, workspace, tile):
    """Reserve the complete merge and bound temporary stencils before calling H.

    A provider without a capacity declaration is charged a dense sector row.
    The provider remains responsible for its private connections workspace.
    """
    if not (tile > 0 and limit > 0 and heads > 0 and len(rows)):
        raise ValueError("positive pilot, table, tile and column sizes required")
    degree = _row_capacity(h)
    if degree is None:
        degree = h.space.index.dimension - 1
    n = len(rows)
    # Complex128, both old and new merge buffers, sorted ids, inverse maps,
    # scratch for the reduction, scores, final unrank, and QR/SVD on the core.
    entries = n * (degree + 1)
    width = rows.shape[1]
    fixed = (
        entries * (256 + 128 * heads)
        + min(entries, limit) * (64 * width + 128)
        + n * (64 * width + 256 * heads)
        + 256 * heads**2
    )
    per_row = (degree + 1) * (128 * width + 1024 + 128 * heads)
    if workspace is not None:
        tile = min(tile, (workspace - fixed) // per_row)
        if tile < 1:
            raise MemoryError("insufficient exterior merge or single-row workspace")
    return min(n, tile), fixed + min(n, tile) * per_row


@torch.no_grad()
def exterior_table(h, rows, amplitudes, limit, *, workspace=1 << 30, tile=32):
    """Stream the core adjoint by sector rank, truncating only the final sum."""
    if rows.ndim != 2 or amplitudes.ndim != 2 or len(rows) != len(amplitudes):
        raise ValueError("invalid pilot")
    tile, _ = exterior_budget(h, rows, amplitudes.shape[1], limit, workspace=workspace, tile=tile)
    index = h.space.index
    core = index.rank(rows)
    if len(core.unique()) != len(rows):
        raise ValueError("duplicate core")
    q = amplitudes @ whiten(amplitudes)[0]
    ids = core[:0]
    acc = q[:0]
    for x, columns in zip(rows.split(tile), q.split(tile), strict=True):
        op = OneHop.build(h, x, q.real.new_ones(len(x)), workspace=workspace)
        columns = columns.to(torch.promote_types(q.dtype, op.values.dtype))
        part = op.pull(torch.stack((torch.zeros_like(columns), -columns)))
        ids, inverse = torch.cat((ids, index.rank(op.states))).unique(return_inverse=True)
        acc = acc.to(torch.promote_types(acc.dtype, part.dtype))
        merged = acc.new_zeros(len(ids), q.shape[1])
        merged.index_add_(0, inverse[: len(acc)], acc)
        merged.index_add_(0, inverse[len(acc) :], part.to(acc.dtype))
        acc = merged
        del part, op, inverse
    mass = acc.abs().square().sum(1)
    mass[torch.searchsorted(ids, core)] = 0
    ix = _top(ids, mass, limit)
    ix = ix[mass[ix] > 0]
    return index.unrank(ids[ix]), mass[ix]


class FrontierPool(CandidatePool):
    """Disjoint deterministic, exterior-table and broad strata. One global draw.

    No spin folding. Database scores are frozen, detached and only affect inclusion.
    Use validation workers with one immutable snapshot per epoch. The caller stores
    the core, table, scores, fingerprint and generator state with each checkpoint.
    """

    def __init__(self, h, core, table, score, *, slots, multiple=4, scheme="physical", iid=False):
        if scheme not in ("uniform", "physical") or not isinstance(slots, int) or slots < 0:
            raise ValueError("invalid tail scheme or table quota")
        super().__init__(h, core, scheme=scheme, multiple=multiple, iid=iid)
        if table.device != core.device or score.device != table.device:
            raise ValueError("snapshot rows and scores must be colocated")
        keys, ix = h.space.index.rank(table).sort()
        if len(torch.cat((keys, self.core)).unique()) != len(keys) + len(self.core):
            raise ValueError("core and exterior rows must be distinct and disjoint")
        if score.shape != keys.shape or score.dtype != torch.float64:
            raise ValueError("one FP64 score per table row required")
        if not (score.isfinite() & (score >= 0)).all() or (len(keys) and not slots):
            raise ValueError("invalid scores or zero exterior budget")
        self.table = keys.clone()
        self.score = score[ix].detach().clone()
        self.slots = slots
        digest = hashlib.sha256(self._key.encode())
        for tensor in (self.table, self.score):
            digest.update(tensor.cpu().contiguous().numpy().tobytes())
        self._key = f"frontier-v1:{slots}:{digest.hexdigest()}"

    def _draw(self, components, n, generator, chunk):
        device = generator.device
        core, tab = self.core.to(device), self.table.to(device)
        k, f = len(core), len(tab)
        blocked = torch.cat((core, tab)).sort().values
        outside = self.h.space.index.dimension - len(blocked)
        if n < k + int(f > 0) + int(outside > 0):
            raise ValueError("reserve a positive draw for every nonempty stratum")
        nf = min(f, self.slots, n - k - int(outside > 0))
        if not outside:
            nf = min(f, n - k)
        if f:
            s = self.score.to(device)
            peak = s.max()
            s = s / peak if peak > 0 else torch.ones_like(s)
            pi_f = inclusion(0.25 / f + 0.75 * s / s.sum(), nf)
            front = systematic(pi_f, nf, generator) if nf < f else torch.arange(f, device=device)
        else:
            pi_f, front = self.score.to(device), tab
        b = n - k - nf if outside else 0
        draws = self.multiple * b
        if b == 0:
            ix = counts = core[:0]
            mass = core[:0].double()
        elif self.iid or outside > 8 * draws:
            ix, counts = torch.randint(
                outside, (draws,), device=device, generator=generator
            ).unique(return_counts=True)
            mass = counts.double() * (outside / draws)
        else:
            draws = min(draws, outside)
            ix = torch.randperm(outside, generator=generator, device=device)[:draws]
            counts = torch.ones_like(ix)
            mass = counts.double() * (outside / draws)
        offsets = blocked - torch.arange(len(blocked), device=device)
        tail = ix + torch.searchsorted(offsets, ix, right=True)
        ranks = torch.cat((core, tab, tail))
        scheme = "all"
        if len(tail) <= b:
            pi_t = torch.ones_like(mass)
            pick = torch.arange(len(tail), device=device)
        else:
            scores = torch.ones_like(mass)
            scheme = "uniform"
            if self.scheme == "physical":
                # Only evaluate pilot core and outer candidates. No need to evaluate the table.
                rows = self.h.space.index.unrank(torch.cat((core, tail)))
                logs = torch.cat([_score_columns(components, r) for r in rows.split(chunk)])
                peak = logs.real.amax(0)
                amp = (logs - torch.where(peak.isfinite(), peak, 0.0)).exp()
                amp[k:] *= mass.sqrt()[:, None]
                scores, scheme = scores_for(amp, None, k)
            pi_t = inclusion(scores, b)
            pick = systematic(pi_t, b, generator)
        selected = torch.cat((torch.arange(k, device=device), k + front, k + f + pick))
        ones = mass.new_ones(k)
        return Pool(
            ranks,
            counts,
            torch.cat((ones, mass.new_ones(f), mass)),
            torch.cat((ones, pi_f, pi_t)),
            selected,
            "frontier-" + scheme,
            draws,
        )


@torch.no_grad()
def merge_quadratures(space, batches):
    """One-rank union of independent draws at the same frozen model, before whitening."""
    if not batches:
        raise ValueError("empty quadrature list")
    ids, weights = [], []
    for b in batches:
        if (
            b.weights is None
            or b.weights.dtype != torch.float64
            or not (b.weights.isfinite() & (b.weights > 0)).all()
            or b.proposal_log_prob is not None
            or b.counts is not None
            or b.log_measure.count_nonzero()
            or b.chain_ids is not None
            or b.time_ids is not None
            or b.guide_identity is None
            or b.model_revision is None
            or b.model_revision != batches[0].model_revision
            or b.guide_identity != batches[0].guide_identity
            or b.n_draws_local != len(b.configurations)
            or b.n_draws_global != len(b.configurations)
        ):
            raise ValueError("expected complete same-snapshot pool quadratures")
        ids.append(space.index.rank(b.configurations))
        weights.append(b.weights)
    ranks, inv = torch.cat(ids).unique(return_inverse=True)
    w = weights[0].new_zeros(len(ranks)).index_add_(0, inv, torch.cat(weights)) / len(batches)
    return MeasureBatch(
        space.index.unrank(ranks),
        torch.zeros_like(w),
        weights=w,
        guide_identity=batches[0].guide_identity,
        model_revision=batches[0].model_revision,
        n_draws_local=len(w),
        n_draws_global=len(w),
    )


@torch.no_grad()
def coverage_statistics(t, gradients, ridge, *, threshold=1.0):
    """Small frozen frames only. Rows of gradients are independent validation replicates."""
    if not (math.isfinite(ridge) and ridge > 0 and math.isfinite(threshold) and threshold > 0):
        raise ValueError("positive finite ridge and threshold required")
    if t.ndim != 2 or gradients.ndim != 2 or len(gradients) < 2 or gradients.shape[1] != t.shape[1]:
        raise ValueError("need a design matrix and at least two aligned validation gradients")
    if t.dtype != torch.float64 or gradients.dtype != t.dtype or not t.shape[1]:
        raise ValueError("use the real FP64 parameter layout")
    if not t.isfinite().all() or not gradients.isfinite().all():
        raise ArithmeticError("nonfinite design or validation force")
    _, s, vh = torch.linalg.svd(t, full_matrices=False)
    keep = s.square() >= threshold * ridge
    projected = gradients @ vh[keep].T

    def cross_energy(g):
        return (g.sum(0).square().sum() - g.square().sum()) / (len(g) * (len(g) - 1))

    return {
        "rank": int(keep.sum()),
        "isotropic": float(keep.sum().double() / t.shape[1]),
        "total": float(gradients.square().sum()),
        "captured": float(projected.square().sum()),
        "cross_total": float(cross_energy(gradients)),
        "cross_captured": float(cross_energy(projected)),
    }


class Projection(TypedDict):
    projected: torch.Tensor
    isotropic: float
    group_null: torch.Tensor
    trace: float


@torch.no_grad()
def projection_panel(
    t, gradients, ridge, sizes, *, thresholds=(0.1, 1.0, 10.0)
) -> tuple[torch.Tensor, dict[str, Projection]]:
    """Compress held forces to the resolved left Gram basis, one row per draw.

    group_null is the conditional expected captured energy under independent
    Haar rotations of each parameter tensor with its norm held fixed.
    """
    if (
        not math.isfinite(ridge)
        or ridge <= 0
        or not all(math.isfinite(c) and c > 0 for c in thresholds)
    ):
        raise ValueError("positive finite ridge and cutoffs required")
    if (
        t.ndim != 2
        or gradients.ndim != 2
        or gradients.shape[1] != t.shape[1]
        or not len(t)
        or not len(gradients)
        or not sizes
        or min(sizes) <= 0
        or sum(sizes) != t.shape[1]
    ):
        raise ValueError("unaligned or empty parameter groups")
    if t.dtype != torch.float64 or gradients.dtype != t.dtype:
        raise ValueError("expected realified FP64 inputs")
    if not (t.isfinite().all() and gradients.isfinite().all()):
        raise ArithmeticError("nonfinite design or force")
    eig, u = torch.linalg.eigh(t @ t.T)
    good = eig > eig[-1] * 1e-12
    scaled = u[:, good] / eig[good].sqrt()
    coeff = (gradients @ t.T) @ scaled
    eigen = eig[good]
    # Tr(P_group V V^T) without forming any parameter-space projector.
    group = torch.stack(
        [((part @ part.T @ scaled) * scaled).sum(0) for part in t.split(sizes, dim=1)]
    )
    norms = torch.stack([part.square().mean(1) for part in gradients.split(sizes, dim=1)], dim=1)
    filters = {f"hard-{c:g}": (eigen >= c * ridge).double() for c in thresholds}
    filters["soft"] = eigen / (eigen + ridge)
    return eig, {
        key: Projection(
            projected=coeff * weight,
            isotropic=float(weight.square().sum() / t.shape[1]),
            group_null=norms @ (group @ weight.square()),
            trace=float(weight.sum()),
        )
        for key, weight in filters.items()
    }


class PairedPool(CandidatePool):
    """Draw two complete physical quadratures at one live model on the global root.

    The single call shares components, Hamiltonian and shift. The input pools
    carry only proposal data. There is no API for feeding in old measurements.
    Split the global budget after accounting for the overlap of certainty rows.
    """

    def __init__(self, first, second):
        for p in (first, second):
            if type(p) not in (CandidatePool, FrontierPool) or p.singlet:
                raise ValueError("expected unfolded physical proposals")
        if first.h is not second.h or first.omega != second.omega:
            raise ValueError("both proposals must share the Hamiltonian and shift")
        self.parts = first, second
        self.h = first.h
        self.core = first.core[torch.isin(first.core, second.core)]
        self._key = f"paired-v1:{first.fingerprint()}:{second.fingerprint()}"
        self.last = None
        self.segments = ()

    def _draw(self, components, n, generator, chunk):
        overlap = len(self.core)
        free = n + overlap - sum(len(p.core) for p in self.parts)
        if free < 0:
            raise ValueError("insufficient combined budget")
        ids, weights, segments = [], [], []
        for i, pool in enumerate(self.parts):
            size = len(pool.core) + (free + i) // 2
            sample = pool._draw(components, size, generator, chunk)
            segments.append(sample)
            pick = sample.selected
            ids.append(sample.ranks[pick])
            weights.append(sample.masses[pick] / sample.pi[pick])
        ranks, inv, counts = torch.cat(ids).unique(return_inverse=True, return_counts=True)
        mass = weights[0].new_zeros(len(ranks)).index_add_(0, inv, torch.cat(weights)) / 2
        if len(ranks) > n or not ((mass > 0) & mass.isfinite()).all():
            raise ArithmeticError("invalid paired quadrature")
        self.segments = tuple(segments)
        return Pool(
            ranks,
            counts,
            mass,
            torch.ones_like(mass),
            torch.arange(len(ranks), device=ranks.device),
            "paired",
            sum(p.draws for p in segments),
        )
