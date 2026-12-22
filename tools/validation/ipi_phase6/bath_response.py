"""Row-wise response to repeated surface changes in a finite oscillator bath.

The flip coordinate has one ladder. All spectator coordinates evolve jointly
under alternating separable propagators. On the lower surface explicit source
amplitudes replace the diagonal inverse near poles. This is a trial space only.
Both surfaces and exterior rows enter the physical Hamiltonian action.
"""

from collections import OrderedDict

import numpy as np
import torch
from torch.nn.functional import one_hot

from nqs_torch.models.vibronic import low_products, product_values
from nqs_torch.sampler.vibronic import PilotMixture, ProductGuide

from .surface_response import SurfaceResponse, _local_action


def _increments(strings, site, levels):
    """Distinct passive strings after at most one local raising operation."""
    step = torch.eye(strings.shape[1], dtype=strings.dtype, device=strings.device)
    rows = (strings[:, None] + step).flatten(0, 1)
    rows[:, site] = 0
    return torch.unique(rows[(rows < levels).all(1)], dim=0)


def _profiles(frame, w, u, protected, *, relaxed=False, enriched=False):
    """Passive source products for one and two excursions, in inverse eV."""
    a = frame.active
    levels = len(frame.flip)
    sources = one_hot(protected, levels).double()
    sources[:, a] = 0
    sources[:, a, 0] = 1
    initial = sources[0]
    profiles = list(torch.unique(sources, dim=0).unbind())

    def relax(q, t, s):
        p = (u.mT @ q.unsqueeze(-1)).squeeze(-1)
        p = p * torch.exp(-t * (w - w[:, :1]))
        p = (u @ p.unsqueeze(-1)).squeeze(-1)
        p = p * torch.exp(-s * (frame.diagonal - frame.diagonal[:, :1]))
        return p / p.norm(dim=-1, keepdim=True)

    vacuum = torch.zeros_like(initial)
    vacuum[:, 0] = 1
    for source in [initial] if torch.equal(vacuum, initial) else [initial, vacuum]:
        for t in (0.3, 1.4, 3.6, 7.0, 14.0):
            for s in (0.0, 1.3, 3.5, 8.0, 18.0, 40.0):
                profiles.append(relax(source, t, s))
    for t in (1.0, 4.0):
        for s in (1.0, 5.0, 14.0):
            first = relax(initial, t, s)
            for t2 in (1.0, 5.0):
                for s2 in (0.0, 3.0):
                    profiles.append(relax(first, t2, s2))
    if relaxed:
        # The first return of every protected source can have weight on
        # several additional spectators, even for a single target state.
        distinct = torch.unique(sources, dim=0)
        for time, lower in ((1.7, 2.4), (4.0, 7.0)):
            profiles.extend(relax(distinct, time, lower).unbind())
    if enriched:
        # The selected branch and the lowest companion can both generate
        # single spectator changes. Include each source and its propagated
        # return without duplicating protected coordinate vectors.
        rows = _increments(protected[:2], a, levels)
        candidates = one_hot(rows, levels).double()
        known = torch.unique(sources, dim=0)
        present = (candidates[:, None] == known).flatten(2).all(2).any(1)
        profiles.extend(candidates[~present].unbind())
        profiles.extend(relax(candidates, 1.0, 3.0).unbind())
    return torch.stack(profiles)


def _grouped_action(rows, products, images, active):
    """Merge repeated local strings in a bounded batch, without division.

    A child records a product and the sum of its single-site replacements.
    A parent needs just the distinct pairs of child indices in this block.
    Pair indices never encode global occupations. The root is left in the
    caller's order, including repeated rows.
    """
    if rows.shape[1] < 3 or not len(rows):
        return _local_action(rows, products, images, active)
    blocks = [
        (rows[:, j], products[:, j].T.contiguous(), images[:, j].T.contiguous())
        for j in range(rows.shape[1])
        if j != active
    ]
    while len(blocks) > 1:
        parents = []
        for j in range(0, len(blocks) - 1, 2):
            x, left, hleft = blocks[j]
            y, right, hright = blocks[j + 1]
            if len(blocks) > 2:
                keys, order = torch.unique(x * len(right) + y, return_inverse=True)
                x, y = keys // len(right), keys % len(right)
            else:
                order = torch.arange(len(x))
            a, b = left[x], right[y]
            parents.append((order, a * b, torch.addcmul(hleft[x] * b, a, hright[y])))
        if len(blocks) % 2:
            parents.append(blocks[-1])
        blocks = parents
    _, value, action = blocks[0]
    return value, action


class BathResponse:
    """CPU validation frame with a bounded cache of passive products, independent of θ."""

    def __init__(
        self,
        op,
        index,
        *,
        poles=20,
        depth=8,
        order=48,
        capacity=8192,
        relaxed=False,
        enriched=False,
    ):
        if op.omega.device.type != "cpu" or not (
            0 <= index < 128 and poles > 0 and depth > 0 and order >= 8 and capacity >= 0
        ):
            raise ValueError("invalid CPU bath response request")
        local = op.local_matrices()
        roots = low_products(torch.linalg.eigvalsh(local), op.offset, op.parity, max(128, poles))
        self.energy, label = roots[index]
        self.frame = f = SurfaceResponse(op, label)
        self.site = a = f.active
        self.levels = op.levels
        lower = [z for _, z in roots if z[a] % 2 and z != label]
        self.protected = torch.tensor([label, *lower[: poles - 1]])
        self.indices = torch.arange(0, min(2 * depth, op.levels), 2)
        upper = f.rotation.mT @ local[1] @ f.rotation
        w, u = torch.linalg.eigh(upper)
        self.enriched = enriched
        profiles = _profiles(f, w, u, self.protected, relaxed=relaxed, enriched=enriched)
        self.width = len(self.protected) + len(profiles) * len(self.indices)
        # The positive-gap integral generates profiles, never a replacement
        # for the signed horizontal solve or for evaluation of the H image.
        gap = op.offset[1] + w[:, 0].sum() - self.energy
        nodes, weight = np.polynomial.legendre.leggauss(order)
        span = torch.log(30 / gap / 1.0e-9)
        t = torch.exp((1 + torch.from_numpy(nodes)) * span / 2) * 1.0e-9
        decay = torch.exp(-t[:, None, None] * (w - w[:, :1]))
        coeff = (u.mT @ profiles.unsqueeze(-1)).squeeze(-1)
        prop = (u @ (coeff[:, None] * decay).unsqueeze(-1)).squeeze(-1)
        self.products = prop.flatten(0, 1)
        self.images = (upper @ self.products.unsqueeze(-1)).squeeze(-1)
        gaps = gap + f.diagonal[a, self.indices, None] - f.diagonal[a, 0]
        self.weights = torch.from_numpy(weight) * span / 2 * t * torch.exp(-t * gaps)
        self.upper_sources = coeff.clone()
        self.upper_sources[:, a, :] = 1
        self.upper_gaps = w - w[:, :1]
        self.upper_floor = op.offset[1] + w[:, 0].sum()
        self.times = t
        self.upper_law = ProductGuide(
            torch.ones(len(coeff), dtype=coeff.dtype), self.upper_sources.square()
        )
        self.law = self._proposal(prop)
        self.capacity = capacity
        self.cache: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()

    def upper(self, x):
        """The same finite profiles in the S2 local eigenbasis, for an inertia check."""
        gaps = self.upper_gaps.gather(1, x.T).sum(0)
        occ = x[:, self.site]
        bath = gaps - self.upper_gaps[self.site, occ]
        propagator = torch.exp(-bath[:, None] * self.times) @ self.weights.T
        propagator *= occ[:, None] == self.indices
        columns = propagator[:, :, None] * product_values(x, self.upper_sources)[:, None]
        return torch.nn.functional.pad(
            columns.flatten(1), (len(self.protected), 0)
        ), gaps + self.upper_floor

    def _proposal(self, prop):
        k = prop.shape[1]
        base = prop[:, [k * 2 // 3, k * 3 // 4, k * 7 // 8]].flatten(0, 1).clone()
        base[:, self.site] = 1
        fixed = one_hot(self.protected, self.levels).double()
        other = fixed.clone()
        other[:, self.site] = 1
        tables = [base.square(), base.abs(), fixed, other, torch.ones_like(base[:1])]
        mass = [
            z.new_full((len(z),), p / len(z))
            for p, z in zip((0.48, 0.23, 0.17, 0.1, 0.02), tables, strict=True)
        ]
        return ProductGuide(torch.cat(mass), torch.cat(tables))

    def _spectators(self, x):
        y = x.clone()
        y[:, self.site] = 0
        y, ix = torch.unique(y, dim=0, return_inverse=True)
        keys = [tuple(k) for k in y.tolist()]
        vals = [self.cache.get(key) for key in keys]
        missing = [i for i, v in enumerate(vals) if v is None]
        for j in range(0, len(missing), 256):
            ids = missing[j : j + 256]
            v, h = _grouped_action(y[ids], self.products, self.images, self.site)
            pairs = (
                torch.stack((v, h), 1).reshape(len(ids), 2, -1, self.weights.shape[1])
                @ self.weights.T
            )
            for i, pair in zip(ids, pairs, strict=True):
                vals[i] = pair
                if self.capacity:
                    self.cache[keys[i]] = pair.clone()
                    if len(self.cache) > self.capacity:
                        self.cache.popitem(last=False)
        if not keys:
            return self.weights.new_empty(
                (2, 0, len(self.indices), len(self.products) // self.weights.shape[1])
            )
        return torch.stack([v for v in vals if v is not None])[ix].permute(1, 0, 3, 2)

    def ladder(self, rows, tau, center, coefficients, at):
        """Evaluate all local flip occupations for the supplied passive rows.

        The conditional coefficients are the frozen neural readouts for each
        ket occupation. Cross terms use shifted readouts even at amplitude nodes.
        """
        f = self.frame
        site = self.site
        rows = rows.clone()
        rows[:, site] = 0
        v, h = self._spectators(rows)
        index = torch.arange(self.levels)
        diff = rows[:, None] != self.protected
        diff[:, :, site] = False
        matched = ~diff.any(2)
        active = one_hot(self.protected[:, site], self.levels).to(v)
        p = len(self.protected)
        source = matched.to(v) @ (active * coefficients[:, :p].T)
        pole = (matched.to(v) @ active) > 0
        a = f.diagonal[site]
        en = f.diag(rows)[:, None] + (a - a[0])
        delta = en - center
        denom = torch.where(pole | (delta.abs() <= f.tol), torch.inf, delta)
        c = coefficients[:, p:].reshape(self.levels, len(self.indices), v.shape[-1])
        value = torch.einsum("bki,nki->bnk", v, c)
        back = f.flip[:, self.indices]
        q = (
            source
            + ((index[:, None] == self.indices) * value).sum(2)
            - tau * (back * value).sum(2) / denom
        )
        hq = en * q
        j = self.indices
        hq[:, j] = (f.offset[1] + a[j]) * q[:, j] + (h * c[j, torch.arange(len(j))]).sum(2)
        return q, hq + at * (q @ f.flip.T)

    def prepare(self, x):
        v, h = self._spectators(x)
        k = x[:, self.site]

        def rows(i):
            y = x.clone()
            y[:, self.site] = i
            source = (y[:, None] == self.protected).all(2)
            return i, source, self.frame.diag(y)

        return v, h, rows(k), rows((k - 1).clamp_min(0)), rows((k + 1).clamp_max(self.levels - 1))

    def split(self, data, tau, center):
        """Return ψ, H₀ψ and each V image before the ket-dependent neural readout."""
        v, h, mid, down, up = data
        k, _, en = mid
        f = self.frame

        def factors(block):
            i, poles, diag = block
            delta = diag - center
            denom = torch.where(poles.any(1) | (delta.abs() <= f.tol), torch.inf, delta)
            return (i[:, None] == self.indices).double() - tau * f.flip[
                i[:, None], self.indices
            ] / denom[:, None]

        def values(block, scale):
            return torch.cat([block[1], (scale[:, :, None] * v).flatten(1)], 1)

        scale = factors(mid)
        b = values(mid, scale)
        h0 = en[:, None] * b
        # On S1 the free operator is diagonal. On S2 use the full local
        # products, including their values at nodes of the amplitude.
        delta = f.offset[1] + f.diagonal[self.site, k] - en
        action = (k % 2 == 0)[:, None, None] * (delta[:, None, None] * v + h)
        h0[:, len(self.protected) :] += (scale[:, :, None] * action).flatten(1)

        def ladder(block):
            return f.flip[k, block[0], None] * values(block, factors(block))

        return b, h0, ladder(down), ladder(up)


def surface_moments(q, h0, v, lower_weight, tau, upper_rows):
    """Sample the two diagonal blocks in their own bases and V from S1 bra rows.

    The lower amplitude and both diagonal images use the same conditional ket
    readout as the derivative chart. Coupling enters once per orientation.
    No symmetry is imposed on the raw signed solve. These moments are used
    only to check a frozen chart, separately from physical residual draws.
    """
    a = q * lower_weight[:, None]
    cross = a.T @ (v * lower_weight[:, None])
    s = a.T @ a
    k = a.T @ (h0 * lower_weight[:, None]) + tau * (cross + cross.T)
    for z, e, w in upper_rows:
        p = z * w[:, None]
        s += p.T @ p
        k += p.T @ (e[:, None] * p)
    return s, k


def residual_guide(b, state, x, e, *, base_law=None):
    """Freeze a table of unique rows ranked by physical residual, without multiplicities."""
    law = b.law if base_law is None else base_law
    site = b.site
    x = x.clone()
    x[:, site] = 0
    y = torch.unique(x, dim=0)
    q, h = b.ladder(y, *state, state[0])
    r = h - e * q
    active = r.square().sum(1).topk(min(len(y), 48)).indices
    changes = torch.eye(y.shape[1], dtype=torch.long)
    extra = y[active, None] + changes
    extra = extra.flatten(0, 1)
    extra[:, site] = 0
    y = torch.unique(torch.cat([y, extra[(extra < b.levels).all(1)]]), dim=0)
    q, h = b.ladder(y, *state, state[0])
    mass = (h - e * q).square()
    val, key = mass.flatten().topk(min(mass.numel(), 1024))
    rows = y[key // b.levels].clone()
    rows[:, site] = key % b.levels
    if not torch.isfinite(val).all():
        raise ArithmeticError("non-finite residual pilot")
    if val.sum() == 0:
        return law
    # A product of residual marginals covers new combinations of discovered
    # occupations. Retain the original full-support proposal on every panel.
    marginals = val.new_zeros(x.shape[1], b.levels)
    marginals.scatter_add_(1, rows.T, (val / val.sum()).expand(x.shape[1], -1))
    base = ProductGuide(
        torch.cat([0.68 * law.weights, val.new_tensor([0.32])]),
        torch.cat([law.tables, marginals[None]]),
    )
    return PilotMixture(base, rows, val, mass=0.36, limit=1024)
