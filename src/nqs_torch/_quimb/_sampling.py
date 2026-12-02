"""Exact, charge-resolved Born environments for an ordered open-boundary quimb MPS."""

import torch

from nqs_torch.hilbert import PrefixConstraint
from nqs_torch.models.autoregressive import _require

from ._contraction import rescale


def mps_axes(tensors, physical):
    """Find a chain in the declared physical order, including a single physical vector."""
    if len(tensors) != len(physical):
        return None
    owners = {p: j for j, t in enumerate(tensors) for p in t.inds if p in physical}
    order = [owners[p] for p in physical]
    if len(set(order)) != len(order):
        return None
    labels = [tensors[j].inds for j in order]
    bonds = []
    for a, b in zip(labels, labels[1:]):
        common = set(a) & set(b)
        if len(common) != 1:
            return None
        bonds.append(common.pop())
    if len(set(bonds)) != len(bonds):
        return None
    result = []
    for i, (ix, p) in enumerate(zip(labels, physical, strict=True)):
        expected = (p, *bonds[max(0, i - 1) : i + 1])
        if len(expected) != len(ix) or set(expected) != set(ix):
            return None
        result.append((order[i], tuple(ix.index(name) for name in expected)))
    return tuple(result)


def site_matrices(arrays, axes):
    """Expose views in [physical, left, right] order without changing tensor gauges."""
    result = []
    for i, (tid, order) in enumerate(axes):
        a = arrays[tid].permute(order)
        if i == 0:
            a = a.unsqueeze(1)
        if i == len(axes) - 1:
            a = a.unsqueeze(-1)
        result.append(a)
    return result


class MPSSession:
    def __init__(self, model, device, cache, budget):
        from quimb.tensor.decomp import qr_stabilized

        if cache not in ("none", "auto"):
            raise ValueError("OBC MPS supports cache='auto' or 'none'")
        self.cached = cache == "auto"
        self.memory_budget_bytes = budget = min(budget, model.memory_budget_bytes)
        self.forward_row_bytes = model._plan.row_bytes + 64
        space = model.space
        constraint = space.__dict__.get("prefix_constraint")
        if constraint is None:
            constraint = PrefixConstraint(space, memory_budget_bytes=budget)
            space.__dict__.setdefault("prefix_constraint", constraint)
        host = constraint.tables("cpu")
        shapes = model._mps_shapes
        elem = 16 if model._complex else 8
        self.width = max(max(shape[1:]) for shape in shapes)
        self._elem = elem
        self._dims = space.dims
        # Full-rank square roots can be rectangular. Bound all constructed arrays
        # and the largest simultaneous LQ input/output before moving data to device.
        fixed = model._fixed_bytes + constraint.nbytes + 64
        scratch = 0
        for t, (d, left, right) in zip(host, shapes, strict=True):
            branches = t.numel()
            fixed += elem * (d * left * right + branches * left * right) + 8 * (branches + d)
            scratch = max(
                scratch,
                elem * (6 * branches * (left * right + right * right + left * left))
                + 48 * branches,
            )
        if fixed + scratch > budget:
            raise MemoryError(
                "MPS charge-resolved right environments and construction workspace exceed budget"
            )
        self.fixed_bytes = fixed
        self.peak_bytes = fixed + scratch
        self.materialized_bytes = 0
        self.tables = constraint.tables(device)
        self.blocks = []
        self.matrices = []
        for a in site_matrices(model._arrays(), model._mps_axes):
            self.matrices.append(rescale(a))
        a = self.matrices[-1][0]
        suffix = a.new_ones((1, 1, 1))
        suffix_scale = a.real.new_zeros(1)
        for table, (site, site_scale) in zip(
            reversed(self.tables), reversed(self.matrices), strict=True
        ):
            nodes, d = table.shape
            child = table.clamp_min(0)
            block = site[None] @ suffix[child]
            clean, offset = rescale(block.flatten(0, 1))
            block = clean.reshape_as(block)
            scale = offset.view(nodes, d) + suffix_scale[child] + site_scale
            nonzero = (block != 0).any(dim=(-1, -2))
            scale = scale.masked_fill((table < 0) | ~nonzero, -torch.inf)
            self.blocks.append((block, scale))
            maximum = scale.amax(1)
            shift = torch.where(maximum.isfinite(), maximum, 0.0)
            joined = (
                (block * (scale - shift[:, None]).exp()[:, :, None, None])
                .transpose(1, 2)
                .flatten(2)
            )
            # L L† equals the exact suffix Gram matrix. quimb performs untruncated
            # batched LQ; forming L keeps subsequent conditional weights nonnegative.
            left = qr_stabilized(joined, absorb="lfactor", stabilized=False)[0]
            suffix, extra = rescale(left)
            suffix_scale = shift + extra
        self.blocks.reverse()
        self.log_normalizer = 2 * (suffix[0].abs().norm().log() + suffix_scale[0] + model._exponent)
        _require(
            self.log_normalizer.isfinite(), "zero or nonfinite MPS norm in the selected sector"
        )

    def initial(self, rows):
        if not self.cached:
            return None
        anchor = self.matrices[0][0]
        return anchor.new_ones((rows, 1)), torch.zeros(rows, device=anchor.device, dtype=torch.long)

    def _advance(self, left, node, token, i):
        d = self._dims[i]
        _require(((token >= 0) & (token < d)).all(), "invalid local state ID in MPS prefix")
        token = token.clamp(0, d - 1)
        child = self.tables[i][node, token]
        _require((child >= 0).all(), "illegal MPS prefix in selected sector")
        a, _ = self.matrices[i]
        vec = (left.unsqueeze(1) @ a[token]).squeeze(1)
        return rescale(vec)[0], child.clamp_min(0)

    def step(self, prefix, *, site, cache):
        if not self.blocks:
            raise RuntimeError("MPS sampling session is closed")
        if (
            prefix.ndim != 2
            or prefix.shape[1] != site
            or prefix.dtype != torch.long
            or prefix.device != self.log_normalizer.device
            or not 0 <= site < len(self.blocks)
        ):
            raise ValueError("expected same-device int64 prefix with width equal to site")
        if not len(prefix):
            return self.log_normalizer.new_empty((0, self._dims[site])), cache
        if len(prefix) * self.workspace(site) + self.fixed_bytes > self.memory_budget_bytes:
            raise MemoryError("MPS prefix contraction exceeds sampling workspace")
        if cache is None:
            left = self.matrices[0][0].new_ones((len(prefix), 1))
            node = prefix.new_zeros(len(prefix))
            for i in range(site):
                left, node = self._advance(left, node, prefix[:, i], i)
        else:
            left, node = cache
            if site:
                left, node = self._advance(left, node, prefix[:, site - 1], site - 1)
        block, scale = self.blocks[site]
        components = (left[:, None, None, :] @ block[node]).squeeze(-2)
        unit, logsize = rescale(components.flatten(0, 1))
        weights = 2 * (
            (unit.abs().square().sum(-1).log() * 0.5 + logsize).reshape_as(scale[node])
            + scale[node]
        )
        norm = weights.logsumexp(-1, keepdim=True)
        _require(norm.isfinite().all(), "MPS prefix has zero Born mass")
        return weights - norm, (left, node) if self.cached else None

    def branch(self, cache, parent):
        if cache is None:
            return None
        result = tuple(t[parent] for t in cache)
        if not isinstance(parent, slice):
            self.materialized_bytes += sum(t.nbytes for t in result)
        return result

    def workspace(self, site):
        return (
            self._elem * (3 * self._dims[site] * self.width**2 + 12 * self._dims[site] * self.width)
            + 128 * self._dims[site]
        )

    def row_bytes(self, site):
        return self._elem * self.width + 8 if self.cached else 0

    @staticmethod
    def storage_tensors(cache):
        return () if cache is None else cache

    def retained(self, cache):
        return sum(t.untyped_storage().nbytes() for t in self.storage_tensors(cache))

    def close(self):
        self.blocks.clear()
        self.matrices.clear()
        self.tables = ()
