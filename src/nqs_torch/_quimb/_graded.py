"""Compile fixed even fermionic contractions into gathers and batched products."""

from math import prod

import numpy as np
import torch
from torch import nn

from ._contraction import rescale


def _sign(legs, perm, flip):
    """Koszul sign of a virtual permutation and bra/ket reversals."""
    shape = tuple(len(v) for _, v in legs)
    odd = np.zeros(shape, dtype=bool)
    parity = [
        v.reshape((1,) * i + (-1,) + (1,) * (len(legs) - i - 1)) for i, (_, v) in enumerate(legs)
    ]
    for i in flip:
        odd ^= parity[i]
    for i, a in enumerate(perm):
        for b in perm[:i]:
            if b > a:
                odd ^= parity[a] & parity[b]
    return (1 - 2 * odd.astype(np.int8)).transpose(perm)


def _graded_layout(t, reference):
    ax = next(k for k, name in enumerate(t.inds) if name in reference.inds)
    site = reference.inds.index(t.inds[ax])
    a = t.data
    # Let symmray apply lazy phases and move this physical leg to the right.
    # Signed one-based labels map the resulting slices back to trainable blocks.
    labels = {}
    start = 1
    for key, block in sorted(a.blocks.items()):
        end = start + prod(block.shape)
        labels[key] = np.arange(start, end).reshape(block.shape)
        start = end
    virtual = [j for j in range(a.ndim) if j != ax]
    layout = a.copy_with(blocks=labels).transpose((*virtual, ax)).to_dense()
    phys = a.indices[ax]
    canonical = [(q, j) for q, n in sorted(phys.chargemap.items()) for j in range(n)]
    lookup = np.stack(
        [
            layout[..., canonical.index(phys.linearmap[k])] * sign
            for k, sign in reference.basis[site]
        ]
    )
    legs = {}
    for j in virtual:
        ix = a.indices[j]
        parity = np.array(
            [bool(a.symmetry.parity(q)) for q, n in sorted(ix.chargemap.items()) for _ in range(n)]
        )
        legs[t.inds[j]] = (ix.dual, parity)
    return site, lookup, legs, start


class GradedContraction(nn.Module):
    """A fixed virtual layout. Physical indices remain ordered graded legs."""

    pairs: torch.Tensor
    parity: torch.Tensor

    def __init__(self, tensors, reference, device):
        super().__init__()
        self.fixed_bytes = self.row_bytes = 0

        def keep(name, array):
            t = torch.as_tensor(np.ascontiguousarray(array), device=device)
            self.register_buffer(name, t, persistent=False)
            self.fixed_bytes += t.nbytes
            return name

        self.sites = []
        # Without AD, intermediate tensors die as soon as their parent
        # contracts. Track live elements plus temporary gathers and GEMMs.
        live = peak = 0
        parts = []
        for i, t in enumerate(tensors):
            site, lookup, legs, start = _graded_layout(t, reference)
            self.sites.append(
                (
                    site,
                    keep(f"idx{i}", np.maximum(abs(lookup) - 1, 0)),
                    keep(f"sign{i}", np.sign(lookup).astype(np.int8)),
                )
            )
            parts.append((legs, [site]))
            volume = prod(lookup.shape[1:])
            self.row_bytes += 128 * volume + 32 * start
            peak = max(peak, live + 6 * volume + start)
            live += volume

        self.steps = []
        for i, (li, ri) in enumerate(reference.path):
            left, lp = parts[li]
            right, rp = parts[ri]
            common = [k for k in left if k in right]
            free_l = [k for k in left if k not in right]
            free_r = [k for k in right if k not in left]
            pl = tuple(list(left).index(k) for k in free_l + common)
            pr = tuple(list(right).index(k) for k in common + free_r)
            # Contract [(bra), (ket)] pairs. The phase order of the second
            # string is reversed, its numerical contraction order is not.
            n = len(common)
            sl = _sign(
                list(left.values()),
                pl,
                [j for j in pl[len(free_l) :] if not list(left.values())[j][0]],
            )
            sr = _sign(list(right.values()), pr[:n][::-1] + pr[n:], ())
            sr = sr.transpose((*reversed(range(n)), *range(n, len(pr))))
            legs = {k: left[k] for k in free_l} | {k: right[k] for k in free_r}
            shape = tuple(len(v) for _, v in legs.values())
            size = prod(len(left[k][1]) for k in common)
            self.steps.append(
                (li, ri, pl, pr, keep(f"left{i}", sl), keep(f"right{i}", sr), size, shape)
            )
            for j in sorted((li, ri), reverse=True):
                parts.pop(j)
            parts.append((legs, lp + rp))
            self.row_bytes += 128 * (sl.size + sr.size + prod(shape))
            peak = max(peak, live + 2 * (sl.size + sr.size) + 3 * prod(shape))
            live += prod(shape) - sl.size - sr.size
        # At each merge the left physical string crossed all right virtual
        # legs. Even tensors give these the parity of the right physical
        # string. The net sign is the permutation from reversed leaf order.
        order = parts[0][1][::-1]
        swaps = [(a, b) for i, a in enumerate(order) for b in order[:i] if b > a]
        keep("pairs", np.asarray(swaps, dtype=np.int64).reshape(-1, 2))
        overhead = 48 * len(swaps) + 128 * len(tensors)
        self.row_bytes += overhead
        self.inference_row_bytes = 16 * peak + overhead

    def forward(self, arrays, x, exponent, corrections=None):
        terms = []
        for i, ((site, idx, sign), blocks) in enumerate(zip(self.sites, arrays, strict=True)):
            v = torch.cat([b.flatten() for b in blocks.values()])
            gather = getattr(self, idx)[x[:, site]]
            if corrections is None:
                selected = v[gather]
            else:
                selected = (v + corrections[i]).gather(1, gather.flatten(1)).reshape_as(gather)
            terms.append(rescale(selected * getattr(self, sign)[x[:, site]]))
            del selected, gather
        for li, ri, pl, pr, sl, sr, size, shape in self.steps:
            a, u = terms[li]
            b, v = terms[ri]
            a = a.permute(0, *(j + 1 for j in pl)) * getattr(self, sl)
            b = b.permute(0, *(j + 1 for j in pr)) * getattr(self, sr)
            c = torch.bmm(a.reshape(len(x), -1, size), b.reshape(len(x), size, -1))
            out, w = rescale(c.reshape(len(x), *shape))
            for j in sorted((li, ri), reverse=True):
                terms.pop(j)
            terms.append((out, u + v + w))
            del a, b, c
        value, scale = terms[0]
        if len(self.pairs):
            p = self.parity[torch.arange(x.shape[1], device=x.device), x]
            swaps = (p[:, self.pairs[:, 0]] & p[:, self.pairs[:, 1]]).sum(1)
            value = value * (1 - 2 * (swaps % 2))
        return value, scale + exponent


def graded_plan(tensors, reference, space, device, budget):
    """Use compact block parameters, bounding the dense virtual intermediates."""
    if any(
        not t.data.fermionic
        or t.data.dummy_modes
        or t.data.symmetry.parity(t.data.charge)
        or sum(k in reference.inds for k in t.inds) != 1
        or len(t.inds) < 2
        or len(set(t.inds)) != len(t.inds)
        for t in tensors
    ):
        return None
    if 32 * sum(prod(t.shape) for t in tensors) + 2 * reference.row_bytes > budget:
        return None
    plan = GradedContraction(tensors, reference, device)
    parity = torch.zeros((len(space.dims), max(space.dims)), dtype=torch.bool)
    for i, site in enumerate(space.charges):
        parity[i, : len(site)] = torch.tensor([q.is_fermion for q in site])
    plan.register_buffer("parity", parity.to(device), persistent=False)
    plan.fixed_bytes += parity.nbytes
    return plan if plan.fixed_bytes + plan.row_bytes <= budget else None
