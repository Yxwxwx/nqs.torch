"""Lower signed binary transitions to a common predicate, flip and parity table."""

from functools import lru_cache
from itertools import product

import numpy as np
import torch

from ._packed import PackedConnections, unpack
from ._proposal import ConnectionEvents


@lru_cache(maxsize=256)
def _factor(target, weight):
    """Recognize an entire local truth table, including zero entries."""
    dim = len(weight)
    active = [i for i, w in enumerate(weight) if w]
    if not active:
        return None
    origin = active[0]
    flip = origin ^ target[origin]
    mask = dim - 1
    for i in active:
        mask &= ~(i ^ origin)
        if target[i] != i ^ flip:
            return None
    pattern = origin & mask
    if len(active) != 1 << (dim - 1 - mask).bit_count():
        return None
    for sign, scale in product(range(dim), (1, -1)):
        if all(weight[i] == scale * (-1) ** ((sign & i).bit_count()) for i in active):
            return mask, pattern, flip, sign, scale
    return None


def _compile(plan, bits):
    parity = [_factor(tuple(range(len(p))), tuple(p)) for p in plan._parities]
    masks = np.zeros((4, plan.row_capacity), dtype=np.uint64)
    coeffs = np.empty(plan.row_capacity, dtype=np.float64)
    # Most products reuse the same few local operators. Match each table once.
    cursor = 0
    for sites, targets, weights, coeff, inactive in plan._groups:
        for j, factors in enumerate(sites):
            fields = [0, 0, 0, 0]
            scale = coeff[j]
            for k, site in enumerate(factors):
                factor = _factor(tuple(targets[j, k].tolist()), tuple(weights[j, k].tolist()))
                if factor is None:
                    return None
                for a in range(4):
                    fields[a] |= factor[a] << (bits * int(site))
                scale *= factor[4]
            for site in inactive[j]:
                factor = parity[site]
                if factor is None:
                    return None
                fields[3] |= factor[3] << (bits * int(site))
                scale *= factor[4]
            masks[:, cursor] = fields
            coeffs[cursor] = scale
            cursor += 1
    return masks.view(np.int64), coeffs


def path_masks(plan, device):
    """Lower only fixed-width real signed permutations. Keep all other rows portable."""
    if (
        plan.dtype != torch.float64
        or plan.row_capacity < 32
        or len(set(plan._dims)) != 1
        or plan.max_width not in (2, 4)
    ):
        return None
    bits = plan.max_width.bit_length() - 1
    if bits * len(plan._dims) > 64:
        return None
    key = ("masks", device)
    if key not in plan._cache:
        table = _compile(plan, bits)
        plan._cache[key] = None if table is None else PathMasks(bits, table, device)
    return plan._cache[key]


class PathMasks:
    def __init__(self, bits, table, device):
        self.bits = bits
        self.masks, self.coeffs = (torch.as_tensor(a, device=device) for a in table)

    def evaluate(self, x, slots=None):
        from .._kernels.triton.hamiltonian.packed import pack_cuda
        from .._kernels.triton.hamiltonian.paths import evaluate

        centers = pack_cuda(x, self.bits)
        keys, values = evaluate(centers, self.masks, self.coeffs, slots)
        return centers, keys, values

    def compact(self, x, centers, keys, values, log_p=None):
        row, col = torch.where((values != 0) & (keys != centers[:, None]))
        states = unpack(keys[row, col], x.shape[1], self.bits)
        return ConnectionEvents(
            row, states, values[row, col], None if log_p is None else log_p[row, col]
        )

    def rows(self, x, constant):
        from .._kernels.triton.hamiltonian.paths import reverse_sites

        # Coalesce equal kets before thresholding. Lexicographic ordering preserves
        # the portable provider's seeded draws, even for nonadjacent sites.
        centers, keys, values = self.evaluate(x)
        changed = keys != centers[:, None]
        diagonal = constant + torch.where(changed, 0, values).sum(1)
        row, col = torch.where(changed & (values != 0))
        width = self.bits * x.shape[1]
        lex = reverse_sites(keys[row, col], width, self.bits)
        address = (row << width) | (lex.long() & ((1 << width) - 1))
        unique, inverse = torch.unique(address, return_inverse=True)
        weights = diagonal.new_zeros(len(unique)).index_add_(0, inverse, values[row, col])
        keep = (weights != 0).nonzero().flatten()
        unique = unique[keep]
        boundaries = torch.arange(len(x) + 1, device=x.device) << width
        offsets = torch.searchsorted(unique, boundaries)
        targets = reverse_sites(unique.to(centers.dtype), width, self.bits)
        return centers, PackedConnections(diagonal, offsets, targets, weights[keep])
