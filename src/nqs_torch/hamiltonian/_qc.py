"""Slater–Condon rows for real chemist integrals in the interleaved Fock basis."""

from collections import defaultdict
from itertools import combinations
from math import comb

import numpy as np
import torch

from ._rows import Connections

# Roundoff policy for declared PG and permutation symmetry, in Hartree.
_INTEGRAL_ATOL = 1e-12


def _real_array(value, label):
    value = np.asarray(value)
    if value.dtype.kind not in "iuf":
        raise TypeError(f"{label} must be a real numeric array")
    value = np.array(value, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite in float64")
    return value


def _pair(a, b):
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    return hi * (hi + 1) // 2 + lo


def _check_symmetry(left, right, name):
    if not np.allclose(left, right, rtol=0, atol=_INTEGRAL_ATOL):
        raise ValueError(f"{name} violates integral permutation symmetry (1e-12 Eh)")


def _symmetrize(a, name):
    _check_symmetry(a, a.T, name)
    i, j = np.tril_indices(len(a), k=-1)
    lower, upper = a[i, j], a[j, i]
    # Averaging the difference preserves equal subnormals and large finite values.
    a[i, j] = a[j, i] = lower + 0.5 * (upper - lower)
    return a


def _forbidden_stats(array, mask):
    bad = array[mask]
    return int(np.count_nonzero(bad)), float(abs(bad).max(initial=0))


def _eri_pairs(g, n, p, q, orb):
    """Audit the supplied layout and canonicalize it to symmetric spatial pairs."""
    k = len(p)
    irrep = orb[p] ^ orb[q]
    forbidden = irrep[:, None] != irrep
    if g.shape == (n,) * 4:
        full = orb[:, None] ^ orb
        stats = _forbidden_stats(g, full[:, :, None, None] != full[None, None, :, :])
        for other in (g.swapaxes(0, 1), g.swapaxes(2, 3), g.transpose(2, 3, 0, 1)):
            _check_symmetry(g, other, "g2e")
        g = g[p[:, None], q[:, None], p, q]
    elif g.shape == (k * (k + 1) // 2,):
        stats = _forbidden_stats(g, forbidden[np.tril_indices(k)])
        pairs = np.arange(k)
        g = g[_pair(pairs[:, None], pairs)]
    elif g.shape == (k, k):
        stats = _forbidden_stats(g, forbidden)
    else:
        raise ValueError(f"g2e must be s1 {(n,) * 4}, s4 {(k, k)} or s8 {(k * (k + 1) // 2,)}")
    g = _symmetrize(g, "g2e")
    g[forbidden] = 0
    return g, stats


class MolecularRows:
    """Immutable excitation metadata with lazy per-device tensor tables."""

    dtype = torch.float64
    hermitian = True
    possible_leak = None

    def __init__(self, h1e, g2e, ecore, irreps, ne, ms2):
        n = len(irreps)
        h = _real_array(h1e, "h1e")
        g = _real_array(g2e, "g2e")
        off = _real_array(ecore, "ecore")
        if h.shape != (n, n) or off.shape != ():
            raise ValueError(f"h1e must have shape {(n, n)} and ecore must be scalar")
        self.constant = float(off)
        p, q = np.tril_indices(n)
        orb = np.asarray(irreps, dtype=np.int64)
        forbidden_h = orb[:, None] != orb
        n_h_bad, max_h_bad = _forbidden_stats(h, forbidden_h)
        g, (n_g_bad, max_g_bad) = _eri_pairs(g, n, p, q, orb)
        self.forbidden_count = n_h_bad + n_g_bad
        self.forbidden_max = max(max_h_bad, max_g_bad)
        if self.forbidden_max > _INTEGRAL_ATOL:
            raise ValueError(f"PG-forbidden integral {self.forbidden_max:.6g} Eh exceeds 1e-12 Eh")
        h = _symmetrize(h, "h1e")
        h[forbidden_h] = 0

        m = 2 * n
        modes = np.arange(m)
        mode_pg = orb[modes // 2]

        def eri(a, i, b, j):
            return g[_pair(a // 2, i // 2), _pair(b // 2, j // 2)]

        def antisym(a, b, i, j):
            return eri(a, i, b, j) * ((a % 2 == i % 2) & (b % 2 == j % 2)) - eri(a, j, b, i) * (
                (a % 2 == j % 2) & (b % 2 == i % 2)
            )

        diagonal = h.diagonal()[modes // 2]
        interaction = antisym(modes[:, None], modes, modes[:, None], modes)

        i, a = np.nonzero(
            (modes[:, None] != modes)
            & (modes[:, None] % 2 == modes % 2)
            & (mode_pg[:, None] == mode_pg)
        )
        f = antisym(a[:, None], modes, i[:, None], modes)
        single = h[a // 2, i // 2]
        use = (single != 0) | (f != 0).any(axis=1)
        i, a, f, single = i[use], a[use], f[use], single[use]
        singles = np.stack((i, a), axis=1)

        buckets = defaultdict(list)
        for p, q in combinations(range(m), 2):
            buckets[((p & 1) + (q & 1), mode_pg[p] ^ mode_pg[q])].append((p, q))
        doubles, weights = [], []
        for pairs in buckets.values():
            a, b = np.array(pairs, dtype=np.int64).T
            # Work one source pair at a time, with no dense spin-orbital ERI.
            for i, j in pairs:
                valid = (a != i) & (a != j) & (b != i) & (b != j)
                target_a, target_b = a[valid], b[valid]
                value = antisym(target_a, target_b, i, j)
                nonzero = value != 0
                keep_a, keep_b = target_a[nonzero], target_b[nonzero]
                if len(keep_a):
                    doubles.append(
                        np.stack(
                            (np.full_like(keep_a, i), np.full_like(keep_a, j), keep_a, keep_b),
                            axis=1,
                        )
                    )
                    weights.append(value[nonzero])

        double = np.concatenate(doubles) if doubles else np.empty((0, 4), dtype=np.int64)
        weight = np.concatenate(weights) if weights else np.empty(0, dtype=np.float64)
        self.n_singles, self.n_doubles = len(singles), len(double)
        self.slot_count = self.n_singles + self.n_doubles
        self.row_capacity = self.slot_count
        if ne is not None and ms2 is not None:
            na, nb = (ne + ms2) // 2, (ne - ms2) // 2
            va, vb = n - na, n - nb
            max_singles = na * va + nb * vb
            max_doubles = comb(na, 2) * comb(va, 2) + comb(nb, 2) * comb(vb, 2) + na * nb * va * vb
            self.row_capacity = min(self.n_singles, max_singles) + min(self.n_doubles, max_doubles)
        self._data = tuple(
            torch.from_numpy(np.ascontiguousarray(a))
            for a in (diagonal, interaction, singles, f.T, single, double, weight)
        )
        self._devices = {torch.device("cpu"): self._data}
        self.logical = None
        # Keep the single-word fast path through 32 spatial orbitals.
        if m <= 64 and ne is not None and ms2 is not None:
            from ._qc_occupations import OccupationTemplates

            self.logical = OccupationTemplates(n, na, nb, h, eri, orb, self.constant)

    def packed(self, x, nvidia, *, padded=False):
        """Dispatch fixed-spin sectors that fit in a single interleaved word."""
        if self.logical is None or not self.logical.supports(x.device, nvidia):
            return None
        return self.logical.rows(x, nvidia, padded=padded)

    def rows(self, x):
        """Compact only legal nonzero connections and unpack just the emitted configurations."""
        if x.device not in self._devices:
            self._devices[x.device] = tuple(a.to(x.device) for a in self._data)
        h, j_k, single, f, single_h, double, double_v = self._devices[x.device]

        occupied = torch.stack((x & 1, x >> 1), dim=-1).flatten(1)
        number = occupied.to(self.dtype)
        diagonal = number @ h + 0.5 * ((number @ j_k) * number).sum(1) + self.constant
        if not len(x) or not self.slot_count:
            return Connections(diagonal, x.new_zeros(len(x) + 1), x[:0], diagonal[:0])
        prefix = occupied.cumsum(1) - occupied
        slots = torch.empty((len(x), self.slot_count), device=x.device, dtype=self.dtype)

        i, a = single.unbind(1)
        allowed = (occupied[:, i] != 0) & (occupied[:, a] == 0)
        parity = (prefix[:, i] + prefix[:, a] - (i < a).to(x.dtype)) & 1
        slots[:, : self.n_singles] = (number @ f + single_h) * (1 - 2 * parity) * allowed

        i, j, a, b = double.unbind(1)
        allowed = (
            (occupied[:, i] != 0)
            & (occupied[:, j] != 0)
            & (occupied[:, a] == 0)
            & (occupied[:, b] == 0)
        )
        # Annihilate i then j and create b then a. Prefixes are from the original bra.
        after_removal = (i < a).to(x.dtype) + (i < b) + (j < a) + (j < b)
        parity = (prefix[:, i] + prefix[:, j] + prefix[:, a] + prefix[:, b] - 1 - after_removal) & 1
        slots[:, self.n_singles :] = double_v * (1 - 2 * parity) * allowed

        bra, slot = slots.nonzero(as_tuple=True)
        offsets = torch.cat((x.new_zeros(1), (slots != 0).sum(1).cumsum(0)))
        # Fold all excitation bit flips into the selected local site IDs.
        empty = single.new_zeros((len(single), 2))
        flips = torch.cat((torch.cat((single, empty), dim=1), double), dim=0)[slot]
        states = x[bra]
        for k, mode in enumerate(flips.unbind(1)):
            bit = 1 << (mode & 1)
            if k >= 2:
                bit *= slot >= self.n_singles
            states[torch.arange(len(slot), device=x.device), mode >> 1] ^= bit
        return Connections(diagonal, offsets, states, slots[bra, slot])
