"""Slater–Condon rows for spatial and spin-orbital chemist integrals."""

from collections import defaultdict
from functools import cached_property
from itertools import combinations, product
from math import comb

import numpy as np
import torch

from ._rows import Connections

# Roundoff policy for declared PG and permutation symmetry, in Hartree.
_INTEGRAL_ATOL = 1e-12


def _numeric_array(value, label, *, complex_ok=False):
    value = np.asarray(value)
    if value.dtype.kind not in ("iufc" if complex_ok else "iuf"):
        raise TypeError(
            f"{label} must be a {'real or complex' if complex_ok else 'real'} numeric array"
        )
    dtype = np.complex128 if np.iscomplexobj(value) else np.float64
    value = np.array(value, dtype=dtype, order="C", copy=True)
    if not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite in {np.dtype(dtype).name}")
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


def _eri_pairs(g, n, p, q, orb, other=None):
    """Audit the supplied layout and canonicalize it to symmetric spatial pairs."""
    k = len(p)
    irrep = orb[p] ^ orb[q]
    right = irrep if other is None else other[p] ^ other[q]
    forbidden = irrep[:, None] != right
    if g.shape == (n,) * 4:
        full = orb[:, None] ^ orb
        full_right = full if other is None else other[:, None] ^ other
        stats = _forbidden_stats(g, full[:, :, None, None] != full_right[None, None, :, :])
        for partner in (g.swapaxes(0, 1), g.swapaxes(2, 3)):
            _check_symmetry(g, partner, "g2e")
        if other is None:
            _check_symmetry(g, g.transpose(2, 3, 0, 1), "g2e")
        for axis in (0, 2):
            g = g + 0.5 * (g.swapaxes(axis, axis + 1) - g)
        g = g[p[:, None], q[:, None], p, q]
    elif other is None and g.shape == (k * (k + 1) // 2,):
        stats = _forbidden_stats(g, forbidden[np.tril_indices(k)])
        pairs = np.arange(k)
        g = g[_pair(pairs[:, None], pairs)]
    elif g.shape == (k, k):
        stats = _forbidden_stats(g, forbidden)
    else:
        layouts = f"s1 {(n,) * 4} or s4 {(k, k)}"
        if other is None:
            layouts += f" or s8 {(k * (k + 1) // 2,)}"
        raise ValueError(f"g2e must be {layouts}")
    if other is None:
        g = _symmetrize(g, "g2e")
    g[forbidden] = 0
    return g, stats


def _prepare_integrals(h1e, g2e, irreps, restricted_spin):
    """Return the spin-mode one-body matrix, a Coulomb lookup, and PG statistics."""
    n = len(irreps[0])
    unrestricted = restricted_spin and np.ndim(h1e) == 3
    h = _numeric_array(h1e, "h1e", complex_ok=not restricted_spin)
    expected = (2, n, n) if unrestricted else (n, n)
    if h.shape != expected:
        raise ValueError(f"h1e must have shape {expected}")
    mode_pg = np.stack(irreps, axis=1).flatten()
    if unrestricted:
        spin = np.arange(2 * n) & 1
        site = np.arange(2 * n) >> 1
        h = h[spin[:, None], site[:, None], site] * (spin[:, None] == spin)
    elif restricted_spin:
        h = np.kron(h, np.eye(2))

    forbidden_h = mode_pg[:, None] != mode_pg
    h_stats = _forbidden_stats(h, forbidden_h)
    if np.iscomplexobj(h):
        _check_symmetry(h, h.T.conj(), "h1e")
        h = h + 0.5 * (h.T.conj() - h)
    else:
        h = _symmetrize(h, "h1e")
    h[forbidden_h] = 0

    p, q = np.tril_indices(n)
    alpha = np.asarray(irreps[0])
    if unrestricted:
        beta = np.asarray(irreps[1])
        if (
            not isinstance(g2e, (tuple, list, np.ndarray))
            or (isinstance(g2e, np.ndarray) and not g2e.ndim)
            or len(g2e) != 3
        ):
            raise ValueError("unrestricted g2e must contain (aa, ab, bb)")
        aa, ab, bb = (_numeric_array(x, "g2e") for x in g2e)
        aa, sa = _eri_pairs(aa, n, p, q, alpha)
        ab, sx = _eri_pairs(ab, n, p, q, alpha, other=beta)
        bb, sb = _eri_pairs(bb, n, p, q, beta)
        g_stats = (sa, sx, sb)
        blocks = np.stack((np.stack((aa, ab)), np.stack((ab.T, bb))))

        def coulomb(a, i, b, j):
            return blocks[a & 1, b & 1, _pair(a >> 1, i >> 1), _pair(b >> 1, j >> 1)]

    else:
        g = _numeric_array(g2e, "g2e", complex_ok=not restricted_spin)
        if np.iscomplexobj(g):
            if g.shape != (n,) * 4:
                raise ValueError("complex spin-orbital g2e must be a full s1 tensor")
            swap = (2, 3, 0, 1)
            adjoint = (1, 0, 3, 2)
            _check_symmetry(g, g.transpose(swap), "g2e")
            _check_symmetry(g, g.transpose(adjoint).conj(), "g2e")
            g = g + 0.5 * (g.transpose(swap) - g)
            g = g + 0.5 * (g.transpose(adjoint).conj() - g)
            gamma = alpha[:, None] ^ alpha
            forbidden = gamma[:, :, None, None] != gamma
            g_stats = (_forbidden_stats(g, forbidden),)
            g[forbidden] = 0

            def coulomb(a, i, b, j):
                return g[a, i, b, j]

        else:
            g, stats = _eri_pairs(g, n, p, q, alpha)
            g_stats = (stats,)
            shift = int(restricted_spin)

            def coulomb(a, i, b, j):
                return g[_pair(a >> shift, i >> shift), _pair(b >> shift, j >> shift)]

    def direct(a, i, b, j):
        value = coulomb(a, i, b, j)
        if restricted_spin:
            value = value * ((a & 1) == (i & 1)) * ((b & 1) == (j & 1))
        return value

    stats = (h_stats, *g_stats)
    maximum = max(value for _, value in stats)
    if maximum > _INTEGRAL_ATOL:
        raise ValueError(f"PG-forbidden integral {maximum:.6g} Eh exceeds 1e-12 Eh")
    return h, direct, mode_pg, sum(count for count, _ in stats), maximum


def _single_templates(h, spin, mode_pg, antisym):
    """Compile spin/PG-conserving singles and their spectator fields."""
    m = len(h)
    modes = np.arange(m)
    i, a = np.nonzero(
        (modes[:, None] != modes) & (spin[:, None] == spin) & (mode_pg[:, None] == mode_pg)
    )
    # Excitations are generated from an input bra. Conjugate the ket-bra integrals.
    f = antisym(a[:, None], modes, i[:, None], modes).conj()
    single = h[a, i].conj()
    use = (single != 0) | (f != 0).any(axis=1)
    i, a, f, single = i[use], a[use], f[use], single[use]
    return np.stack((i, a), axis=1), f.T, single


def _double_templates(spin, mode_pg, antisym):
    """Yield one canonical bra source pair and its nonzero, disjoint ket pairs."""
    buckets = defaultdict(list)
    for p, q in combinations(range(len(spin)), 2):
        buckets[(spin[p] + spin[q], mode_pg[p] ^ mode_pg[q])].append((p, q))
    for pairs in buckets.values():
        a, b = np.array(pairs, dtype=np.int64).T
        # Work one source pair at a time, with no dense spin-orbital ERI.
        for i, j in pairs:
            valid = (a != i) & (a != j) & (b != i) & (b != j)
            target_a, target_b = a[valid], b[valid]
            value = antisym(target_a, target_b, i, j).conj()
            nonzero = value != 0
            keep_a, keep_b = target_a[nonzero], target_b[nonzero]
            if len(keep_a):
                yield i, j, keep_a, keep_b, value[nonzero]


def _global_doubles(spin, mode_pg, antisym, np_dtype):
    doubles, weights = [], []
    for i, j, a, b, value in _double_templates(spin, mode_pg, antisym):
        doubles.append(np.stack((np.full_like(a, i), np.full_like(a, j), a, b), axis=1))
        weights.append(value)
    double = np.concatenate(doubles) if doubles else np.empty((0, 4), dtype=np.int64)
    weight = np.concatenate(weights) if weights else np.empty(0, dtype=np_dtype)
    return double, weight


def _double_sign(i, j, a, b, pi, pj, pa, pb):
    # In an interleaved bra, annihilate i then j and create b then a.
    after_removal = (i < a).to(i.dtype) + (i < b) + (j < a) + (j < b)
    return 1 - 2 * ((pi + pj + pa + pb - 1 - after_removal) & 1)


class MolecularRows:
    """Immutable excitation metadata with lazy per-device tensor tables."""

    hermitian = True
    possible_leak = None

    def __init__(self, h1e, g2e, ecore, irreps, ne, ms2):
        self.bits = len(irreps)
        spin_resolved = self.bits == 2
        off = _numeric_array(ecore, "ecore")
        if off.shape != ():
            raise ValueError("ecore must be scalar")
        self.constant = float(off)
        h, direct, mode_pg, self.forbidden_count, self.forbidden_max = _prepare_integrals(
            h1e, g2e, irreps, spin_resolved
        )
        m = len(h)
        modes = np.arange(m)
        spin = modes & 1 if spin_resolved else np.zeros(m, dtype=np.int64)

        def antisym(a, b, i, j):
            return direct(a, i, b, j) - direct(a, j, b, i)

        diagonal = h.diagonal().real
        interaction = antisym(modes[:, None], modes, modes[:, None], modes)
        np_dtype = np.result_type(h, interaction)
        self.dtype = torch.complex128 if np_dtype.kind == "c" else torch.float64

        self.ne = ne
        self.fixed_spinors = ne if not spin_resolved else None
        self.fixed_sz = (
            ((ne + ms2) // 2, (ne - ms2) // 2)
            if (spin_resolved and ne is not None and ms2 is not None)
            else None
        )
        self._integrals = h, direct, mode_pg, spin, antisym
        self._diagonal = self._as_tensors(diagonal.real, interaction.real)
        self._devices = {}

    @cached_property
    def _singles(self):
        h, _, mode_pg, spin, antisym = self._integrals
        m = len(h)
        if self.fixed_spinors is None:
            singles, f, single = _single_templates(h, spin, mode_pg, antisym)
        else:
            ne = self.fixed_spinors
            singles = np.array(list(product(range(ne), range(ne, m))), dtype=np.int64)
            singles = singles.reshape(-1, 2)
            # Dense integral lookups, but each row enumerates only occupied-to-vacant excitations.
            modes = np.arange(m)
            a, i, k = modes[:, None, None], modes[None, :, None], modes[None, None, :]
            f = antisym(a, k, i, k).conj()
            single = h.conj()
        dtype = np.complex128 if self.dtype == torch.complex128 else np.float64
        return (*self._diagonal, *self._as_tensors(singles, f.astype(dtype), single.astype(dtype)))

    @staticmethod
    def _as_tensors(*arrays):
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in arrays)

    @cached_property
    def _doubles(self):
        h, _, mode_pg, spin, antisym = self._integrals
        dtype = np.complex128 if self.dtype == torch.complex128 else np.float64
        if self.fixed_spinors is None:
            return self._as_tensors(*_global_doubles(spin, mode_pg, antisym, dtype))
        ne, m = self.fixed_spinors, len(h)
        double = np.array(
            [i + v for i, v in product(combinations(range(ne), 2), combinations(range(ne, m), 2))],
            dtype=np.int64,
        ).reshape(-1, 4)
        hi, lo = np.tril_indices(m, k=-1)
        weight = antisym(lo[:, None], hi[:, None], lo, hi).conj()
        return self._as_tensors(double, weight.astype(dtype))

    @property
    def n_singles(self):
        return len(self._singles[2])

    @property
    def n_doubles(self):
        return len(self._doubles[0])

    @property
    def slot_count(self):
        return self.n_singles + self.n_doubles

    @cached_property
    def row_capacity(self):
        if self.fixed_sz is None:
            return self.slot_count
        na, nb = self.fixed_sz
        n = len(self._singles[0]) // 2
        va, vb = n - na, n - nb
        max_singles = na * va + nb * vb
        max_doubles = comb(na, 2) * comb(va, 2) + comb(nb, 2) * comb(vb, 2) + na * nb * va * vb
        return min(self.n_singles, max_singles) + min(self.n_doubles, max_doubles)

    @cached_property
    def logical(self):
        if (self.fixed_sz is None and self.fixed_spinors is None) or len(self._integrals[0]) > 128:
            return None
        from ._qc_occupations import OccupationTemplates

        h, direct, mode_pg, _, _ = self._integrals
        na, nb = self.fixed_sz if self.bits == 2 else (self.fixed_spinors, 0)
        return OccupationTemplates(
            len(h) // self.bits, na, nb, self.bits, h, direct, mode_pg, self.constant
        )

    def packed(self, x, nvidia, *, padded=False):
        """Dispatch packed fixed-occupation rows, with two-word support on NVIDIA."""
        if not nvidia and x.shape[1] * self.bits > 64:
            return None
        if self.logical is None or not self.logical.supports(x.device, nvidia):
            return None
        return self.logical.rows(x, nvidia, padded=padded)

    def rows(self, x):
        """Compact only legal nonzero connections and unpack just the emitted configurations."""
        if x.device not in self._devices:
            self._devices[x.device] = tuple(
                a.to(x.device) for a in (*self._singles, *self._doubles)
            )
        h, j_k, single, f, single_h, double, double_v = self._devices[x.device]

        occupied = torch.stack((x & 1, x >> 1), dim=-1).flatten(1) if self.bits == 2 else x
        number = occupied.to(torch.float64)
        diagonal = (number @ h + 0.5 * ((number @ j_k) * number).sum(1) + self.constant).to(
            self.dtype
        )
        if not len(x) or not self.slot_count:
            return Connections(diagonal, x.new_zeros(len(x) + 1), x[:0], diagonal[:0])
        prefix = occupied.cumsum(1) - occupied
        slots = torch.empty((len(x), self.slot_count), device=x.device, dtype=self.dtype)

        order = None
        if self.fixed_spinors is None:
            i, a = single.unbind(1)
            allowed = (occupied[:, i] != 0) & (occupied[:, a] == 0)
            parity = (prefix[:, i] + prefix[:, a] - (i < a).to(x.dtype)) & 1
            slots[:, : self.n_singles] = (
                (number.to(self.dtype) @ f + single_h) * (1 - 2 * parity) * allowed
            )

            i, j, a, b = double.unbind(1)
            allowed = (
                (occupied[:, i] != 0)
                & (occupied[:, j] != 0)
                & (occupied[:, a] == 0)
                & (occupied[:, b] == 0)
            )
            sign = _double_sign(i, j, a, b, prefix[:, i], prefix[:, j], prefix[:, a], prefix[:, b])
            slots[:, self.n_singles :] = double_v * sign * allowed

        else:
            order = (torch.arange(x.shape[1], device=x.device) - occupied * x.shape[1]).argsort(1)
            self._fixed_spinor_values(slots, prefix, order, single, f, single_h, double, double_v)

        bra, slot = slots.nonzero(as_tuple=True)
        offsets = torch.cat((x.new_zeros(1), (slots != 0).sum(1).cumsum(0)))
        # Fold all excitation bit flips into the selected local site IDs.
        empty = single.new_zeros((len(single), 2))
        flips = torch.cat((torch.cat((single, empty), dim=1), double), dim=0)[slot]
        if order is not None:
            flips = order[bra[:, None], flips]
        states = x[bra]
        for k, mode in enumerate(flips.unbind(1)):
            bit = 1 << (mode % self.bits)
            if k >= 2:
                bit *= slot >= self.n_singles
            states[torch.arange(len(slot), device=x.device), mode // self.bits] ^= bit
        return Connections(diagonal, offsets, states, slots[bra, slot])

    def _fixed_spinor_values(self, slots, prefix, order, singles, f, h, doubles, weight):
        """Fill a fixed-N spinor row from ordered occupied and virtual orbitals."""
        i, a = order[:, singles].unbind(2)
        spectators = order[:, None, : self.fixed_spinors]
        field = f[a[..., None], i[..., None], spectators].sum(dim=2)
        parity = (prefix.gather(1, i) + prefix.gather(1, a) - (i < a).to(i.dtype)) & 1
        slots[:, : self.n_singles] = (h[a, i] + field) * (1 - 2 * parity)

        i, j, a, b = order[:, doubles].unbind(2)
        ket = b * (b - 1) // 2 + a
        bra = j * (j - 1) // 2 + i
        sign = _double_sign(i, j, a, b, *(prefix.gather(1, k) for k in (i, j, a, b)))
        slots[:, self.n_singles :] = weight[ket, bra] * sign
