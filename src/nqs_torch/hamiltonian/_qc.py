"""Slater–Condon rows for spatial and spin-orbital chemist integrals."""

from collections import defaultdict
from functools import cached_property
from itertools import combinations, product
from math import comb

import numpy as np
import torch
from numpy.typing import ArrayLike

from nqs_torch.hilbert import Q
from nqs_torch.hilbert._symmetry import _combine

from ._packed import PackedConnections, PaddedConnections
from ._qc_integrals import _general_integrals, _legacy_integrals, _numeric_array
from ._rows import Connections


def _charge_keys(charges, bits):
    """Intern complete mode charges and independently fused pair charges once."""
    mode_classes = {}
    mode_ids = np.empty(len(charges), dtype=np.int32)
    spin = np.arange(len(charges), dtype=np.int32) % bits
    for i, q in enumerate(charges):
        mode_ids[i] = mode_classes.setdefault((q, spin[i]), len(mode_classes))
    pair_ids = spin[:, None] + spin  # intrinsic spin sum in a spatial layout
    for k, axis in enumerate(charges[0]._axes):
        # Python integers also cover unselected axes and sums outside signed int64.
        values, index = np.unique(
            np.array([q.values[k] for q in charges], dtype=object), return_inverse=True
        )
        if len(values) == 1:
            continue
        (fused,) = _combine((values[:, None],), (values,), (axis.operation,), 1)
        _, component = np.unique(fused, return_inverse=True)
        component = component.reshape(fused.shape)[index[:, None], index]
        # Refine equality classes one axis at a time, with O(M²) live working storage.
        _, ids = np.unique(
            np.column_stack((pair_ids.ravel(), component.ravel())), axis=0, return_inverse=True
        )
        pair_ids = ids.reshape(pair_ids.shape).astype(np.int32)
    return mode_ids, pair_ids


def _single_templates(h, mode_ids, antisym):
    """Compile charge-conserving singles and their spectator fields."""
    m = len(h)
    modes = np.arange(m)
    i, a = np.nonzero((modes[:, None] != modes) & (mode_ids[:, None] == mode_ids))
    # Excitations are generated from an input bra. Conjugate the ket-bra integrals.
    f = antisym(a[:, None], modes, i[:, None], modes).conj()
    single = h[a, i].conj()
    use = (single != 0) | (f != 0).any(axis=1)
    i, a, f, single = i[use], a[use], f[use], single[use]
    return np.stack((i, a), axis=1), f.T, single


def _double_templates(pair_ids, antisym):
    """Yield one canonical bra source pair and its nonzero, disjoint ket pairs."""
    buckets = defaultdict(list)
    for p, q in combinations(range(len(pair_ids)), 2):
        buckets[pair_ids[p, q]].append((p, q))
    for pairs in buckets.values():
        a, b = np.array(pairs, dtype=np.int64).T
        # Bound the integral gather to 32K pair products or one source row.
        step = max(1, (1 << 15) // len(pairs))
        for start in range(0, len(pairs), step):
            i, j = a[start : start + step, None], b[start : start + step, None]
            value = antisym(a, b, i, j).conj()
            valid = (value != 0) & (a != i) & (a != j) & (b != i) & (b != j)
            for row, mask in enumerate(valid):
                keep = np.flatnonzero(mask)
                if keep.size:
                    yield *pairs[start + row], a[keep], b[keep], value[row, keep]


def _global_doubles(pair_ids, antisym, np_dtype):
    doubles, weights = [], []
    for i, j, a, b, value in _double_templates(pair_ids, antisym):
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

    dtype: torch.dtype
    constant: float
    forbidden_count: int
    forbidden_max: float
    fixed_spinors: int | None
    fixed_sz: tuple[int, int] | None
    permutation_roundoff: tuple[int, float] | None

    def __init__(
        self,
        h1e: ArrayLike,
        g2e: ArrayLike,
        ecore: ArrayLike,
        bits: int,
        ne: int | None,
        ms2: int | None,
        *,
        irreps: tuple[tuple[int, ...], ...] | None,
        charges: tuple[Q, ...] | None,
    ) -> None:
        self.bits = bits
        spin_resolved = self.bits == 2
        off = _numeric_array(ecore, "ecore")
        if off.shape != ():
            raise ValueError("ecore must be scalar")
        self.constant = float(off)
        self.permutation_roundoff = None
        if irreps is None:
            mode_ids, pair_ids = _charge_keys(charges, bits)
            h, coulomb, self.forbidden_count, self.forbidden_max, self.permutation_roundoff = (
                _general_integrals(h1e, g2e, bits, charges, mode_ids, pair_ids)
            )
        else:
            h, coulomb, pg, self.forbidden_count, self.forbidden_max = _legacy_integrals(
                h1e, g2e, irreps, spin_resolved
            )
            # These are physical XOR labels, before encoding either equality table.
            spin = np.arange(len(pg), dtype=np.int32) % bits
            mode_ids = pg + 8 * spin
            pair_ids = (pg[:, None] ^ pg) + 8 * (spin[:, None] + spin)
        modes = np.arange(len(h))

        def direct(a, i, b, j):
            value = coulomb(a, i, b, j)
            if spin_resolved:
                value = value * ((a & 1) == (i & 1)) * ((b & 1) == (j & 1))
            return value

        def antisym(a, b, i, j):
            return direct(a, i, b, j) - direct(a, j, b, i)

        diagonal = np.real(h.diagonal())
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
        self._integrals = h, direct, mode_ids, pair_ids, antisym
        self._diagonal = self._as_tensors(diagonal, np.real(interaction))
        self._devices = {}

    @cached_property
    def _singles(self):
        h, _, mode_ids, _, antisym = self._integrals
        m = len(h)
        if self.fixed_spinors is None:
            singles, f, single = _single_templates(h, mode_ids, antisym)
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
        h, _, _, pair_ids, antisym = self._integrals
        dtype = np.complex128 if self.dtype == torch.complex128 else np.float64
        if self.fixed_spinors is None:
            return self._as_tensors(*_global_doubles(pair_ids, antisym, dtype))
        ne, m = self.fixed_spinors, len(h)
        double = np.array(
            [i + v for i, v in product(combinations(range(ne), 2), combinations(range(ne, m), 2))],
            dtype=np.int64,
        ).reshape(-1, 4)
        hi, lo = np.tril_indices(m, k=-1)
        weight = antisym(lo[:, None], hi[:, None], lo, hi).conj()
        return self._as_tensors(double, weight.astype(dtype))

    @property
    def n_singles(self) -> int:
        return len(self._singles[2])

    @property
    def n_doubles(self) -> int:
        return len(self._doubles[0])

    @property
    def slot_count(self) -> int:
        return self.n_singles + self.n_doubles

    @cached_property
    def row_capacity(self) -> int:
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
        if (self.fixed_sz is None and self.fixed_spinors is None) or len(self._integrals[0]) > 192:
            return None
        from ._qc_occupations import OccupationTemplates

        h, direct, mode_ids, pair_ids, _ = self._integrals
        populations = self.fixed_sz if self.bits == 2 else (self.fixed_spinors, 0)
        assert populations is not None
        na, nb = populations
        return OccupationTemplates(
            len(h) // self.bits, na, nb, self.bits, h, direct, mode_ids, pair_ids, self.constant
        )

    def packed(
        self, x: torch.Tensor, nvidia: bool, *, padded: bool = False
    ) -> tuple[torch.Tensor, PackedConnections | PaddedConnections] | None:
        """Dispatch packed fixed-occupation rows with multiword support on NVIDIA."""
        if not nvidia and x.shape[1] * self.bits > 64:
            return None
        if self.logical is None or not self.logical.supports(x.device, nvidia):
            return None
        return self.logical.rows(x, nvidia, padded=padded)

    def rows(self, x: torch.Tensor) -> Connections:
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
