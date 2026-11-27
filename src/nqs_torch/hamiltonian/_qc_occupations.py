"""Occupied/virtual orbital templates for fixed-spin, packed molecular rows."""

from itertools import combinations, product

import numpy as np
import torch

from .._dispatch import TRITON_COMPACT_MAX_SLOTS
from ._packed import PackedConnections, PaddedConnections, compact_cpu, compact_torch, pack_cpu


class OccupationTemplates:
    """Templates index each bra's occupied and virtual lists, sorted within each spin."""

    def __init__(self, n, na, nb, h, eri, orbital_sym, ecore):
        self.n, self.na, self.nb = n, na, nb
        occupied = (range(na), range(n, n + nb))
        vacant = (range(na, n), range(n + nb, 2 * n))
        single = [pair for p, q in zip(occupied, vacant) for pair in product(p, q)]
        double = [
            (*i, *a)
            for p, q in zip(occupied, vacant)
            for i in combinations(p, 2)
            for a in combinations(q, 2)
        ]
        double += [(i, j, a, b) for i, j in product(*occupied) for a, b in product(*vacant)]
        singles = np.asarray(single, dtype=np.int32).reshape(-1, 2)
        doubles = np.asarray(double, dtype=np.int32).reshape(-1, 4)
        self.slots = len(singles) + len(doubles)
        self.has_pg = len(set(orbital_sym)) > 1
        modes = np.arange(2 * n)
        spin = modes & 1
        spatial = modes // 2

        def direct(p, q, r, s):
            return eri(p, q, r, s) * ((p & 1) == (q & 1)) * ((r & 1) == (s & 1))

        # Spectator interaction F[a,i,k] for single excitations and diagonal J-K.
        a, i, k = modes[:, None, None], modes[None, :, None], modes[None, None, :]
        f = direct(a, i, k, k) - direct(a, k, k, i)
        # s8 of oriented spin-orbital pairs. The kernel supplies the two pair signs.
        lo, hi = np.triu_indices(2 * n, k=1)
        keys = hi * (hi - 1) // 2 + lo
        order = np.argsort(keys)
        lo, hi = lo[order], hi[order]
        p, q = np.tril_indices(len(keys))
        a, b, i, j = lo[p], hi[p], lo[q], hi[q]
        v = direct(a, i, b, j) - direct(a, j, b, i)
        h1 = h[spatial[:, None], spatial] * (spin[:, None] == spin)
        d = h.diagonal()[spatial].copy()
        jk = f[modes, modes, :].copy()
        self.host = (
            singles,
            doubles,
            h1,
            f,
            v,
            np.asarray(orbital_sym)[spatial],
            d,
            jk,
            np.asarray(ecore, dtype=np.float64),
        )
        self.device_tables = {}

    def supports(self, device, nvidia):
        return nvidia or (device.type == "cpu" and self.n <= 16 and hasattr(np, "bitwise_count"))

    def rows(self, x, nvidia, *, padded=False):
        if nvidia:
            from .._kernels.triton.hamiltonian.packed import pack_cuda
            from .._kernels.triton.hamiltonian.qc_occupations import compact_logical, logical_rows

            device = x.device
            if device not in self.device_tables:
                self.device_tables[device] = tuple(
                    torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in self.host
                )
            codes = pack_cuda(x, 2)
            diag, keys, values = logical_rows(
                codes, self.device_tables[device], self.n, self.na, self.nb
            )
            if padded:
                return codes, PaddedConnections(diag, keys.flatten(), values)
            # Avoid a row-wide Triton scan for large excitation tables.
            if self.slots > TRITON_COMPACT_MAX_SLOTS:
                return codes, compact_torch(diag, keys, values)
            return codes, PackedConnections(diag, *compact_logical(keys, values))
        # Each group partitions one spin into occupied indices followed by virtual ones.
        onv = x.numpy()
        alpha, beta = onv & 1, onv >> 1
        n = self.n
        modes = np.arange(n, dtype=np.int32)
        sort_a = np.argsort((1 - alpha) * n + modes, axis=1).astype(np.int32)
        sort_b = np.argsort((1 - beta) * n + modes, axis=1).astype(np.int32)
        logical = np.concatenate((2 * sort_a, 2 * sort_b + 1), axis=1)
        singles, doubles, h1, f, v, orb, d, jk, ecore = self.host
        code = pack_cpu(x, 2)
        number = np.stack((alpha, beta), axis=2).reshape(-1, 2 * n).astype(np.float64)
        diag = number @ d + 0.5 * ((number @ jk) * number).sum(1) + ecore
        b = len(x)
        values = (np.zeros if self.has_pg else np.empty)((b, self.slots), dtype=np.float64)
        keys = np.empty((b, self.slots), dtype=np.uint32)

        def bit(index):
            return np.uint32(1) << index.astype(np.uint32)

        def pair(i, j):
            hi, lo = np.maximum(i, j), np.minimum(i, j)
            return hi * (hi - 1) // 2 + lo

        def parity(w, *indices):
            mask = np.bitwise_xor.reduce([bit(i) - 1 for i in indices], axis=0)
            return np.bitwise_count(w & mask) & 1

        labels = orb[logical] if self.has_pg else None

        def select(template):
            if not self.has_pg:
                orbitals = logical[:, template]
                return (slice(None), slice(None)), orbitals.transpose(2, 0, 1), code[:, None]
            # Reject forbidden XOR excitations before fetching integrals or counting parity bits.
            change = labels[:, template[:, 0]] ^ labels[:, template[:, 1]]
            if template.shape[1] == 4:
                change ^= labels[:, template[:, 2]] ^ labels[:, template[:, 3]]
            bra, slot = np.nonzero(change == 0)
            return (bra, slot), logical[bra[:, None], template[slot]].T, code[bra]

        k = len(singles)
        selection, (i, a), word = select(singles)
        # Sum f on occupied modes only, without materializing a per-row rank-three ERI.
        contribution = h1[a, i].copy()
        for mode in np.concatenate((logical[:, : self.na], logical[:, n : n + self.nb]), axis=1).T:
            spectator = mode[selection[0]] if self.has_pg else mode[:, None]
            contribution += f[a, i, spectator]
        values[:, :k][selection] = contribution * (
            1 - 2 * (parity(word, i, a) ^ (i < a)).astype(np.int8)
        )
        keys[:, :k][selection] = word ^ bit(i) ^ bit(a)

        selection, (i, j, a, b_), word = select(doubles)
        p, q = pair(i, j), pair(a, b_)
        hi, lo = np.maximum(p, q), np.minimum(p, q)
        contribution = v[hi * (hi + 1) // 2 + lo]
        changes = (i < j).astype(np.int8) + (i < a) + (i < b_) + (j < a) + (j < b_) + (b_ < a)
        phase = parity(word, i, j, a, b_) ^ (changes & 1) ^ (i > j) ^ (a > b_)
        values[:, k:][selection] = contribution * (1 - 2 * phase.astype(np.int8))
        keys[:, k:][selection] = word ^ bit(i) ^ bit(j) ^ bit(a) ^ bit(b_)
        return torch.from_numpy(code.view(np.int32)), compact_cpu(diag, keys, values)
