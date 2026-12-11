"""Occupied/virtual templates for packed SZ and SGF molecular rows."""

from functools import cached_property
from itertools import product

import numpy as np
import torch

from .._dispatch import TRITON_COMPACT_MAX_SLOTS
from ._packed import PackedConnections, PaddedConnections, compact_cpu, compact_torch, pack_cpu


def _orbital_ranges(n, na, nb, bits):
    occupied = (range(na), range(n, n + nb))
    vacant = (range(na, n), range(n + nb, 2 * n))
    return occupied[:bits], vacant[:bits]


def single_tables(n, na, nb, bits, h, direct, mode_ids, ecore):
    occupied, vacant = _orbital_ranges(n, na, nb, bits)
    single = [pair for p, q in zip(occupied, vacant, strict=True) for pair in product(p, q)]
    singles = np.asarray(single, dtype=np.int32).reshape(-1, 2)
    modes = np.arange(bits * n)
    # Spectator field F[a,i,k] for singles and diagonal J-K.
    a, i, k = modes[:, None, None], modes[None, :, None], modes[None, None, :]
    f = (direct(a, i, k, k) - direct(a, k, k, i)).conj()
    dtype = np.result_type(h, f)
    return (
        singles,
        h.conj().astype(dtype, copy=False),
        f.astype(dtype, copy=False),
        mode_ids,
        h.diagonal().real.copy(),
        f[modes, modes, :].real.copy(),
        np.asarray(ecore, dtype=np.float64),
    )


class OccupationTemplates:
    """Templates index occupied and virtual lists, optionally partitioned by spin."""

    def __init__(self, n, na, nb, bits, h, direct, mode_ids, pair_ids, ecore):
        self.n, self.na, self.nb, self.bits = n, na, nb, bits
        occupied, vacant = _orbital_ranges(n, na, nb, bits)

        def pairs(groups):
            tables = [
                (np.stack(np.triu_indices(len(group), k=1), axis=-1) + group.start).astype(np.int32)
                for group in groups
            ]
            if bits == 2:
                tables.append(np.asarray(list(product(*groups)), dtype=np.int32).reshape(-1, 2))
            return tables

        groups = tuple(zip(pairs(occupied), pairs(vacant), strict=True))
        doubles = np.empty((sum(len(src) * len(dst) for src, dst in groups), 4), dtype=np.int32)
        start = 0
        for src, dst in groups:
            end = start + len(src) * len(dst)
            block = doubles[start:end].reshape(len(src), len(dst), 4)
            block[:, :, :2] = src[:, None, :]
            block[:, :, 2:] = dst[None, :, :]
            start = end
        singles, h, f, mode_ids, d, jk, ecore = single_tables(
            n, na, nb, bits, h, direct, mode_ids, ecore
        )
        self.slots = len(singles) + len(doubles)
        self.filter_charges = any(np.any(mode_ids[s::bits] != mode_ids[s]) for s in range(bits))
        # Pack each conserved pair charge separately. Rank within the bucket
        # preserves physical pair order, including the conjugate half.
        hi, lo = np.tril_indices(bits * n, k=-1)
        charges = pair_ids[hi, lo]
        counts = np.bincount(charges, minlength=int(pair_ids.max()) + 1)
        sizes = counts * (counts + 1) // 2
        base = (np.cumsum(sizes) - sizes).astype(np.int32)
        rank = np.zeros_like(pair_ids)
        v = np.empty(sizes.sum(), dtype=h.dtype)
        for charge, pair_count in enumerate(counts):
            bucket = np.flatnonzero(charges == charge)
            low, high = lo[bucket], hi[bucket]
            rank[low, high] = rank[high, low] = np.arange(pair_count, dtype=np.int32)
            for begin in range(0, pair_count, 128):
                end = min(begin + 128, pair_count)
                p, q = np.nonzero(np.arange(begin, end)[:, None] >= np.arange(end))
                p += begin
                a, b, i, j = low[p], high[p], low[q], high[q]
                start = base[charge] + begin * (begin + 1) // 2
                v[start : base[charge] + end * (end + 1) // 2] = (
                    direct(a, i, b, j) - direct(a, j, b, i)
                ).conj()
        self.host = (
            singles,
            doubles,
            h,
            f,
            v,
            mode_ids,
            pair_ids,
            d,
            jk,
            ecore,
            rank,
            base,
        )
        self.device_tables = {}

    @cached_property
    def _cpu_pair_slots(self):
        # Many slots share a logical donor or acceptor pair. Look up each charge once per row.
        doubles = self.host[1]
        pairs, inverse = np.unique(doubles.reshape(-1, 2), axis=0, return_inverse=True)
        return *pairs.T, *inverse.reshape(-1, 2).T

    def supports(self, device, nvidia):
        return nvidia or (
            self.n * self.bits <= 64 and device.type == "cpu" and hasattr(np, "bitwise_count")
        )

    def _cuda_inputs(self, x):
        from .._kernels.triton.hamiltonian.packed import pack_cuda

        if x.device not in self.device_tables:
            self.device_tables[x.device] = tuple(
                torch.from_numpy(np.ascontiguousarray(a)).to(x.device) for a in self.host
            )
        return pack_cuda(x, self.bits), self.device_tables[x.device]

    def _cuda_rows(self, x, values_only=False):
        from .._kernels.triton.hamiltonian.qc_occupations import logical_rows

        codes, tables = self._cuda_inputs(x)
        diag, data, values = logical_rows(
            codes,
            tables,
            self.n,
            self.na,
            self.nb,
            self.bits,
            self.filter_charges,
            values_only=values_only,
        )
        return codes, diag, data, values

    def sample_data(self, x):
        return self._cuda_rows(x, values_only=True)

    def sample_segments(self, x):
        from .._kernels.triton.hamiltonian.qc_occupations import segmented_values

        codes, tables = self._cuda_inputs(x)
        return (
            codes,
            tables[2],
            *segmented_values(
                codes, tables, self.n, self.na, self.nb, self.bits, self.filter_charges
            ),
        )

    def sample_states(self, centers, orb, selected):
        from .._kernels.triton.hamiltonian.qc_occupations import materialize

        return materialize(centers, orb, self.device_tables[centers.device], selected, self.slots)

    def rows(self, x, nvidia, *, padded=False):
        if nvidia:
            from .._kernels.triton.hamiltonian.qc_occupations import compact_logical

            if self.n * self.bits > 64:
                codes, diag, orbital, values = self.sample_data(x)
                positions = values.flatten().nonzero().flatten()
                borders = torch.arange(len(x) + 1, device=x.device) * self.slots
                offsets = torch.searchsorted(positions, borders)
                keys = self.sample_states(codes, orbital, positions)
                return codes, PackedConnections(diag, offsets, keys, values.flatten()[positions])
            codes, diag, keys, values = self._cuda_rows(x)
            if padded:
                return codes, PaddedConnections(diag, keys.flatten(), values)
            # Avoid a row-wide Triton scan for large excitation tables.
            if self.slots > TRITON_COMPACT_MAX_SLOTS:
                return codes, compact_torch(diag, keys, values)
            return codes, PackedConnections(diag, *compact_logical(keys, values))
        # Each group partitions one spin into occupied indices followed by virtual ones.
        onv = x.numpy()
        n, bits = self.n, self.bits
        modes = np.arange(n, dtype=np.int32)
        occupation = [(onv >> s) & 1 for s in range(bits)]
        logical = np.concatenate(
            [
                bits * np.argsort((1 - number) * n + modes, axis=1).astype(np.int32) + s
                for s, number in enumerate(occupation)
            ],
            axis=1,
        )
        singles, doubles, h1, f, v, mode_ids, pair_ids, d, jk, ecore, pair_rank, pair_base = (
            self.host
        )
        code = pack_cpu(x, bits)
        number = np.stack(occupation, axis=2).reshape(-1, bits * n).astype(np.float64)
        diag = number @ d + 0.5 * ((number @ jk) * number).sum(1) + ecore
        b = len(x)
        values = (np.zeros if self.filter_charges else np.empty)((b, self.slots), dtype=h1.dtype)
        word_dtype = code.dtype
        keys = np.empty((b, self.slots), dtype=word_dtype)

        def bit(index):
            return word_dtype.type(1) << index.astype(word_dtype)

        def parity(w, *indices):
            mask = np.bitwise_xor.reduce([bit(i) - 1 for i in indices], axis=0)
            return np.bitwise_count(w & mask) & 1

        def select(template):
            if not self.filter_charges:
                return (
                    (slice(None), slice(None)),
                    logical[:, template].transpose(2, 0, 1),
                    code[:, None],
                )
            if template.shape[1] == 2:
                labels = mode_ids[logical]
                source, target = template.T
            else:
                i, j, source, target = self._cpu_pair_slots
                labels = pair_ids[logical[:, i], logical[:, j]]
            bra, slot = np.nonzero(labels[:, source] == labels[:, target])
            return (bra, slot), logical[bra[:, None], template[slot]].T, code[bra]

        k = len(singles)
        selection, (i, a), word = select(singles)
        # Sum f on occupied modes only, without materializing a per-row rank-three ERI.
        contribution = h1[a, i].copy()
        for mode in np.concatenate((logical[:, : self.na], logical[:, n : n + self.nb]), axis=1).T:
            spectator = mode[selection[0]] if self.filter_charges else mode[:, None]
            contribution += f[a, i, spectator]
        values[:, :k][selection] = contribution * (
            1 - 2 * (parity(word, i, a) ^ (i < a)).astype(np.int8)
        )
        keys[:, :k][selection] = word ^ bit(i) ^ bit(a)

        selection, (i, j, a, b_), word = select(doubles)
        p, q = pair_rank[i, j], pair_rank[a, b_]
        hi, lo = np.maximum(p, q), np.minimum(p, q)
        contribution = v[pair_base[pair_ids[i, j]] + hi * (hi + 1) // 2 + lo]
        if np.iscomplexobj(v):
            contribution = np.where(q >= p, contribution, contribution.conj())
        changes = (i < j).astype(np.int8) + (i < a) + (i < b_) + (j < a) + (j < b_) + (b_ < a)
        phase = parity(word, i, j, a, b_) ^ (changes & 1) ^ (i > j) ^ (a > b_)
        values[:, k:][selection] = contribution * (1 - 2 * phase.astype(np.int8))
        keys[:, k:][selection] = word ^ bit(i) ^ bit(j) ^ bit(a) ^ bit(b_)
        signed = np.int32 if word_dtype.itemsize == 4 else np.int64
        return torch.from_numpy(code.view(signed)), compact_cpu(diag, keys, values)
