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

        self._groups = tuple(zip(pairs(occupied), pairs(vacant), strict=True))
        doubles = np.empty(
            (sum(len(src) * len(dst) for src, dst in self._groups), 4), dtype=np.int32
        )
        start = 0
        for src, dst in self._groups:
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
        # Intern ordered logical pairs for sparse point-group selection.
        n = self.n * self.bits
        i, j = self.host[1].reshape(-1, 2).T
        ids, inverse = np.unique(n * i + j, return_inverse=True)
        return np.stack(divmod(ids, n), axis=1), *inverse.reshape(-1, 2).T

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
        return self._cpu_rows(x)

    def _cpu_rows(self, x):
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
        values = np.empty((b, self.slots), dtype=h1.dtype)
        word_dtype = code.dtype
        keys = np.empty((b, self.slots), dtype=word_dtype)

        def bit(index):
            return word_dtype.type(1) << index.astype(word_dtype)

        k = len(singles)
        if self.filter_charges:
            source, target = singles.T
            labels = mode_ids[logical]
            bra, slot = np.nonzero(labels[:, source] == labels[:, target])
            values[:, :k] = 0
            selection = bra, slot
            i, a = logical[bra[:, None], singles[slot]].T
            word = code[bra]
        else:
            selection = np.s_[:, :]
            i, a = logical[:, singles].transpose(2, 0, 1)
            word = code[:, None]
        # Sum f on occupied modes only, without materializing a per-row rank-three ERI.
        contribution = h1[a, i].copy()
        for mode in np.concatenate((logical[:, : self.na], logical[:, n : n + self.nb]), axis=1).T:
            spectator = mode[selection[0]] if self.filter_charges else mode[:, None]
            contribution += f[a, i, spectator]
        donor, acceptor = bit(i), bit(a)
        parity = np.bitwise_count(word & ((donor - 1) ^ (acceptor - 1))) & 1
        values[:, :k][selection] = contribution * (1 - 2 * (parity ^ (i < a)).astype(np.int8))
        keys[:, :k][selection] = word ^ donor ^ acceptor

        def pair_fields(pairs):
            i, j = logical[:, pairs].transpose(2, 0, 1)
            left, right = bit(i), bit(j)
            return pair_ids[i, j], pair_rank[i, j], left | right, (left - 1) ^ (right - 1)

        def combine(bra, source, target):
            charge, p, remove, prefix = source
            _, q, add, suffix = target
            hi, lo = np.maximum(p, q), np.minimum(p, q)
            coefficient = v[pair_base[charge] + hi * (hi + 1) // 2 + lo]
            if np.iscomplexobj(v):
                coefficient = np.where(q >= p, coefficient, coefficient.conj())
            # Annihilate the occupied pair, then count crossings on the resulting word.
            hole = bra ^ remove
            before = np.bitwise_count(bra & prefix)
            after = np.bitwise_count(hole & suffix)
            phase = (before ^ after ^ 1) & 1
            return coefficient * (1 - 2 * phase.astype(np.int8)), hole ^ add

        if self.filter_charges:
            pairs, src, dst = self._cpu_pair_slots
            fields = pair_fields(pairs)
            labels = fields[0]
            row, slot = np.nonzero(labels[:, src] == labels[:, dst])
            take, put = (row, src[slot]), (row, dst[slot])
            values[:, k:] = 0
            values[row, k + slot], keys[row, k + slot] = combine(
                code[row], (field[take] for field in fields), (field[put] for field in fields)
            )
        elif b * len(doubles) <= 4096:
            # A single flat pass avoids the per-spin loop on small batches.
            values[:, k:], keys[:, k:] = combine(
                code[:, None], pair_fields(doubles[:, :2]), pair_fields(doubles[:, 2:])
            )
        else:
            # Reuse the occupied and vacant pairs across their Cartesian product in CUDA slot order.
            for src, dst in self._groups:
                if not len(src) or not len(dst):
                    continue
                source = (field[:, :, None] for field in pair_fields(src))
                target = (field[:, None, :] for field in pair_fields(dst))
                contribution, states = combine(code[:, None, None], source, target)
                stop = k + len(src) * len(dst)
                values[:, k:stop] = contribution.reshape(b, -1)
                keys[:, k:stop] = states.reshape(b, -1)
                del contribution, states
                k = stop
        signed = np.int32 if word_dtype.itemsize == 4 else np.int64
        return torch.from_numpy(code.view(signed)), compact_cpu(diag, keys, values)
