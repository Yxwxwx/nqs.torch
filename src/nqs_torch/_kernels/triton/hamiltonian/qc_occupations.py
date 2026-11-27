"""CUDA occupation-indexed Slater–Condon tiles and segmented compact output."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .packed import _diagonal


@triton.jit
def _occupied(
    words,
    orbital,
    batch,
    n: tl.constexpr,
    na: tl.constexpr,
    nb: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, N)
    w = tl.load(words + row, row < batch, 0).to(
        tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
    )
    valid = (row[:, None] < batch) & (col[None, :] < n)
    for spin in tl.static_range(2):
        k = na if spin == 0 else nb
        mode = 2 * col + spin
        active = ((w[:, None] >> mode[None, :]) & 1).to(tl.int32)
        prefix = tl.cumsum(active, axis=1) - active
        destination = tl.where(active != 0, prefix, col[None, :] - prefix + k)
        tl.store(orbital + row[:, None] * (2 * n) + spin * n + destination, mode[None, :], valid)


@triton.jit
def _bit(i, word: tl.constexpr):
    return tl.full((), 1, word) << i


@triton.jit
def _single(
    words,
    orb,
    irrep,
    templates,
    h,
    f,
    keys,
    values,
    n: tl.constexpr,
    n_occ: tl.constexpr,
    na: tl.constexpr,
    n_single: tl.constexpr,
    n_slots: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.program_id(1) * B + tl.arange(0, B)
    WORD: tl.constexpr = tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
    state = tl.load(words + row)
    onv = state.to(WORD)
    data = orb + row * (2 * n)
    i = tl.load(data + tl.load(templates + 2 * slot, slot < n_single, 0))
    a = tl.load(data + tl.load(templates + 2 * slot + 1, slot < n_single, 0))
    good = (tl.load(irrep + i) == tl.load(irrep + a)) & (slot < n_single)
    offset = a * (2 * n) + i
    h1 = tl.load(h + offset, good, 0)
    q = tl.arange(0, N)
    # The beta occupied list follows the entire alpha list.
    j = tl.load(data + tl.where(q < na, q, n + q - na), q < n_occ, 0)
    fj = tl.load(
        f + offset[:, None] * (2 * n) + j[None, :], good[:, None] & (q[None, :] < n_occ), 0
    )
    value = h1 + tl.sum(fj, axis=1)
    flip_i, flip_a = _bit(i, WORD), _bit(a, WORD)
    mask = (flip_i - 1) ^ (flip_a - 1)
    parity = (libdevice.popc((onv & mask).to(state.dtype)) + (i < a).to(tl.int32)) & 1
    idx = row * n_slots + slot
    tl.store(keys + idx, tl.where(value != 0, onv ^ flip_i ^ flip_a, onv), slot < n_single)
    tl.store(values + idx, tl.where(parity != 0, -value, value), slot < n_single)


@triton.jit
def _double(
    words,
    orb,
    irrep,
    templates,
    v,
    keys,
    values,
    modes: tl.constexpr,
    n_double: tl.constexpr,
    n_single: tl.constexpr,
    n_slots: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.program_id(1) * B + tl.arange(0, B)
    ok = slot < n_double
    WORD: tl.constexpr = tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
    state = tl.load(words + row)
    onv = state.to(WORD)
    data = orb + row * modes
    i = tl.load(data + tl.load(templates + 4 * slot, ok, 0))
    j = tl.load(data + tl.load(templates + 4 * slot + 1, ok, 0))
    a = tl.load(data + tl.load(templates + 4 * slot + 2, ok, 0))
    b = tl.load(data + tl.load(templates + 4 * slot + 3, ok, 0))
    ok_pg = (tl.load(irrep + i) ^ tl.load(irrep + j)) == (tl.load(irrep + a) ^ tl.load(irrep + b))
    hi, lo = tl.maximum(i, j), tl.minimum(i, j)
    ij = hi * (hi - 1) // 2 + lo
    hi, lo = tl.maximum(a, b), tl.minimum(a, b)
    ab = hi * (hi - 1) // 2 + lo
    hi, lo = tl.maximum(ij, ab), tl.minimum(ij, ab)
    value = tl.load(v + hi * (hi + 1) // 2 + lo, ok & ok_pg, 0)
    flip_i, flip_j, flip_a, flip_b = _bit(i, WORD), _bit(j, WORD), _bit(a, WORD), _bit(b, WORD)
    mask = (flip_i - 1) ^ (flip_j - 1) ^ (flip_a - 1) ^ (flip_b - 1)
    parity = libdevice.popc((onv & mask).to(state.dtype))
    # The pair lookup uses ascending pairs. Combine this conversion with
    # annihilating i,j and creating b,a, starting from this bra word.
    parity += 1 + (i < a).to(tl.int32) + (i < b) + (j < a) + (j < b)
    idx = row * n_slots + n_single + slot
    ket = onv ^ flip_i ^ flip_j ^ flip_a ^ flip_b
    tl.store(keys + idx, tl.where(value != 0, ket, onv), ok)
    tl.store(values + idx, tl.where((parity & 1) != 0, -value, value), ok)


def logical_rows(codes, tables, n, na, nb):
    doubles_n = len(tables[1])
    singles, doubles, h, f, v, irrep, d, jk, ecore = tables
    batch, k = len(codes), len(singles)
    slots = k + doubles_n
    packed = codes.new_empty((batch, slots))
    values = torch.empty((batch, slots), device=codes.device, dtype=torch.float64)
    diag = torch.empty(batch, device=codes.device, dtype=torch.float64)
    if batch:
        _diagonal[(batch,)](codes, d, jk, diag, 2 * n, triton.next_power_of_2(2 * n), ecore)
        if slots:
            orb = torch.empty((batch, 2 * n), device=codes.device, dtype=torch.int32)
            _occupied[(triton.cdiv(batch, 16),)](
                codes, orb, batch, n, na, nb, 16, triton.next_power_of_2(n)
            )
            if k:
                _single[(batch, triton.cdiv(k, 32))](
                    codes,
                    orb,
                    irrep,
                    singles,
                    h,
                    f,
                    packed,
                    values,
                    n,
                    na + nb,
                    na,
                    k,
                    slots,
                    32,
                    triton.next_power_of_2(na + nb),
                )
            if doubles_n:
                _double[(batch, triton.cdiv(doubles_n, 128))](
                    codes,
                    orb,
                    irrep,
                    doubles,
                    v,
                    packed,
                    values,
                    2 * n,
                    doubles_n,
                    k,
                    slots,
                    128,
                )
    return diag, packed, values


@triton.jit
def _count(values, counts, slots: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, S)
    v = tl.load(values + row * slots + i, i < slots, 0)
    tl.store(counts + row + 1, tl.sum((v != 0).to(tl.int32), 0))


@triton.jit
def _fill(keys, values, offsets, keys_out, values_out, slots: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, S)
    value = tl.load(values + row * slots + i, i < slots, 0)
    active = value != 0
    offset = tl.load(offsets + row)
    destination = offset + tl.cumsum(active.to(tl.int32)) - 1
    key = tl.load(keys + row * slots + i, active, 0)
    tl.store(keys_out + destination, key, active)
    tl.store(values_out + destination, value, active)


def compact_logical(keys, values):
    """Return offsets, keys and weights for the nonzero slots of each row."""
    batch, slots = values.shape
    if not values.numel():
        return keys.new_zeros(batch + 1, dtype=torch.int64), keys.flatten(), values.flatten()
    counts = torch.zeros(batch + 1, device=keys.device, dtype=torch.int64)
    tile = triton.next_power_of_2(slots)
    _count[(batch,)](values, counts, slots, tile)
    offsets = counts.cumsum(0)
    # Read a single exact extent before allocating the compact public payload.
    edges = int(offsets[-1].item())
    out_k, out_v = keys.new_empty(edges), values.new_empty(edges)
    if edges:
        _fill[(batch,)](keys, values, offsets, out_k, out_v, slots, tile)
    return offsets, out_k, out_v
