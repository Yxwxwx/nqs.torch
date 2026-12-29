"""CUDA occupation-indexed Slater–Condon tiles and segmented compact output."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nqs_torch._backend import is_volta

from .._complex import load_parts, store_parts
from .packed import _diagonal


@triton.jit
def _occupied(
    words,
    orbital,
    batch,
    n: tl.constexpr,
    na: tl.constexpr,
    nb: tl.constexpr,
    bits: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, N)
    w = tl.load(words + row, row < batch, 0).to(
        tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
    )
    valid = (row[:, None] < batch) & (col[None, :] < n)
    for spin in tl.static_range(bits):
        k = na if spin == 0 else nb
        mode = bits * col + spin
        if bits * n > 128:
            source = tl.load(words + (mode[None, :] // 64) * batch + row[:, None], valid, 0)
            active = ((source.to(tl.uint64) >> (mode[None, :] & 63)) & 1).to(tl.int32)
        elif bits * n > 64:
            high = tl.load(words + batch + row, row < batch, 0).to(tl.uint64)
            source = tl.where(mode[None, :] < 64, w[:, None], high[:, None])
            active = ((source >> (mode[None, :] & 63)) & 1).to(tl.int32)
        else:
            active = ((w[:, None] >> mode[None, :]) & 1).to(tl.int32)
        prefix = tl.cumsum(active, axis=1) - active
        destination = tl.where(active != 0, prefix, col[None, :] - prefix + k)
        tl.store(orbital + row[:, None] * (bits * n) + spin * n + destination, mode[None, :], valid)


@triton.jit
def _bit(i, word: tl.constexpr):
    return tl.full((), 1, word) << i


@triton.jit
def _below(i, word: tl.constexpr, wide: tl.constexpr):
    if wide:
        local = _bit(i & 63, word) - 1
        return tl.where(i < 64, local, tl.full((), 0xFFFFFFFFFFFFFFFF, word)), tl.where(
            i < 64, 0, local
        )
    else:
        return _bit(i, word) - 1, (i * 0).to(word)


@triton.jit
def _double_parity(state, high, i, j, a, b, WORD: tl.constexpr, WIDE: tl.constexpr):
    pi, qi = _below(i, WORD, WIDE)
    pj, qj = _below(j, WORD, WIDE)
    pa, qa = _below(a, WORD, WIDE)
    pb, qb = _below(b, WORD, WIDE)
    parity = libdevice.popc((state.to(WORD) & (pi ^ pj ^ pa ^ pb)).to(state.dtype))
    if WIDE:
        parity += libdevice.popc((high.to(WORD) & (qi ^ qj ^ qa ^ qb)).to(state.dtype))
    return (parity + 1 + (i < a).to(tl.int32) + (i < b) + (j < a) + (j < b)) & 1


@triton.jit
def _below_word(i, word: tl.constexpr, offset: tl.constexpr):
    local = i - 64 * offset
    mask = _bit(i & 63, word) - 1
    return tl.where(local < 0, 0, tl.where(local >= 64, ~tl.full((), 0, word), mask))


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
    batch,
    n: tl.constexpr,
    bits: tl.constexpr,
    n_occ: tl.constexpr,
    na: tl.constexpr,
    n_single: tl.constexpr,
    n_slots: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
    WRITE_KEYS: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.program_id(1) * B + tl.arange(0, B)
    WORD: tl.constexpr = tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
    state = tl.load(words + row)
    onv = state.to(WORD)
    modes: tl.constexpr = bits * n
    data = orb + row * modes
    i = tl.load(data + tl.load(templates + 2 * slot, slot < n_single, 0))
    a = tl.load(data + tl.load(templates + 2 * slot + 1, slot < n_single, 0))
    good = (tl.load(irrep + i) == tl.load(irrep + a)) & (slot < n_single)
    offset = a * modes + i
    hr, hi = load_parts(h, offset, good, COMPLEX)
    q = tl.arange(0, N)
    # The beta occupied list follows the entire alpha list.
    j = tl.load(data + tl.where(q < na, q, n + q - na), q < n_occ, 0)
    fr, fi = load_parts(
        f, offset[:, None] * modes + j[None, :], good[:, None] & (q[None, :] < n_occ), COMPLEX
    )
    real = hr + tl.sum(fr, axis=1)
    imag = hi + tl.sum(fi, axis=1) if COMPLEX else hi
    parity = (i < a).to(tl.int32)
    for w in tl.static_range((modes + 63) // 64):
        code = tl.load(words + w * batch + row).to(WORD)
        mask = _below_word(i, WORD, w) ^ _below_word(a, WORD, w)
        parity += libdevice.popc((code & mask).to(state.dtype))
    idx = row * n_slots + slot
    if WRITE_KEYS:
        ket = onv ^ _bit(i, WORD) ^ _bit(a, WORD)
        tl.store(keys + idx, tl.where((real != 0) | (imag != 0), ket, onv), slot < n_single)
    sign = 1 - 2 * (parity & 1)
    store_parts(values, idx, real * sign, imag * sign, slot < n_single, COMPLEX)


@triton.jit(do_not_specialize=["first"])
def _double(
    words,
    orb,
    pair_ids,
    pair_rank,
    pair_base,
    templates,
    v,
    keys,
    values,
    batch,
    modes: tl.constexpr,
    n_double: tl.constexpr,
    n_slots: tl.constexpr,
    first,
    out_column: tl.constexpr,
    B: tl.constexpr,
    WRITE_KEYS: tl.constexpr,
    FILTER_CHARGES: tl.constexpr,
    COMPLEX: tl.constexpr,
    ROW_AXIS: tl.constexpr = 0,
):
    row = tl.program_id(ROW_AXIS)
    offset = tl.program_id(1 - ROW_AXIS) * B + tl.arange(0, B)
    slot = first + offset
    valid = (slot < n_double) & (out_column + offset < n_slots)
    ok = valid
    WORD: tl.constexpr = tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
    state = tl.load(words + row)
    onv = state.to(WORD)
    data = orb + row * modes
    i = tl.load(data + tl.load(templates + 4 * slot, ok, 0))
    j = tl.load(data + tl.load(templates + 4 * slot + 1, ok, 0))
    a = tl.load(data + tl.load(templates + 4 * slot + 2, ok, 0))
    b = tl.load(data + tl.load(templates + 4 * slot + 3, ok, 0))
    source, target = i * modes + j, a * modes + b
    charge = tl.load(pair_ids + source, valid, 0)
    if FILTER_CHARGES:
        ok &= charge == tl.load(pair_ids + target, valid, -1)
    ij = tl.load(pair_rank + source, ok, 0)
    ab = tl.load(pair_rank + target, ok, 0)
    hi, lo = tl.maximum(ij, ab), tl.minimum(ij, ab)
    base = tl.load(pair_base + charge, ok, 0)
    real, imag = load_parts(v, base + hi * (hi + 1) // 2 + lo, ok, COMPLEX)
    if COMPLEX:
        # The stored half always has the ket pair at the larger index.
        imag = tl.where(ab >= ij, imag, -imag)
    # The pair lookup uses ascending pairs. Combine this conversion with
    # annihilating i,j and creating b,a, starting from this bra word.
    parity = 1 + (i < a).to(tl.int32) + (i < b) + (j < a) + (j < b)
    for w in tl.static_range((modes + 63) // 64):
        code = tl.load(words + w * batch + row).to(WORD)
        mask = _below_word(i, WORD, w) ^ _below_word(j, WORD, w)
        mask ^= _below_word(a, WORD, w) ^ _below_word(b, WORD, w)
        parity += libdevice.popc((code & mask).to(state.dtype))
    idx = row * n_slots + out_column + offset
    if WRITE_KEYS:
        ket = onv ^ _bit(i, WORD) ^ _bit(j, WORD) ^ _bit(a, WORD) ^ _bit(b, WORD)
        tl.store(keys + idx, tl.where((real != 0) | (imag != 0), ket, onv), valid)
    sign = 1 - 2 * (parity & 1)
    store_parts(values, idx, real * sign, imag * sign, valid, COMPLEX)


def logical_rows(codes, tables, n, na, nb, bits, filter_charges, *, values_only=False):
    doubles_n = len(tables[1])
    singles, doubles, h, f, v, mode_ids, pair_ids, d, jk, ecore, pair_rank, pair_base = tables
    batch, k = codes.shape[-1], len(singles)
    slots = k + doubles_n
    packed = codes if values_only else codes.new_empty((batch, slots))
    values = h.new_empty((batch, slots))
    diag, orb = occupied_rows(codes, d, jk, ecore, n, na, nb, bits)
    if batch:
        fill_singles(
            codes,
            orb,
            mode_ids,
            singles,
            h,
            f,
            values,
            n,
            na,
            nb,
            bits,
            None if values_only else packed,
        )
        if doubles_n:
            block = 256 if values_only else 128
            # Keep adjacent ket writes together on Volta. CUDA grid Y holds at most 65535 rows.
            tiles = triton.cdiv(doubles_n, block)
            row_major = not values_only and batch <= 65535 and is_volta(codes.device)
            grid = (tiles, batch) if row_major else (batch, tiles)
            _double[grid](
                codes,
                orb,
                pair_ids,
                pair_rank,
                pair_base,
                doubles,
                torch.view_as_real(v) if v.is_complex() else v,
                packed,
                torch.view_as_real(values) if values.is_complex() else values,
                batch,
                bits * n,
                doubles_n,
                slots,
                0,
                k,
                block,
                not values_only,
                filter_charges,
                values.is_complex(),
                ROW_AXIS=int(row_major),
            )
    return diag, orb if values_only else packed, values


def segmented_values(codes, tables, n, na, nb, bits, filter_charges):
    """Evaluate any contiguous slot range without materializing the rest of the row."""
    singles, doubles, h, f, v, mode_ids, pair_ids, d, jk, ecore, pair_rank, pair_base = tables
    diag, orb = occupied_rows(codes, d, jk, ecore, n, na, nb, bits)
    batch, n_single = codes.shape[-1], len(singles)
    head = h.new_empty((batch, n_single))
    fill_singles(codes, orb, mode_ids, singles, h, f, head, n, na, nb, bits)
    interactions = torch.view_as_real(v) if v.is_complex() else v

    def fill(first, width):
        values = h.new_empty((batch, width))
        n_head = max(0, min(width, n_single - first))
        if n_head:
            values[:, :n_head].copy_(head[:, first : first + n_head])
        if n_head < width:
            _double[(batch, triton.cdiv(width - n_head, 256))](
                codes,
                orb,
                pair_ids,
                pair_rank,
                pair_base,
                doubles,
                interactions,
                codes,
                torch.view_as_real(values) if v.is_complex() else values,
                batch,
                n * bits,
                len(doubles),
                width,
                max(0, first - n_single),
                n_head,
                256,
                False,
                filter_charges,
                v.is_complex(),
            )
        return values

    return diag, orb, fill


def occupied_rows(codes, d, jk, ecore, n, na, nb, bits):
    batch = codes.shape[-1]
    diag = codes.new_empty(batch, dtype=torch.float64)
    modes = bits * n
    orb = codes.new_empty((batch, modes), dtype=torch.int32)
    if batch:
        _diagonal[(batch,)](
            codes, d, jk, diag, modes, triton.next_power_of_2(modes), ecore, batch, num_stages=1
        )
        _occupied[(triton.cdiv(batch, 16),)](
            codes, orb, batch, n, na, nb, bits, 16, triton.next_power_of_2(n)
        )
    return diag, orb


def fill_singles(codes, orb, irrep, singles, h, f, values, n, na, nb, bits, keys=None):
    if len(singles):
        batch, slots = values.shape
        _single[(batch, triton.cdiv(len(singles), 32))](
            codes,
            orb,
            irrep,
            singles,
            torch.view_as_real(h) if h.is_complex() else h,
            torch.view_as_real(f) if f.is_complex() else f,
            keys if keys is not None else codes,
            torch.view_as_real(values) if values.is_complex() else values,
            batch,
            n,
            bits,
            na + nb,
            na,
            len(singles),
            slots,
            32,
            triton.next_power_of_2(na + nb),
            keys is not None,
            values.is_complex(),
        )


@triton.jit
def _flip_mask(i, which: tl.constexpr, word: tl.constexpr, wide: tl.constexpr):
    if wide:
        return tl.where(i // 64 == which, _bit(i & 63, word), 0)
    return _bit(i, word)


@triton.jit
def _materialize(
    codes,
    orb,
    singles,
    doubles,
    positions,
    result,
    batch,
    count,
    MODES: tl.constexpr,
    SINGLES: tl.constexpr,
    SLOTS: tl.constexpr,
    B: tl.constexpr,
):
    k = tl.program_id(0) * B + tl.arange(0, B)
    idx = tl.load(positions + k, k < count, -1)
    active = (k < count) & (idx >= 0)
    row = tl.where(idx >= 0, idx // SLOTS, -idx - 1)
    slot = idx % SLOTS
    one = active & (slot < SINGLES)
    two = active & (slot >= SINGLES)
    i = tl.load(singles + 2 * slot, one, 0)
    a = tl.load(singles + 2 * slot + 1, one, 0)
    di = tl.load(doubles + 4 * (slot - SINGLES), two, 0)
    j = tl.load(doubles + 4 * (slot - SINGLES) + 1, two, 0)
    da = tl.load(doubles + 4 * (slot - SINGLES) + 2, two, 0)
    b = tl.load(doubles + 4 * (slot - SINGLES) + 3, two, 0)
    o = orb + row * MODES
    i = tl.load(o + tl.where(two, di, i), active, 0)
    a = tl.load(o + tl.where(two, da, a), active, 0)
    j = tl.load(o + j, two, 0)
    b = tl.load(o + b, two, 0)
    WORD: tl.constexpr = tl.uint32 if codes.dtype.element_ty == tl.int32 else tl.uint64
    for w in tl.static_range((MODES + 63) // 64):
        code = tl.load(codes + w * batch + row, k < count, 0).to(WORD)
        single = _flip_mask(i, w, WORD, MODES > 64) ^ _flip_mask(a, w, WORD, MODES > 64)
        double = _flip_mask(j, w, WORD, MODES > 64) ^ _flip_mask(b, w, WORD, MODES > 64)
        ket = code ^ tl.where(active, single ^ tl.where(two, double, 0), 0)
        tl.store(result + w * count + k, ket, k < count)


def materialize(codes, orb, tables, positions, slots):
    """Write packed states only after the estimator has selected connections."""
    count = positions.numel()
    result = codes.new_empty(codes.shape[:-1] + (count,))
    if count:
        singles, doubles = tables[:2]
        _materialize[(triton.cdiv(count, 256),)](
            codes,
            orb,
            singles,
            doubles,
            positions,
            result,
            codes.shape[-1],
            count,
            orb.shape[1],
            len(singles),
            slots,
            256,
        )
    return result


@triton.jit
def _count(values, counts, slots: tl.constexpr, S: tl.constexpr, COMPLEX: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, S)
    real, imag = load_parts(values, row * slots + i, i < slots, COMPLEX)
    tl.store(counts + row + 1, tl.sum(((real != 0) | (imag != 0)).to(tl.int32), 0))


@triton.jit
def _fill(
    keys,
    values,
    offsets,
    keys_out,
    values_out,
    slots: tl.constexpr,
    S: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, S)
    real, imag = load_parts(values, row * slots + i, i < slots, COMPLEX)
    active = (real != 0) | (imag != 0)
    offset = tl.load(offsets + row)
    destination = offset + tl.cumsum(active.to(tl.int32)) - 1
    key = tl.load(keys + row * slots + i, active, 0)
    tl.store(keys_out + destination, key, active)
    store_parts(values_out, destination, real, imag, active, COMPLEX)


def compact_logical(keys, values):
    """Return offsets, keys and weights for the nonzero slots of each row."""
    batch, slots = values.shape
    if not values.numel():
        return keys.new_zeros(batch + 1, dtype=torch.int64), keys.flatten(), values.flatten()
    counts = torch.zeros(batch + 1, device=keys.device, dtype=torch.int64)
    tile = triton.next_power_of_2(slots)
    complex_values = values.is_complex()
    flat = torch.view_as_real(values) if complex_values else values
    _count[(batch,)](flat, counts, slots, tile, complex_values)
    offsets = counts.cumsum(0)
    # Read a single exact extent before allocating the compact public payload.
    edges = int(offsets[-1].item())
    out_k, out_v = keys.new_empty(edges), values.new_empty(edges)
    if edges:
        flat_out = torch.view_as_real(out_v) if complex_values else out_v
        _fill[(batch,)](keys, flat, offsets, out_k, flat_out, slots, tile, complex_values)
    return offsets, out_k, out_v
