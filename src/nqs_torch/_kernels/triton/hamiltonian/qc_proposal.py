"""Packed molecular proposals and ragged weak-target lookup for SZ and SGF."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .._complex import load_parts, store_parts
from .qc_occupations import _bit, _double_parity, _flip_mask, fill_singles, occupied_rows


@triton.jit
def _flip(
    x,
    row,
    m0,
    m1,
    m2,
    m3,
    out,
    events,
    pitch: tl.constexpr,
    stride: tl.constexpr,
    sites: tl.constexpr,
    bits: tl.constexpr,
    doubles: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
):
    event = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    site = tl.arange(0, S)
    live = event < events
    r = tl.load(row + event, live, 0)
    m = tl.load(m0 + event, live, 0)
    n = tl.load(m1 + event, live, 0)
    flip = tl.where(site[None, :] == m[:, None] // bits, 1 << (m[:, None] % bits), 0)
    flip ^= tl.where(site[None, :] == n[:, None] // bits, 1 << (n[:, None] % bits), 0)
    if doubles:
        a = tl.load(m2 + event, live, 0)
        b = tl.load(m3 + event, live, 0)
        flip ^= tl.where(site[None, :] == a[:, None] // bits, 1 << (a[:, None] % bits), 0)
        flip ^= tl.where(site[None, :] == b[:, None] // bits, 1 << (b[:, None] % bits), 0)
    valid = live[:, None] & (site[None, :] < sites)
    values = tl.load(x + r[:, None] * pitch + site[None, :] * stride, valid, 0)
    tl.store(out + event[:, None] * sites + site[None, :], values ^ flip, valid)


def flip_states(x, rows, *modes, bits=2):
    """One write per site. Two flips on the same site compose by XOR."""
    out = x.new_empty((len(rows), x.shape[1]))
    if len(rows):
        args = tuple(i.contiguous() for i in modes)
        _flip[(triton.cdiv(len(rows), 8),)](
            x,
            rows.contiguous(),
            *(args if len(args) == 4 else args * 2),
            out,
            len(rows),
            *x.stride(),
            x.shape[1],
            bits,
            len(modes) == 4,
            8,
            triton.next_power_of_2(x.shape[1]),
        )
    return out


@triton.jit
def _bucket(cdf, begin, end, level, live, steps: tl.constexpr):
    lo, hi = begin, end - 1
    for _ in range(steps):
        mid = (lo + hi) // 2
        below = tl.load(cdf + mid, live, 0) <= level
        lo = tl.where(below, mid + 1, lo)
        hi = tl.where(below, hi, mid)
    previous = tl.load(cdf + lo - 1, live & (lo > begin), 0)
    mass = tl.load(cdf + lo, live, 1) - previous
    return begin + end - 1 - lo, mass


@triton.jit
def _lookup(
    cdf,
    start,
    stop,
    draw,
    out,
    log_p,
    n,
    steps: tl.constexpr,
    log_levels: tl.constexpr,
    B: tl.constexpr,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    live = index < n
    begin = tl.load(start + index, live, 0)
    end = tl.load(stop + index, live, 1)
    level = tl.load(draw + index, live, 0)
    target, mass = _bucket(cdf, begin, end, level, live, steps)
    tl.store(out + index, target, live)
    tl.store(log_p + index, libdevice.log(mass.to(tl.float64)) - log_levels, live)


def weak_targets(cdf, begin, end, levels, max_tail, rng_steps):
    """Locate one quantized weak CDF bin per attempt and retain its unconditional mass."""
    chosen = torch.empty_like(begin)
    log_p = torch.empty_like(begin, dtype=torch.float64)
    if len(begin):
        _lookup[(triton.cdiv(len(begin), 128),)](
            cdf,
            begin,
            end,
            levels,
            chosen,
            log_p,
            len(begin),
            max_tail.bit_length(),
            math.log(rng_steps),
            128,
        )
    return chosen, log_p


@triton.jit
def _source(
    orb, pairs, row, source, valid, MODES: tl.constexpr, NA: tl.constexpr, BITS: tl.constexpr
):
    i = tl.load(pairs + 2 * source, valid, 0).to(tl.int32)
    j = tl.load(pairs + 2 * source + 1, valid, 0).to(tl.int32)
    data = orb + row * MODES
    if BITS == 2:
        i = tl.where(i < NA, i, MODES // 2 + i - NA)
        j = tl.where(j < NA, j, MODES // 2 + j - NA)
    i = tl.load(data + i, valid, 0)
    j = tl.load(data + j, valid, 0)
    lo, hi = tl.minimum(i, j), tl.maximum(i, j)
    return lo, hi, hi * (hi - 1) // 2 + lo


@triton.jit
def _vacant(low, high, mode, WORD: tl.constexpr, WIDE: tl.constexpr):
    if WIDE:
        word = tl.where(mode < 64, low, high).to(WORD)
        return (word & _bit(mode & 63, WORD)) == 0
    return (low.to(WORD) & _bit(mode, WORD)) == 0


@triton.jit
def _head_indices(
    orb,
    pairs,
    bounds,
    addresses,
    MODES: tl.constexpr,
    NA: tl.constexpr,
    BITS: tl.constexpr,
    PAIRS: tl.constexpr,
    HEAD: tl.constexpr,
    SIZE: tl.constexpr,
    P: tl.constexpr,
):
    """Enumerate only each occupied pair's above-threshold prefix."""
    row = tl.program_id(0)
    pair = tl.arange(0, P)
    live = pair < PAIRS
    _, _, key = _source(orb, pairs, row, pair, live, MODES, NA, BITS)
    start = tl.load(bounds + 3 * key, live, 0).to(tl.int32)
    cut = tl.load(bounds + 3 * key + 1, live, 0).to(tl.int32)
    length = cut - start
    offset = tl.cumsum(length, 0) - length
    for rank in range(tl.max(length, 0)):
        tl.store(addresses + row * SIZE + offset + rank, pair * HEAD + rank, rank < length)


@triton.jit
def _layout(
    slot,
    row,
    addresses,
    HEAD: tl.constexpr,
    SIZE: tl.constexpr,
    SCREEN: tl.constexpr,
    PAIRS: tl.constexpr,
):
    front_end = SIZE + SCREEN * PAIRS
    front = slot >= SIZE
    bucket = slot >= front_end
    index = slot
    if addresses is not None:
        index = tl.load(addresses + row * SIZE + slot, (slot >= 0) & ~front, -1)
    k = tl.where(front, slot - SIZE, index)
    pair = tl.where(front, k // max(SCREEN, 1), k // max(HEAD, 1))
    source = tl.where(bucket, slot - front_end, pair)
    rank = tl.where(front, k % max(SCREEN, 1), k % max(HEAD, 1))
    return source, rank, front, bucket, front | (index >= 0)


@triton.jit
def _candidates(
    codes,
    orb,
    pairs,
    addresses,
    bounds,
    masses,
    targets,
    integral,
    values,
    batch,
    MODES: tl.constexpr,
    NA: tl.constexpr,
    BITS: tl.constexpr,
    COMPLEX: tl.constexpr,
    SINGLE: tl.constexpr,
    HEAD: tl.constexpr,
    SIZE: tl.constexpr,
    SCREEN: tl.constexpr,
    PAIRS: tl.constexpr,
    SLOTS: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.program_id(1) * B + tl.arange(0, B)
    valid = k < SLOTS - SINGLE
    source, rank, front, bucket, filled = _layout(k, row, addresses, HEAD, SIZE, SCREEN, PAIRS)
    _, _, key = _source(orb, pairs, row, source, valid & filled, MODES, NA, BITS)
    value = tl.load(masses + key, valid & bucket, 0)
    imag = tl.full((), 0.0, tl.float64)
    if HEAD or SCREEN:
        visit = valid & filled & ~bucket
        begin = tl.load(bounds + 3 * key, visit & ~front, 0).to(tl.int32)
        cut = tl.load(bounds + 3 * key + 1, visit, 0).to(tl.int32)
        stop = tl.load(bounds + 3 * key + 2, visit & front, 0).to(tl.int32)
        index = tl.where(front, cut, begin) + rank
        active = visit & (index < tl.where(front, stop, cut))
        a = tl.load(targets + 2 * index, active, 0)
        b = tl.load(targets + 2 * index + 1, active, 0)
        low = tl.load(codes + row)
        high = tl.load(codes + batch + row) if MODES > 64 else low
        WORD: tl.constexpr = tl.uint32 if codes.dtype.element_ty == tl.int32 else tl.uint64
        legal = _vacant(low, high, a, WORD, MODES > 64) & _vacant(low, high, b, WORD, MODES > 64)
        h, imag = load_parts(integral, index, active & legal, COMPLEX)
        value = tl.where(bucket, value, h)
    store_parts(values, row * SLOTS + SINGLE + k, value, imag, valid, COMPLEX)


@triton.jit
def _packed_targets(
    codes,
    orb,
    singles,
    pairs,
    addresses,
    bounds,
    targets,
    integral,
    cdf,
    positions,
    levels,
    values,
    multiplier,
    states,
    batch,
    count,
    MODES: tl.constexpr,
    NA: tl.constexpr,
    BITS: tl.constexpr,
    COMPLEX: tl.constexpr,
    SINGLE: tl.constexpr,
    HEAD: tl.constexpr,
    SIZE: tl.constexpr,
    SCREEN: tl.constexpr,
    PAIRS: tl.constexpr,
    SLOTS: tl.constexpr,
    STEPS: tl.constexpr,
    LOG_GRID: tl.constexpr,
    B: tl.constexpr,
):
    t = tl.program_id(0) * B + tl.arange(0, B)
    idx = tl.load(positions + t, t < count, -1)
    row = tl.where(idx >= 0, idx // SLOTS, -idx - 1)
    slot = idx % SLOTS
    active = (t < count) & (idx >= 0)
    one = active & (slot < SINGLE)
    two = active & (slot >= SINGLE)
    source, rank, front, bucket, _ = _layout(
        slot - SINGLE, row, addresses, HEAD, SIZE, SCREEN, PAIRS
    )
    weak = two & bucket
    i, j, key = _source(orb, pairs, row, source, two, MODES, NA, BITS)
    begin = tl.load(bounds + 3 * key, two & ~front, 0).to(tl.int32)
    cut = tl.load(bounds + 3 * key + 1, two & front, 0).to(tl.int32)
    stop = tl.load(bounds + 3 * key + 2, weak, 1).to(tl.int32)
    u = tl.load(levels + t, weak, 0)
    draw, mass = _bucket(cdf, cut + SCREEN, stop, u, weak, STEPS)
    double_slot = tl.where(weak, draw, tl.where(front, cut, begin) + rank)
    a = tl.load(targets + 2 * double_slot, two, 0)
    b = tl.load(targets + 2 * double_slot + 1, two, 0)
    low = tl.load(codes + row, t < count, 0)
    wide: tl.constexpr = MODES > 64
    high = tl.load(codes + batch + row, t < count, 0) if wide else low
    WORD: tl.constexpr = tl.uint32 if codes.dtype.element_ty == tl.int32 else tl.uint64
    legal = two & _vacant(low, high, a, WORD, wide) & _vacant(low, high, b, WORD, wide)
    sign = 1 - 2 * _double_parity(low, high, i, j, a, b, WORD, wide)
    real, imag = load_parts(integral, double_slot, legal, COMPLEX)
    store_parts(values, t, real * sign, imag * sign, two, COMPLEX)
    prior = tl.load(multiplier + t, weak, 0)
    tl.store(multiplier + t, prior + LOG_GRID - libdevice.log(mass.to(tl.float64)), weak & legal)
    si = tl.load(singles + 2 * slot, one, 0)
    sa = tl.load(singles + 2 * slot + 1, one, 0)
    i = tl.where(one, tl.load(orb + row * MODES + si, one, 0), i)
    a = tl.where(one, tl.load(orb + row * MODES + sa, one, 0), a)
    for w in tl.static_range(2 if wide else 1):
        code = (high if w == 1 else low).to(WORD)
        first = _flip_mask(i, w, WORD, wide) ^ _flip_mask(a, w, WORD, wide)
        second = _flip_mask(j, w, WORD, wide) ^ _flip_mask(b, w, WORD, wide)
        flips = tl.where(legal, first ^ second, tl.where(one, first, 0))
        tl.store(states + w * count + t, code ^ flips, t < count)


def direct_candidates(
    codes, tables, pairs, bounds, masses, targets, weights, n, na, nb, bits, head, size, screen
):
    singles, h, f, irrep, d, jk, ecore = tables
    batch = codes.shape[-1]
    diag, orb = occupied_rows(codes, d, jk, ecore, n, na, nb, bits)
    columns = size + (screen + 1) * len(pairs)
    addresses = None
    if size < head * len(pairs):
        addresses = torch.full((batch, size), -1, dtype=torch.int32, device=codes.device)
        _head_indices[(batch,)](
            orb,
            pairs,
            bounds,
            addresses,
            n * bits,
            na,
            bits,
            len(pairs),
            head,
            size,
            triton.next_power_of_2(len(pairs)),
        )
    values = weights.new_empty((batch, len(singles) + columns))
    fill_singles(codes, orb, irrep, singles, h, f, values, n, na, nb, bits)
    if columns:
        _candidates[(batch, triton.cdiv(columns, 128))](
            codes,
            orb,
            pairs,
            addresses,
            bounds,
            masses,
            targets,
            torch.view_as_real(weights) if weights.is_complex() else weights,
            torch.view_as_real(values) if values.is_complex() else values,
            batch,
            n * bits,
            na,
            bits,
            values.is_complex(),
            len(singles),
            head,
            size,
            screen,
            len(pairs),
            values.shape[1],
            128,
        )
    return diag, (orb, addresses), values


def direct_targets(
    codes,
    orb,
    singles,
    pairs,
    bounds,
    targets,
    weights,
    cdf,
    selected,
    values,
    reweight,
    generator,
    rng_steps,
    n,
    na,
    bits,
    head,
    size,
    screen,
    tail,
):
    orb, addresses = orb
    count = len(selected)
    keys = codes.new_empty(codes.shape[:-1] + (count,))
    levels = torch.randint(rng_steps, (count,), device=codes.device, generator=generator)
    _packed_targets[(triton.cdiv(count, 128),)](
        codes,
        orb,
        singles,
        pairs,
        addresses,
        bounds,
        targets,
        torch.view_as_real(weights) if weights.is_complex() else weights,
        cdf,
        selected,
        levels,
        torch.view_as_real(values) if values.is_complex() else values,
        reweight,
        keys,
        codes.shape[-1],
        count,
        n * bits,
        na,
        bits,
        values.is_complex(),
        len(singles),
        head,
        size,
        screen,
        len(pairs),
        len(singles) + size + (screen + 1) * len(pairs),
        (max(tail, 1) - 1).bit_length(),
        math.log(rng_steps),
        128,
    )
    return keys
