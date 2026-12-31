"""Encode NNBF features and occupied orbital rows with one ordered prefix scan."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["n"])
def _spin_keys(codes, keys, phase, n, sites, parity, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    code = tl.load(codes + i, i < n, 0).to(tl.int64)
    mask: tl.constexpr = 0x5555555555555555
    a = code & mask
    b = (code >> 1) & mask
    beta = b
    if phase is not None:
        flip = ((a << 1) | b) < code
        negative = flip & ((libdevice.popc(a & b) & 1) != parity)
        tl.store(phase + i, 1 - 2 * negative.to(tl.int32), i < n)
        beta = tl.where(flip, a, b)
    # Primary key: total occupation in each two-bit field. Tie-break with
    # the beta bits of the representative, in the same order as its Fock code.
    beta = (beta | (beta >> 1)) & 0x3333333333333333
    beta = (beta | (beta >> 2)) & 0x0F0F0F0F0F0F0F0F
    beta = (beta | (beta >> 4)) & 0x00FF00FF00FF00FF
    beta = (beta | (beta >> 8)) & 0x0000FFFF0000FFFF
    beta = (beta | (beta >> 16)) & 0xFFFFFFFF
    tl.store(keys + i, ((a + b) << sites) | beta, i < n)


@triton.jit(do_not_specialize=["n"])
def _decode_keys(keys, codes, n, sites, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    key = tl.load(keys + i, i < n, 0)
    beta = key & ((1 << sites) - 1)
    beta = (beta | (beta << 16)) & 0x0000FFFF0000FFFF
    beta = (beta | (beta << 8)) & 0x00FF00FF00FF00FF
    beta = (beta | (beta << 4)) & 0x0F0F0F0F0F0F0F0F
    beta = (beta | (beta << 2)) & 0x3333333333333333
    beta = (beta | (beta << 1)) & 0x5555555555555555
    # (alpha + beta) + beta recovers the original two-bit site labels.
    tl.store(codes + i, (key >> sites) + beta, i < n)


def unique_spin_keys(codes, sites, parity):
    """Deduplicate configurations and order by charge, optionally identifying spin partners."""
    keys = torch.empty_like(codes, dtype=torch.int64)
    phase = None if parity is None else torch.empty_like(codes, dtype=torch.int8)
    with torch.cuda.device(codes.device):
        _spin_keys[(triton.cdiv(len(codes), 256),)](
            codes, keys, phase, len(codes), sites, parity, 256
        )
        unique, inverse = torch.unique(keys, return_inverse=True)
        result = unique if codes.dtype == unique.dtype else codes.new_empty(len(unique))
        _decode_keys[(triton.cdiv(len(unique), 256),)](unique, result, len(unique), sites, 256)
    return result, inverse, phase


@triton.jit
def _rows(out, occupied, mode, width: tl.constexpr, order: tl.constexpr):
    indices = tl.cumsum(occupied.to(tl.int32), 0) - 1
    tl.store(out + indices, mode, occupied & (indices < order))
    count = tl.sum(occupied.to(tl.int32), 0)
    tl.store(out + mode, width, (mode >= count) & (mode < order))


@triton.jit
def _encode(
    x,
    features,
    rows,
    sx,
    sp,
    WIDTH: tl.constexpr,
    ORDER: tl.constexpr,
    SPIN_RESOLVED: tl.constexpr,
    RESTRICTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    mode = tl.arange(0, BLOCK)
    if RESTRICTED:
        state = tl.load(x + row * sx + mode * sp, mode < WIDTH, 0)
        alpha = (state & 1) != 0
        beta = (state >> 1) != 0
        f = alpha.to(tl.int32) + beta.to(tl.int32) - 1
        _rows(rows + row * (2 * ORDER), alpha, mode, WIDTH, ORDER)
        _rows(rows + row * (2 * ORDER) + ORDER, beta, mode, WIDTH, ORDER)
    else:
        if SPIN_RESOLVED:
            state = tl.load(x + row * sx + (mode // 2) * sp, mode < WIDTH, 0)
            occupied = tl.where((mode & 1) == 0, (state & 1) != 0, (state >> 1) != 0)
        else:
            occupied = tl.load(x + row * sx + mode * sp, mode < WIDTH, 0) != 0
        f = occupied.to(tl.int32) * 2 - 1
        _rows(rows + row * ORDER, occupied, mode, WIDTH, ORDER)
    tl.store(features + row * WIDTH + mode, f, mode < WIDTH)


def encode(x, width, order, spin_resolved, restricted, feature_dtype):
    """Produce contiguous features and sorted occupied IDs without an index sort."""
    features = x.new_empty((len(x), width), dtype=feature_dtype)
    rows = x.new_empty((len(x), 2, order) if restricted else (len(x), order))
    if len(x):
        with torch.cuda.device(x.device):
            _encode[(len(x),)](
                x,
                features,
                rows,
                *x.stride(),
                width,
                order,
                spin_resolved,
                restricted,
                triton.next_power_of_2(width),
                num_warps=1,
            )
    return features, rows


@triton.jit
def _spin_rows(
    x,
    occupations,
    rows,
    phase,
    sx,
    sp,
    spin,
    WIDTH: tl.constexpr,
    ORDER: tl.constexpr,
    HOLES: tl.constexpr,
    REVERSE: tl.constexpr,
    MIN_SINGLES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    mode = tl.arange(0, BLOCK)
    site = mode // 2
    valid = mode < WIDTH
    state = tl.load(x + row * sx + site * sp, valid, 0).to(tl.int32)
    odd = (mode & 1) != 0
    bit = mode & 1
    sign = 0
    if REVERSE:
        # Pick the first singly occupied spatial orbital in electron order.
        first = tl.min(tl.where((state == 1) | (state == 2), mode, WIDTH), 0)
        flip = tl.sum(((mode == first) & (state == 2)).to(tl.int32), 0)
        bit = bit ^ flip
        beta_singles = tl.sum(((state == 2) & odd).to(tl.int32), 0)
        sign = flip & (beta_singles + spin)
    if HOLES:
        state = 3 - state
    occupied = valid & (((state >> bit) & 1) != 0)
    _rows(rows + row * ORDER, occupied, mode, WIDTH, ORDER)
    charge = (state & 1) + (state >> 1)
    tl.store(occupations + row * (WIDTH // 2) + site, charge, valid & ~odd)
    if HOLES:
        sign = sign ^ (tl.sum((occupied & odd).to(tl.int32), 0) & 1)
    multiplier = 1 - 2 * sign
    if MIN_SINGLES:
        singles = tl.sum(((charge == 1) & valid & ~odd).to(tl.int32), 0)
        multiplier = tl.where(singles >= MIN_SINGLES, multiplier, 0)
    tl.store(phase + row, multiplier)


def spin_rows(x, order, holes, reverse, spin, min_singles):
    """Compute spatial charges, ordered modes and the original Fock sign in one warp."""
    width = 2 * x.shape[1]
    rows = x.new_empty((len(x), order))
    charge = x.new_empty(x.shape)
    phase = x.new_empty(len(x))
    with torch.cuda.device(x.device):
        _spin_rows[(len(x),)](
            x,
            charge,
            rows,
            phase,
            *x.stride(),
            spin,
            width,
            order,
            holes,
            reverse,
            min_singles,
            triton.next_power_of_2(width),
            num_warps=1,
        )
    return charge, rows, phase


@triton.jit
def _spin_words(
    x,
    charge,
    rows,
    phase,
    count,
    sx,
    sp,
    spin,
    SITES: tl.constexpr,
    ORDER: tl.constexpr,
    HOLES: tl.constexpr,
    REVERSE: tl.constexpr,
    MIN_SINGLES: tl.constexpr,
    B: tl.constexpr,
    NS: tl.constexpr,
    NM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    site = tl.arange(0, NS)
    valid = (row[:, None] < count) & (site[None, :] < SITES)
    state = tl.load(x + row[:, None] * sx + site[None, :] * sp, valid, 0).to(tl.uint64)
    word = tl.sum(state << (2 * site[None, :]), axis=1).to(tl.uint64)
    # Keep both spin strings in the low bit of each two-bit field.
    alpha = word & 0x5555555555555555
    beta = (word >> 1) & 0x5555555555555555
    sign = tl.full((B,), 0, tl.int32)
    if REVERSE:
        singles = alpha ^ beta
        flip = (singles & (0 - singles) & beta) != 0
        sign = flip.to(tl.int32) & (libdevice.popc((singles & beta).to(tl.int64)) + spin)
        word = tl.where(flip, (alpha << 1) | beta, word)
    if HOLES:
        word = word ^ tl.full((), (1 << (2 * SITES)) - 1, tl.uint64)
        sign = sign ^ (libdevice.popc((word & 0xAAAAAAAAAAAAAAAA).to(tl.int64)) & 1)
        keys = tl.full((), (2 * ((1 << (2 * SITES)) - 1)) // 3, tl.uint64) - (alpha + beta)
    else:
        keys = alpha + beta
    tl.store(charge + row, keys, row < count)
    multiplier = 1 - 2 * sign
    if MIN_SINGLES:
        n_single = libdevice.popc((alpha ^ beta).to(tl.int64))
        multiplier = tl.where(n_single >= MIN_SINGLES, multiplier, 0)
    tl.store(phase + row, multiplier, row < count)
    mode = tl.arange(0, NM)
    bit = tl.full((NM,), 1, tl.uint64) << mode
    # Count occupied lower modes without an explicit prefix scan.
    index = libdevice.popc((word[:, None] & (bit[None, :] - 1)).to(tl.int64))
    active = ((word[:, None] & bit[None, :]) != 0) & (row[:, None] < count)
    tl.store(rows + row[:, None] * ORDER + index, mode[None, :], active & (index < ORDER))
    total = libdevice.popc(word.to(tl.int64))
    fill = (row[:, None] < count) & (mode[None, :] >= total[:, None]) & (mode[None, :] < ORDER)
    tl.store(rows + row[:, None] * ORDER + mode[None, :], 2 * SITES, fill)


def spin_words(x, order, holes, reverse, spin, min_singles):
    """Emit packed charge keys, occupied modes and Fock phases for at most 32 sites."""
    b = 8
    count, sites = x.shape
    rows = x.new_empty((count, order))
    keys = x.new_empty(count, dtype=torch.int32 if sites <= 16 else torch.int64)
    phase = x.new_empty(count)
    with torch.cuda.device(x.device):
        _spin_words[(triton.cdiv(count, b),)](
            x,
            keys,
            rows,
            phase,
            count,
            *x.stride(),
            spin,
            sites,
            order,
            holes,
            reverse,
            min_singles,
            b,
            triton.next_power_of_2(sites),
            triton.next_power_of_2(2 * sites),
        )
    return keys, rows, phase
