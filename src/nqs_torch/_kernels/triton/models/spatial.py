"""Occupied FP64 affine maps using exact integer partial products on SM89."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["rows"])
def _occupied(x, indices, counts, rows, S: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    site = tl.program_id(1)
    active = tl.load(x + i * S + site, i < rows, 0) != 0
    pos = tl.cumsum(active.to(tl.int32), 0)
    start = tl.atomic_add(counts + site, tl.sum(active.to(tl.int32), 0))
    tl.store(indices + site * rows + start + pos - 1, i, active)


@triton.jit(do_not_specialize=["rows"])
def _split(x, digits, powers, rows, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, B)
    value = tl.load(x + row * H + k, k < H, 0.0)
    bits = tl.abs(value).to(tl.uint64, bitcast=True)
    exponent = (bits >> 52).to(tl.int32)
    maximum = tl.max(bits, 0)
    largest = (maximum >> 52).to(tl.int32)
    smallest = tl.min(tl.where(bits == 0, 2047, exponent), 0)
    # Signed bytes can represent at most 127/255. Keep |x|/2**s below 127/256.
    bump = ((maximum >> 46) & 63) == 63
    scale = tl.where(largest == 0, 0, largest - 1021 + bump.to(tl.int32))
    # Ten bytes must hold all 53 bits of every nonzero entry, including the tail.
    unsafe = (largest == 2047) | (smallest == 0) | (scale - (smallest - 1023) > 28)
    tl.store(powers + row, tl.where(unsafe, 4096, scale))
    fixed = libdevice.ldexp(tl.where(unsafe, 0.0, value), 40 - scale)
    hi = libdevice.llrint(fixed)
    # Offset each base-256 digit by 128, propagating the carry between the two words.
    lo = libdevice.llrint((fixed - hi.to(tl.float64)) * 1099511627776.0) + 0x8080808080
    upper = hi + 0x8080808080 + (lo >> 40)
    for i in tl.static_range(10):
        word = upper if i < 5 else lo
        part = ((word >> (8 * (4 - i % 5))) & 255).to(tl.int32) - 128
        tl.store(digits + (i * rows + row) * H + k, part.to(tl.int8), k < H)


@triton.jit
def _word(a, b, c, d):
    return (a.to(tl.int64) << 24) + (b.to(tl.int64) << 16) + (c.to(tl.int64) << 8) + d


@triton.jit
def _product(
    x,
    w,
    xp,
    wp,
    bias,
    row,
    col,
    rows,
    F: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    tl.static_assert(H <= 512 and H % 64 == 0)
    # Each radix diagonal contains at most 10 * H products of magnitude <= 128**2.
    sums = ()
    for i in tl.static_range(11):
        sums += (tl.zeros((M, N), tl.int32),)
    for block in range(H // 64):
        k = block * 64 + tl.arange(0, 64)
        left = ()
        right = ()
        for i in tl.static_range(10):
            left += (tl.load(x + (i * rows + row[:, None]) * H + k[None, :]),)
            right += (tl.load(w + (i * F + col[None, :]) * H + k[:, None]),)
        updated = ()
        for i in tl.static_range(11):
            acc = sums[i]
            for j in tl.static_range(i + 1):
                if j < 10 and i - j < 10:
                    acc = tl.dot(left[j], right[i - j], acc, out_dtype=tl.int32)
            updated += (acc,)
        sums = updated
    hi = _word(sums[0], sums[1], sums[2], sums[3])
    mid = _word(sums[4], sums[5], sums[6], sums[7])
    lo = (sums[8].to(tl.int64) << 16) + (sums[9].to(tl.int64) << 8) + sums[10]
    tail = tl.fma(lo.to(tl.float64), 1.0 / (1 << 24), mid.to(tl.float64))
    power = tl.load(xp + row)[:, None] + tl.load(wp + col)[None, :]
    ok = tl.abs(power) <= 900
    # Add bias before the low word to preserve cancellation against the leading part.
    scale = ((tl.where(ok, power, 0).to(tl.int64) + 1023 - 40) << 52).to(tl.float64, bitcast=True)
    top = tl.fma(hi.to(tl.float64), scale, tl.load(bias + col)[None, :])
    y = tl.fma(tail, scale / (1 << 32), top)
    # Below 2**(power-22), the omitted diagonals and tail rounding need a direct retry.
    ok &= (tl.abs(y) >= scale * 262144.0) & (tl.abs(y) < float("inf"))
    return y, ok


@triton.jit(do_not_specialize=["rows"])
def _project(
    x,
    w,
    xp,
    wp,
    bias,
    indices,
    counts,
    out,
    flags,
    rows,
    S: tl.constexpr,
    D: tl.constexpr,
    ORDER: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    RETRY: tl.constexpr,
):
    site = tl.program_id(1)
    start = tl.program_id(0) * M
    slot = tl.program_id(0) + tl.num_programs(0) * (site + tl.num_programs(1) * tl.program_id(2))
    if RETRY:
        if not tl.load(flags + slot):
            return
    count = tl.load(counts + site)
    if start >= count:
        if not RETRY:
            tl.store(flags + slot, False)
        return
    pos = start + tl.arange(0, M)
    row = tl.load(indices + rows * site + pos, pos < count, 0)
    j = tl.program_id(2) * N + tl.arange(0, N)
    col = tl.where(j < D, (j // ORDER * S + site) * ORDER + j % ORDER, 0)
    valid = (pos < count)[:, None] & (j < D)[None, :]
    dest = out + row[:, None] * D * S + col[None, :]
    if RETRY:
        # Only replace failed entries. Atomic list ordering must not change a neighbor's result.
        prior = tl.load(dest, valid, 0.0)
        value = tl.zeros((M, N), tl.float64)
        for block in range(H // 16):
            k = block * 16 + tl.arange(0, 16)
            a = tl.load(x + row[:, None] * H + k[None, :])
            b = tl.load(w + col[None, :] * H + k[:, None])
            value = tl.dot(a, b, value, input_precision="ieee", out_dtype=tl.float64)
        tl.store(dest, value + tl.load(bias + col)[None, :], prior != prior)
    else:
        result, ok = _product(x, w, xp, wp, bias, row, col, rows, D * S, H, M, N)
        tl.store(dest, tl.where(ok, result, float("nan")), valid)
        tl.store(flags + slot, tl.sum((valid & ~ok).to(tl.int32)) != 0)


def _digits(x):
    rows, width = x.shape
    digits = x.new_empty((10, rows, width), dtype=torch.int8)
    powers = x.new_empty((rows,), dtype=torch.int32)
    _split[(rows,)](x, digits, powers, rows, width, triton.next_power_of_2(width))
    return digits, powers


def occupied_projection(x, weight, bias, occupations, order, workspace):
    """Bound both integer panels, powers, row indices, counts and retry flags."""
    batch, sites = occupations.shape
    width = len(weight) // sites
    panel = min(batch, 8192)
    m, n = 32, 16
    scratch = (
        (panel + len(weight)) * (10 * x.shape[1] + 4)
        + 4 * sites * (panel + 1)
        + triton.cdiv(panel, m) * sites * triton.cdiv(width, n)
    )
    if scratch > workspace:
        return None
    with torch.cuda.device(x.device):
        result = x.new_zeros((batch, len(weight)))
        b, wp = _digits(weight)
        for offset in range(0, batch, panel):
            part = slice(offset, offset + panel)
            rows = len(x[part])
            a, xp = _digits(x[part])
            indices = x.new_empty((sites, rows), dtype=torch.int32)
            counts = indices.new_zeros(sites)
            _occupied[(triton.cdiv(rows, 256), sites)](
                occupations[part], indices, counts, rows, sites
            )
            grid = triton.cdiv(rows, m), sites, triton.cdiv(width, n)
            flags = x.new_empty(grid, dtype=torch.bool)
            args = (
                bias,
                indices,
                counts,
                result[part],
                flags,
                rows,
                sites,
                width,
                order,
                x.shape[1],
                m,
                n,
            )
            _project[grid](a, b, xp, wp, *args, False, num_warps=2, num_stages=1)
            _project[grid](x[part], weight, None, None, *args, True, num_warps=2, num_stages=1)
            del args, a, xp, indices, counts, flags
    return result
