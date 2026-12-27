"""Guarded integer partial products for FP64 affine and symmetric maps on Ada."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["rows"])
def _split(x, digits, powers, rows, H, B: tl.constexpr):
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
    F,
    H,
    M: tl.constexpr,
    N: tl.constexpr,
):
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
    if bias is None:
        top = hi.to(tl.float64) * scale
    else:
        top = tl.fma(hi.to(tl.float64), scale, tl.load(bias + col)[None, :])
    y = tl.fma(tail, scale / (1 << 32), top)
    # Doubling the inner dimension also doubles the worst-case discarded tail.
    threshold = tl.where(H <= 512, 262144.0, 524288.0)
    ok &= (tl.abs(y) >= scale * threshold) & (tl.abs(y) < float("inf"))
    return y, ok


def _digits(x):
    rows, width = x.shape
    digits = x.new_empty((10, rows, width), dtype=torch.int8)
    powers = x.new_empty((rows,), dtype=torch.int32)
    _split[(rows,)](x, digits, powers, rows, width, triton.next_power_of_2(width))
    return digits, powers


@triton.jit
def _lower(out, x, digits, powers, flags, rows, H, RETRY: tl.constexpr):
    tl.multiple_of(H, 64)
    i = tl.program_id(0) * 32
    j = tl.program_id(1) * 16
    if i + 32 <= j:
        return
    slot = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
    if RETRY:
        if not tl.load(flags + slot):
            return
    row = i + tl.arange(0, 32)
    col = j + tl.arange(0, 16)
    destination = out + row[:, None] * rows + col[None, :]
    valid = row[:, None] >= col[None, :]
    if RETRY:
        old = tl.load(destination, valid, 0.0)
        value = tl.zeros((32, 16), tl.float64)
        for block in range(H // 16):
            k = block * 16 + tl.arange(0, 16)
            a = tl.load(x + row[:, None] * H + k[None, :])
            b = tl.load(x + col[None, :] * H + k[:, None])
            value = tl.dot(a, b, value, input_precision="ieee", out_dtype=tl.float64)
        tl.store(destination, value, old != old)
    else:
        result, ok = _product(digits, digits, powers, powers, None, row, col, rows, rows, H, 32, 16)
        tl.store(destination, tl.where(ok, result, float("nan")), valid)
        tl.store(flags + slot, tl.sum((valid & ~ok).to(tl.int32)) != 0)


def lower_product_(out, rows, workspace):
    """Fill only the lower triangle when the padded panel and retry metadata fit."""
    n, width = rows.shape
    if n % 32 or not 32 <= width <= 1024:
        return False
    h = triton.cdiv(width, 64) * 64
    grid = n // 32, n // 16
    # Charge a contiguous FP64 copy alongside the digits even for an aligned view.
    if n * (18 * h + 4) + grid[0] * grid[1] > workspace:
        return False
    with torch.cuda.device(rows.device):
        x = torch.nn.functional.pad(rows, (0, h - width)) if h != width else rows.contiguous()
        a, powers = _digits(x)
        flags = rows.new_empty(grid, dtype=torch.bool)
        for retry in (False, True):
            _lower[grid](out, x, a, powers, flags, n, h, retry, num_warps=2, num_stages=1)
    return True
