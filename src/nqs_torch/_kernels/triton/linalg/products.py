"""Guarded integer partial products for FP64 affine maps, Grams and adjoints on Ada."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["rows"])
def _split(x, digits, powers, rows, H, shift, B: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, B)
    value = tl.load(x + row * H + k, k < H, 0.0)
    if shift is not None:
        # The exponent guard below catches subnormals and overflow, but not a lost nonzero.
        adjusted = libdevice.ldexp(value, tl.load(shift + k, k < H, 0))
        value = tl.where((value != 0) & (adjusted == 0), float("nan"), adjusted)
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
    diagonals: tl.constexpr = 11 if bias is None else 10
    sums = ()
    for i in tl.static_range(diagonals):
        sums += (tl.zeros((M, N), tl.int32),)
    for block in range(H // 64):
        k = block * 64 + tl.arange(0, 64)
        left = ()
        right = ()
        for i in tl.static_range(10):
            left += (tl.load(x + (i * rows + row[:, None]) * H + k[None, :]),)
            right += (tl.load(w + (i * F + col[None, :]) * H + k[:, None]),)
        updated = ()
        for i in tl.static_range(diagonals):
            acc = sums[i]
            for j in tl.static_range(i + 1):
                if j < 10 and i - j < 10:
                    acc = tl.dot(left[j], right[i - j], acc, out_dtype=tl.int32)
            updated += (acc,)
        sums = updated
    hi = _word(sums[0], sums[1], sums[2], sums[3])
    mid = _word(sums[4], sums[5], sums[6], sums[7])
    lo = (sums[8].to(tl.int64) << 8) + sums[9]
    power = tl.load(xp + row)[:, None] + tl.load(wp + col)[None, :]
    ok = tl.abs(power) <= 900
    # Add bias before the low word to preserve cancellation against the leading part.
    scale = ((tl.where(ok, power, 0).to(tl.int64) + 1023 - 40) << 52).to(tl.float64, bitcast=True)
    if bias is None:
        lo = (lo << 8) + sums[10]
        tail = tl.fma(lo.to(tl.float64), 1.0 / (1 << 24), mid.to(tl.float64))
        threshold = tl.where(H <= 512, 262144.0, tl.where(H <= 1024, 524288.0, 1048576.0))
        top = hi.to(tl.float64) * scale
    else:
        # The ten-diagonal projection bounds the omitted tail by 9*H*128²*2^-96*256/255.
        tail = tl.fma(lo.to(tl.float64), 1.0 / (1 << 16), mid.to(tl.float64))
        threshold = 12288.0 * H
        top = tl.fma(hi.to(tl.float64), scale, tl.load(bias + col)[None, :])
    y = tl.fma(tail, scale / (1 << 32), top)
    ok &= (tl.abs(y) >= scale * threshold) & (tl.abs(y) < float("inf"))
    return y, ok


def _digits(x, shift=None):
    rows, width = x.shape
    digits = x.new_empty((10, rows, width), dtype=torch.int8)
    powers = x.new_empty((rows,), dtype=torch.int32)
    _split[(rows,)](x, digits, powers, rows, width, shift, triton.next_power_of_2(width))
    return digits, powers


# Share the compiled tile across fresh Grams, Cholesky updates and shifted output views.
@triton.jit(do_not_specialize=["rows", "cols", "lda"], do_not_specialize_on_alignment=["out"])
def _panel(
    out, x, y, a, b, xp, yp, flags, rows, cols, H, lda, LOWER: tl.constexpr, RETRY: tl.constexpr
):
    tl.multiple_of(H, 64)
    i = tl.program_id(0) * 32
    j = tl.program_id(1) * 16
    if LOWER:
        if i + 32 <= j:
            return
    slot = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
    if RETRY:
        if not tl.load(flags + slot):
            return
    row = i + tl.arange(0, 32)
    col = j + tl.arange(0, 16)
    if lda == 0:
        destination = out + row[:, None] * cols + col[None, :]
    else:
        destination = out + row[:, None] + col[None, :] * lda
    valid = row[:, None] >= col[None, :] if LOWER else tl.full((32, 16), 1, tl.int1)
    if LOWER:
        # Keep speculative tensor-core loads in bounds without padding the Gram.
        valid &= row[:, None] < rows
        row = tl.minimum(row, rows - 1)
        col = tl.minimum(col, cols - 1)
    if RETRY:
        old = tl.load(destination, valid, 0.0)
        value = tl.zeros((32, 16), tl.float64)
        for block in range(H // 16):
            k = block * 16 + tl.arange(0, 16)
            left = tl.load(x + row[:, None] * H + k[None, :])
            right = tl.load(y + col[None, :] * H + k[:, None])
            value = tl.dot(left, right, value, input_precision="ieee", out_dtype=tl.float64)
        if lda == 0:
            tl.store(destination, value, old != old)
        else:
            tl.store(destination, old - value, valid)
    else:
        result, ok = _product(a, b, xp, yp, None, row, col, rows, cols, H, 32, 16)
        failed = tl.sum((valid & ~ok).to(tl.int32)) != 0
        tl.store(flags + slot, failed)
        if lda == 0:
            tl.store(destination, tl.where(ok, result, float("nan")), valid)
        elif not failed:
            # Leave a failed tile intact for one FP64 subtraction on retry.
            old = tl.load(destination, valid, 0.0)
            tl.store(destination, old - result, valid)


def _panels(out, x, y, shift, grid, lda=0):
    m, h = x.shape
    a, xp = _digits(x, shift)
    b, yp = (a, xp) if shift is None else _digits(y, -shift)
    flags = out.new_empty(grid, dtype=torch.bool)
    args = (out, x, y, a, b, xp, yp, flags, m, len(y), h, lda, shift is None)
    for retry in (False, True):
        _panel[grid](*args, retry, num_warps=2, num_stages=1)


def lower_product_(out, rows, workspace, *, subtract=False):
    """Fill a row-major lower triangle or update a column-major Cholesky submatrix."""
    n, width = rows.shape
    if not n or not 32 <= width <= 1024 or out.shape != (n, n):
        return False
    if subtract and (out.stride(0) != 1 or not n <= out.stride(1) < 2**31 // n):
        return False
    if not subtract and not out.is_contiguous():
        return False
    h = triton.cdiv(width, 64) * 64
    grid = triton.cdiv(n, 32), triton.cdiv(n, 16)
    # Charge a contiguous FP64 copy alongside the digits even for an aligned view.
    if n * (18 * h + 4) + grid[0] * grid[1] > workspace:
        return False
    with torch.cuda.device(rows.device):
        x = torch.nn.functional.pad(rows, (0, h - width)) if h != width else rows.contiguous()
        _panels(out, x, x, None, grid, out.stride(1) if subtract else 0)
    return True


def adjoint_product_(out, delta, activations, workspace):
    """Write D.T @ A, balancing each sample by reciprocal powers of two."""
    h, m = delta.shape
    n = activations.shape[1]
    if (
        not 512 <= h <= 2048
        or h % 64
        or not 128 <= m <= 8192
        or not 128 <= n <= 8192
        or m % 32
        or n % 16
        or len(activations) != h
        or out.numel() != m * n
        or not out.is_contiguous()
        or any(
            t.dtype != torch.float64 or t.device != out.device or t.is_neg() or t.requires_grad
            for t in (out, delta, activations)
        )
    ):
        return False
    grid = m // 32, n // 16
    if (m + n) * (18 * h + 4) + 16 * h + grid[0] * grid[1] > workspace:
        return False
    with torch.cuda.device(out.device):
        ex = torch.frexp(delta.abs().amax(1)).exponent
        ey = torch.frexp(activations.abs().amax(1)).exponent
        shift = (ey - ex) // 2
        x, y = delta.T.contiguous(), activations.T.contiguous()
        _panels(out, x, y, shift, grid)
    return True
