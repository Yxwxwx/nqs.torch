"""Guarded integer partial products for FP64 affine maps, Grams and adjoints on Ada."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["rows", "height", "width", "stride", "rounded"])
def _split(x, digits, powers, rows, H, shift, B: tl.constexpr, height, width, stride, rounded):
    row = tl.program_id(0)
    k = tl.arange(0, B)
    if width is None:
        value = tl.load(x + row * H + k, k < H, 0.0)
    else:
        col = (row // height) * H + k
        value = tl.load(x + (row % height) * stride + col, col < width, 0.0)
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
    if rounded == 0:
        # Short products retain all 53 bits of every nonzero entry.
        unsafe = (largest == 2047) | (smallest == 0) | (scale - (smallest - 1023) > 28)
        code = tl.where(unsafe, 4096, scale)
    else:
        # Derivatives can span many exponents. Round to 80 fractional bits per panel.
        unsafe = (largest == 2047) | (tl.abs(scale) > 450)
        code = tl.where(unsafe, 4096, tl.where(maximum == 0, -8192, scale))
    tl.store(powers + row, code)
    # In units of 2**(scale - 80), a normal FP64 value is its signed
    # significand times 2**(exponent - 1023 - 52 + 80 - scale).
    mantissa = (bits.to(tl.int64) & 0xFFFFFFFFFFFFF) | 0x10000000000000
    mantissa = tl.where(unsafe | (exponent == 0), 0, tl.where(value < 0, -mantissa, mantissa))
    delta = exponent - scale - 995
    # Arithmetic right shift plus a tie-to-even bias also rounds negative values.
    right = tl.minimum(54, tl.maximum(1, -delta))
    half = tl.full((), 1, tl.int64) << (right - 1)
    nearest = (mantissa + (half - 1) + ((mantissa >> right) & 1)) >> right
    mantissa = tl.where(delta < 0, nearest, mantissa)
    # A valid row has at most 26 left shifts. Pack two biased 40-bit words.
    left = tl.minimum(26, tl.maximum(0, delta))
    lo = ((mantissa << left) & 0xFFFFFFFFFF) + 0x8080808080
    upper = (mantissa >> (40 - left)) + 0x8080808080 + (lo >> 40)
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
    WIDE: tl.constexpr,
    lda=0,
    STEP: tl.constexpr = 64,
):
    # Each radix diagonal contains at most 10 * H products of magnitude <= 128**2.
    diagonals: tl.constexpr = 11 if bias is None or WIDE else 10
    sums = ()
    for i in tl.static_range(diagonals):
        sums += (tl.zeros((M, N), tl.int32),)
    for block in range(H // STEP):
        k = block * STEP + tl.arange(0, STEP)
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
    sx, sy = tl.load(xp + row)[:, None], tl.load(wp + col)[None, :]
    power = sx + sy
    ok = tl.abs(power) <= 900
    # Add bias before the low word to preserve cancellation against the leading part.
    scale = ((tl.where(ok, power, 0).to(tl.int64) + 1023 - 40) << 52).to(tl.float64, bitcast=True)
    if diagonals == 11:
        lo = (lo << 8) + sums[10]
        tail = tl.fma(lo.to(tl.float64), 1.0 / (1 << 24), mid.to(tl.float64))
        threshold = tl.where(H <= 512, 262144.0, tl.where(H <= 1024, 524288.0, 1048576.0))
        if WIDE:
            # Rounding two inputs costs < H*2^-81 in scaled units. Require |dot| >= H*2^-28.
            threshold = tl.where(lda == 0, 4096.0 * H, threshold)
    else:
        # The ten-diagonal projection bounds the omitted tail by 9*H*128²*2^-96*256/255.
        tail = tl.fma(lo.to(tl.float64), 1.0 / (1 << 16), mid.to(tl.float64))
        threshold = 12288.0 * H
    if bias is None:
        top = hi.to(tl.float64) * scale
    else:
        top = tl.fma(hi.to(tl.float64), scale, tl.load(bias + col)[None, :])
    y = tl.fma(tail, scale / (1 << 32), top)
    ok &= (tl.abs(y) >= scale * threshold) & (tl.abs(y) < float("inf"))
    if WIDE and bias is None:
        ok |= ((sx == -8192) | (sy == -8192)) & (sx != 4096) & (sy != 4096)
    return y, ok


def _digits(x, shift=None, *, rounded=False):
    rows, width = x.shape
    digits = x.new_empty((10, rows, width), dtype=torch.int8)
    powers = x.new_empty((rows,), dtype=torch.int32)
    _split[(rows,)](
        x,
        digits,
        powers,
        rows,
        width,
        shift,
        triton.next_power_of_2(width),
        None,
        None,
        None,
        int(rounded),
    )
    return digits, powers


# Share the compiled tile across fresh Grams, Cholesky updates and shifted output views.
@triton.jit(
    do_not_specialize=["rows", "cols", "lda", "width"],
    do_not_specialize_on_alignment=["out"],
)
def _panel(
    out,
    x,
    y,
    a,
    b,
    xp,
    yp,
    flags,
    rows,
    cols,
    H,
    lda,
    bias,
    width,
    RETRY: tl.constexpr,
    STEP: tl.constexpr = 64,
):
    tl.multiple_of(H, 64)
    # Short products and wide Jacobians favor opposite tile orientations on Ada.
    M: tl.constexpr = 32 if width is None else 16
    N: tl.constexpr = 16 if width is None else 32
    i = tl.program_id(0) * M
    j = tl.program_id(1) * N
    # lda < 0 marks a rectangular adjoint, 0 a fresh Gram or projection, > 0 a Cholesky update.
    if bias is None:
        if (lda >= 0) & (i + M <= j):
            return
    slot = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
    if width is not None:
        panel = tl.program_id(2)
        slot = slot * tl.num_programs(2) + panel
        out += panel * rows * cols
    if RETRY:
        if not tl.load(flags + slot):
            return
    row = i + tl.arange(0, M)
    col = j + tl.arange(0, N)
    if lda <= 0:
        destination = out + row[:, None] * cols + col[None, :]
    else:
        destination = out + row[:, None] + col[None, :] * lda
    # Clamp speculative loads, not the original destination offsets.
    valid = row[:, None] < rows
    row = tl.minimum(row, rows - 1)
    if bias is None:
        valid = valid & ((lda < 0) | (row[:, None] >= col[None, :]))
        col = tl.minimum(col, cols - 1)
    if RETRY:
        old = tl.load(destination, valid, 0.0)
        value = tl.zeros((M, N), tl.float64)
        for block in range(H // 16):
            k = block * 16 + tl.arange(0, 16)
            left = tl.load(x + row[:, None] * H + k[None, :])
            right = tl.load(y + col[None, :] * H + k[:, None])
            value = tl.dot(left, right, value, input_precision="ieee", out_dtype=tl.float64)
        if bias is not None:
            value += tl.load(bias + col)[None, :]
        if lda <= 0:
            tl.store(destination, value, old != old)
        else:
            tl.store(destination, old - value, valid)
    else:
        if width is not None:
            row += panel * rows
            col += panel * cols
            rows *= tl.num_programs(2)
            cols *= tl.num_programs(2)
        result, ok = _product(a, b, xp, yp, bias, row, col, rows, cols, H, M, N, True, lda, STEP)
        failed = tl.sum((valid & ~ok).to(tl.int32)) != 0
        tl.store(flags + slot, failed)
        if lda <= 0:
            tl.store(destination, tl.where(ok, result, float("nan")), valid)
        elif not failed:
            # Leave a failed tile intact for one FP64 subtraction on retry.
            old = tl.load(destination, valid, 0.0)
            tl.store(destination, old - result, valid)


def _panels(out, x, y, shift, grid, lda=0, *, bias=None):
    m, h = x.shape
    # Keep the original exact split for Cholesky updates and balanced adjoints.
    rounded = shift is None and lda == 0
    a, xp = _digits(x, shift, rounded=rounded)
    if shift is None and bias is None:
        b, yp = a, xp
    elif shift is not None:
        lda = -1
        b, yp = _digits(y, -shift)
    else:
        b, yp = _digits(y, rounded=True)
    flags = out.new_empty(grid, dtype=torch.bool)
    args = (out, x, y, a, b, xp, yp, flags, m, len(y), h, lda, bias, None)
    # Short reductions benefit from smaller register tiles on large triangular updates.
    step = 32 if h <= 256 and (lda > 0 or (rounded and bias is None and m >= 2048)) else 64
    for retry in (False, True):
        _panel[grid](*args, retry, step, num_warps=2, num_stages=1)


def affine_projection(x, weight, bias, workspace):
    """Apply an aligned dense projection, reserving both digit arrays and retry flags."""
    if x.ndim != 2 or weight.ndim != 2 or not x.is_cuda:
        return None
    m, h = x.shape
    n = len(weight)
    if (
        m < 1024
        or not 128 <= h <= 512
        or not 128 <= n <= 512
        or h % 64
        or n % 16
        or m * max(n, 10 * h) >= 2**31
        or weight.shape[1] != h
        or bias.shape != (n,)
        or any(
            t.device != x.device or t.dtype != torch.float64 or not t.is_contiguous() or t.is_neg()
            for t in (x, weight, bias)
        )
    ):
        return None
    grid = triton.cdiv(m, 32), n // 16
    if (m + n) * (10 * h + 4) + grid[0] * grid[1] > workspace:
        return None
    with torch.cuda.device(x.device):
        out = x.new_empty((m, n))
        _panels(out, x, weight, None, grid, bias=bias)
        return out


@triton.jit(do_not_specialize=["rows", "width", "stride"])
def _retry_wide(out, x, flags, rows, width, stride, H):
    i = tl.program_id(0) * 16
    j = tl.program_id(1) * 32
    panel = tl.program_id(2)
    if i + 16 <= j:
        return
    slot = (tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)) * tl.num_programs(2) + panel
    if not tl.load(flags + slot):
        return
    # Cancellations can be scattered across a wide panel. Only revisit affected 8×4 blocks.
    for tile in range(16):
        row = i + (tile // 8) * 8 + tl.arange(0, 8)
        col = j + (tile % 8) * 4 + tl.arange(0, 4)
        dest = out + (panel * rows + row[:, None]) * rows + col[None, :]
        valid = (row[:, None] < rows) & (row[:, None] >= col[None, :])
        old = tl.load(dest, valid, 0.0)
        retry = old != old
        if tl.sum(retry.to(tl.int32)) != 0:
            row = tl.minimum(row, rows - 1)
            col = tl.minimum(col, rows - 1)
            value = tl.zeros((8, 4), tl.float64)
            for block in range(H // 32):
                k = panel * H + block * 32 + tl.arange(0, 32)
                left = tl.load(x + row[:, None] * stride + k[None, :], k[None, :] < width, 0.0)
                right = tl.load(x + col[None, :] * stride + k[:, None], k[:, None] < width, 0.0)
                value = tl.dot(left, right, value, input_precision="ieee", out_dtype=tl.float64)
            tl.store(dest, value, retry)


def wide_gram(matrix, workspace):
    """Stream a wide FP64 Jacobian through independently scaled column panels."""
    from .gram import mirror_lower_

    n, width = matrix.shape
    h = 1024
    tiles = triton.cdiv(n, 16), triton.cdiv(n, 32)
    # Reuse all buffers across slabs. One extra square holds the FP64 panel reduction.
    per_panel = n * (10 * h + 4 + 8 * n) + tiles[0] * tiles[1]
    depth = min(32, triton.cdiv(width, h), (workspace - 8 * n * n) // per_panel)
    if depth < 4 or n * matrix.stride(0) >= 2**31:
        return None
    with torch.cuda.device(matrix.device):
        digits = matrix.new_empty((10, depth * n, h), dtype=torch.int8)
        powers = matrix.new_empty((depth * n,), dtype=torch.int32)
        flags = matrix.new_empty((*tiles, depth), dtype=torch.bool)
        parts = matrix.new_zeros((depth, n, n))
        gram = matrix.new_zeros((n, n))
        for x in matrix.split(depth * h, dim=1):
            cols, stride = x.shape[1], x.stride(0)
            panels = triton.cdiv(cols, h)
            rows = n * panels
            _split[(rows,)](x, digits, powers, rows, h, None, h, n, cols, stride, 1)
            args = parts, x, x, digits, digits, powers, powers, flags, n, n, h, 0
            grid = (*tiles, panels)
            _panel[grid](*args, None, cols, False, num_warps=2, num_stages=2)
            _retry_wide[grid](parts, x, flags, n, cols, stride, h, num_warps=1, num_stages=2)
            gram.add_(parts[:panels].sum(0))
        mirror_lower_(gram)
        return gram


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
