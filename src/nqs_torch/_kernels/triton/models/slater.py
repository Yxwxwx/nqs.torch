"""Gather occupied rows and combine real determinant factors on the GPU."""

from math import inf, nextafter

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _add_gather(
    projected,
    base,
    occupied,
    slater,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    batch = (program // TILES).to(tl.int64)
    out = program % TILES * BLOCK + tl.arange(0, BLOCK)
    valid = out < D * N * N
    row = tl.load(occupied + batch * N + out // N % N, valid, 0)
    address = (out // (N * N) * M + row) * N + out % N
    valid_row = valid & (row < M)
    value = tl.load(projected + batch * (D * M * N) + address, valid_row, float("nan")).to(
        slater.dtype.element_ty
    )
    value += tl.load(base + address, valid_row, 0)
    tl.store(slater + batch * (D * N * N) + out, value, valid)


def add_gather(projected, orbitals, occupied):
    """Read contiguous [B,D,M,N] projections and write [B,D,N,N] Slaters."""
    batch, determinants, modes, electrons = projected.shape
    slater = orbitals.new_empty((batch, determinants, electrons, electrons))
    tiles = triton.cdiv(determinants * electrons**2, 256)
    with torch.cuda.device(projected.device):
        _add_gather[(batch * tiles,)](
            projected, orbitals, occupied, slater, determinants, modes, electrons, tiles, 256
        )
    return slater


@triton.jit(do_not_specialize=["B"])
def _invert_rows(
    occupied,
    inverse,
    slater,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    walker, slot = position // N, position % N
    row = tl.load(occupied + walker * S0 + slot * S1, walker < B, M).to(tl.int32)
    valid = (0 <= row) & (row < M)
    tl.store(inverse + walker * M + row, position, (walker < B) & valid)
    invalid = (walker < B) & ~valid
    if tl.sum(invalid.to(tl.int32), 0) != 0:
        column = tl.arange(0, triton.next_power_of_2(N))
        for determinant in tl.static_range(D):
            address = ((walker * D + determinant) * N + slot) * N
            tl.store(
                slater + address[:, None] + column[None, :],
                float("nan"),
                invalid[:, None] & (column[None, :] < N),
            )


@triton.jit(do_not_specialize=["B"])
def _compact_rows(inverse, packed, counts, B, M: tl.constexpr, P: tl.constexpr):
    mode, panel = tl.program_id(0), tl.program_id(1)
    walker = panel * P + tl.arange(0, P)
    position = tl.load(inverse + walker * M + mode, walker < B, -1)
    valid = position >= 0
    destination = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    group = panel * M + mode
    tl.store(packed + group * P + destination, position, valid)
    tl.store(counts + group, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _project_occupied(
    x,
    weight,
    bias,
    base,
    packed,
    counts,
    slater,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    TILE: tl.constexpr,
):
    start = tl.program_id(0) * TILE
    group = tl.program_id(1)
    columns = tl.program_id(2)
    determinant = columns // tl.cdiv(N, TILE)
    length = tl.load(counts + group)
    if start < length:
        lane = tl.arange(0, TILE)
        row = start + lane
        col = columns % tl.cdiv(N, TILE) * TILE + lane
        location = tl.load(packed + group * P + row, row < length, 0)
        weight_row = (determinant * M + group % M) * N + col
        # Each tile shares one orbital's weights across its occupied walkers.
        accumulator = tl.zeros((TILE, TILE), tl.float64)
        for start_k in range(tl.cdiv(K, TILE)):
            k = start_k * TILE + lane
            a = tl.load(x + (location[:, None] // N) * K + k[None, :], k[None, :] < K, 0)
            b = tl.load(
                weight + weight_row[None, :] * K + k[:, None],
                (col[None, :] < N) & (k[:, None] < K),
                0,
            )
            accumulator = tl.dot(a, b, accumulator, input_precision="ieee", out_dtype=tl.float64)
        projected = accumulator + tl.load(bias + weight_row, col < N, 0)[None, :]
        total = projected + tl.load(base + weight_row, col < N, 0)[None, :]
        destination = ((location // N * D + determinant) * N + location % N) * N
        tl.store(
            slater + destination[:, None] + col[None, :],
            total,
            (row[:, None] < length) & (col[None, :] < N),
        )


def _pack_occupied(orbitals, occupied, panel):
    batch = len(occupied)
    determinants, modes, order = orbitals.shape
    panels = triton.cdiv(batch, panel)
    slater = orbitals.new_empty((batch, determinants, order, order))
    inverse = torch.full((batch, modes), -1, dtype=torch.int32, device=orbitals.device)
    packed = inverse.new_empty((panels, modes, panel))
    counts = inverse.new_empty((panels, modes))
    _invert_rows[(triton.cdiv(batch * order, 32),)](
        occupied,
        inverse,
        slater,
        batch,
        modes,
        order,
        determinants,
        *occupied.stride(),
        32,
        num_warps=1,
    )
    _compact_rows[(modes, panels)](inverse, packed, counts, batch, modes, panel)
    return slater, packed, counts


def project_occupied(hidden, weight, bias, orbitals, occupied):
    """Return FP64 [B,D,N,N] Slaters from unique sorted occupied mode IDs [B,N]."""
    determinants, modes, order = orbitals.shape
    # One full capacity panel per orbital. Occupation counts stay on device.
    panel, tile = 128, 16
    with torch.cuda.device(hidden.device):
        slater, packed, counts = _pack_occupied(orbitals, occupied, panel)
        _project_occupied[(panel // tile, counts.numel(), determinants * triton.cdiv(order, tile))](
            hidden,
            weight,
            bias,
            orbitals,
            packed,
            counts,
            slater,
            modes,
            order,
            determinants,
            hidden.shape[-1],
            panel,
            tile,
        )
    return slater


@triton.jit
def _signed_logsum(
    signs,
    logs,
    output,
    batch,
    S0: tl.constexpr,
    S1: tl.constexpr,
    L0: tl.constexpr,
    L1: tl.constexpr,
    TERMS: tl.constexpr,
    BLOCK: tl.constexpr,
    STABLE_SUBTRACTION: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = row < batch
    a = tl.load(logs + row * L0, active, -float("inf"))
    sa = tl.load(signs + row * S0, active, 0)
    if TERMS == 2:
        b = tl.load(logs + row * L0 + L1, active, -float("inf"))
        sb = tl.load(signs + row * S0 + S1, active, 0)
        peak = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
    else:
        peak = a
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    total = sa * libdevice.exp(a - peak)
    if TERMS == 2:
        total += sb * libdevice.exp(b - peak)
        if STABLE_SUBTRACTION:
            # exp(log_small - log_large) rounds near one at a cancellation node.
            opposite = (sa * sb < 0) & (libdevice.isfinited(peak) != 0)
            dominant_sign = tl.where(a < b, sb, sa)
            difference = -libdevice.expm1(-tl.abs(a - b))
            total = tl.where(opposite, dominant_sign * difference, total)
    tl.store(output + 2 * row, peak + libdevice.log(tl.abs(total)), active)
    tl.store(
        output + 2 * row + 1,
        tl.where(total < 0, tl.full((), 3.141592653589793, tl.float64), 0.0),
        active,
    )


def signed_logsum(signs, logabs, *, stable_subtraction=False):
    """Return [(log magnitude, phase)] for one or two signed Slater terms per row."""
    output = logabs.new_empty((len(logabs), 2))
    if len(logabs):
        with torch.cuda.device(logabs.device):
            _signed_logsum[(triton.cdiv(len(logabs), 128),)](
                signs,
                logabs,
                output,
                len(logabs),
                *signs.stride(),
                *logabs.stride(),
                logabs.shape[1],
                128,
                stable_subtraction,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return torch.view_as_complex(output)


@triton.jit
def _split_projection_digits(
    source,
    digits,
    exponents,
    maxima,
    ROWS,
    K: tl.constexpr,
    SLICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    value = tl.load(source + row * K + k, k < K, 0.0)
    bits = tl.abs(value).to(tl.uint64, bitcast=True)
    exponent = (bits >> 52).to(tl.int32)
    largest_bits = tl.max(bits, 0)
    largest = (largest_bits >> 52).to(tl.int32)
    smallest = tl.min(tl.where(bits == 0, 2047, exponent), 0)
    # 4096 is an out-of-band exponent. The caller retries this tile in FP64.
    unsafe = (largest == 2047) | (smallest == 0) | (largest - smallest >= 50)
    scale = tl.where(largest == 0, 0, largest - 1020)
    sane_value = tl.where(unsafe, 0.0, value)
    fixed = libdevice.llrint(libdevice.ldexp(sane_value, SLICES * 8 - scale)).to(
        tl.uint64, bitcast=True
    )
    offset: tl.constexpr = ((1 << (SLICES * 8)) - 1) // 255 * 128
    biased = fixed + tl.full((), offset, tl.uint64)
    tl.store(exponents + row, tl.where(unsafe, 4096, scale))
    tl.store(maxima + row, largest_bits.to(tl.float64, bitcast=True))
    for digit in tl.static_range(SLICES):
        digit_value = ((biased >> (8 * (SLICES - 1 - digit))) & 255).to(tl.int32) - 128
        tl.store(digits + (digit * ROWS + row) * K + k, digit_value.to(tl.int8), k < K)


@triton.jit
def _project_int8_tiles(
    x,
    weight,
    x_power,
    w_power,
    bias,
    orbitals,
    packed,
    counts,
    out,
    retry,
    B,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    SLICES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0) * BM
    segment = tl.program_id(1)
    columns = tl.program_id(2)
    tile = tl.program_id(0) + tl.num_programs(0) * (segment + tl.num_programs(1) * columns)
    det = columns // tl.cdiv(N, BN)
    length = tl.load(counts + segment)
    bad_tile = False
    if start < length:
        row = start + tl.arange(0, BM)
        col = columns % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
        location = tl.load(packed + segment * P + row, row < length, 0)
        walker = location // N
        output_row = (det * M + segment % M) * N + col
        lanes = tl.arange(0, 2 * BK)
        k = lanes % BK
        ax = walker[:, None] * K + k[None, :]
        aw = output_row[None, :] * K + k[:, None]
        total = tl.zeros((BM, BN), tl.float64)
        # Pair products of the same radix weight along K. The full diagonal
        # fits in INT32 even when every signed digit has maximum magnitude.
        tl.static_assert(SLICES * K * 128 * 128 < 2**31)
        for flipped in range(SLICES):
            diagonal = SLICES - flipped - 1
            same_scale = tl.zeros((BM, BN), tl.int32)
            for start_digit in range(0, diagonal + 1, 2):
                a = start_digit + lanes // BK
                valid = (k < K) & (a <= diagonal)
                left = tl.load(x + a[None, :] * B * K + ax, valid[None, :], 0)
                right = tl.load(
                    weight + (diagonal - a[:, None]) * (D * M * N * K) + aw,
                    valid[:, None] & (col[None, :] < N),
                    0,
                )
                same_scale = tl.dot(left, right, same_scale, out_dtype=tl.int32)
            total = tl.fma(total, 0.00390625, same_scale.to(tl.float64))
        ex = tl.load(x_power + walker)
        ew = tl.load(w_power + output_row, col < N, 0)
        scale = ex[:, None] + ew[None, :]
        usable = (ex[:, None] != 4096) & (ew[None, :] != 4096) & (tl.abs(scale) <= 960)
        scale = tl.where(usable, scale, 0)
        rescaled = libdevice.ldexp(total, scale - 16)
        projected = rescaled + tl.load(bias + output_row, col < N, 0)[None, :]
        summed = projected + tl.load(orbitals + output_row, col < N, 0)[None, :]
        destination = ((walker * D + det) * N + location % N) * N
        threshold = libdevice.ldexp(tl.full((), 1.0, tl.float64), scale - 26)
        good = usable & (tl.minimum(tl.abs(projected), tl.abs(summed)) > threshold)
        good &= libdevice.isfinited(summed) != 0
        valid = (row[:, None] < length) & (col[None, :] < N)
        bad_tile = tl.sum(tl.sum((valid & ~good).to(tl.int32), 0), 0) != 0
        tl.store(
            out + destination[:, None] + col[None, :],
            summed,
            valid,
        )
    tl.store(retry + tile, bad_tile)


@triton.jit
def _restore_fp64_tiles(
    hidden,
    weight,
    bias,
    orbitals,
    packed,
    counts,
    out,
    retry,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
):
    start = tl.program_id(0) * BM
    segment = tl.program_id(1)
    columns = tl.program_id(2)
    tile = tl.program_id(0) + tl.num_programs(0) * (segment + tl.num_programs(1) * columns)
    if tl.load(retry + tile):
        length = tl.load(counts + segment)
        row = start + tl.arange(0, BM)
        col = columns % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
        det = columns // tl.cdiv(N, BN)
        location = tl.load(packed + segment * P + row, row < length, 0)
        walker = location // N
        output_row = (det * M + segment % M) * N + col
        value = tl.zeros((BM, BN), tl.float64)
        for block in range(tl.cdiv(K, 16)):
            k = block * 16 + tl.arange(0, 16)
            x = tl.load(hidden + walker[:, None] * K + k[None, :], k[None, :] < K, 0)
            w = tl.load(
                weight + output_row[None, :] * K + k[:, None],
                (k[:, None] < K) & (col[None, :] < N),
                0,
            )
            value = tl.dot(x, w, value, input_precision="ieee", out_dtype=tl.float64)
        value += tl.load(bias + output_row, col < N, 0)[None, :]
        value += tl.load(orbitals + output_row, col < N, 0)[None, :]
        destination = ((walker * D + det) * N + location % N) * N
        tl.store(
            out + destination[:, None] + col[None, :],
            value,
            (row[:, None] < length) & (col[None, :] < N),
        )


def _projection_digits(value, slices):
    rows, width = value.shape
    digits = value.new_empty((slices, rows, width), dtype=torch.int8)
    exponents = value.new_empty((rows,), dtype=torch.int32)
    maxima = value.new_empty((rows,))
    _split_projection_digits[(rows,)](
        value,
        digits,
        exponents,
        maxima,
        rows,
        width,
        slices,
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return digits, exponents, maxima


@triton.jit
def _projection_error_bound(
    R,
    HX,
    WX,
    HX_EXP,
    WX_EXP,
    Bias,
    Base,
    Occupied,
    OutTrace,
    OutNorm,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SB: tl.constexpr,
    SD: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    BLOCK: tl.constexpr,
    DIGIT_FACTOR: tl.constexpr,
    DOT_FACTOR: tl.constexpr,
    AFFINE_FACTOR: tl.constexpr,
    SUM_FACTOR: tl.constexpr,
):
    matrix = tl.program_id(0)
    batch, det = matrix // D, matrix % D
    lane = tl.arange(0, BLOCK)
    active = lane < N
    orbit = tl.load(Occupied + batch * N + lane, active, 0)
    # Missing occupations are marked with M and produce an invalid Slater row.
    valid = (active & (orbit >= 0) & (orbit < M))[:, None] & active[None, :]
    wrow = (det * M + orbit[:, None]) * N + lane[None, :]
    activation_max = tl.load(HX + batch)
    activation_exponent = tl.load(HX_EXP + batch)
    weight_max = tl.load(WX + wrow, valid, 0.0)
    weight_exponent = tl.load(WX_EXP + wrow, valid, 0)
    # Nonzero rows use the encoder's frexp exponent plus two. An unsafe
    # exponent makes the envelope infinite, sending the walker to FP64.
    scale = tl.where(activation_max == 0, 2, activation_exponent) + tl.where(
        weight_max == 0, 2, weight_exponent
    )
    product = K * activation_max * weight_max
    digit_error = libdevice.ldexp(tl.full((BLOCK, BLOCK), DIGIT_FACTOR, tl.float64), scale)
    error = digit_error + DOT_FACTOR * product
    affine = tl.abs(tl.load(Bias + wrow, valid, 0.0)) + tl.abs(tl.load(Base + wrow, valid, 0.0))
    error += AFFINE_FACTOR * (product + error + affine)
    error = tl.where(valid, error, 0.0)
    roffset = batch * SB + det * SD + lane[:, None] * SR + lane[None, :] * SC
    inv = tl.abs(tl.load(R + roffset, valid, 0.0).to(tl.float64))
    weighted = tl.max(tl.sum(inv * tl.sum(error, 1)[None, :], 1), 0)
    trace = tl.sum(tl.sum(inv * tl.trans(error), 1), 0)
    tl.store(OutNorm + matrix, weighted * SUM_FACTOR)
    tl.store(OutTrace + matrix, trace * SUM_FACTOR)


@triton.jit
def _select_retry_rows(Packed, Counts, Retry, Redo, RedoCounts, N: tl.constexpr, P: tl.constexpr):
    group = tl.program_id(0)
    i = tl.arange(0, P)
    count = tl.load(Counts + group)
    active = i < count
    row = tl.load(Packed + group * P + i, active, 0)
    take = active & tl.load(Retry + row // N, active, False)
    end = tl.cumsum(take.to(tl.int32), 0)
    tl.store(Redo + group * P + end - 1, row, take)
    tl.store(RedoCounts + group, tl.sum(take.to(tl.int32), 0))


_PROJECTION_DIGITS = 7
_LOG_ERROR_LIMIT = 1e-9


def _scaled_digit_error():
    from ..linalg.slogdet import roundoff_bound

    # The omitted radix-256 diagonals, bin rounding, and FP64 Horner rounding.
    tail = sum(
        128**2 * 256.0 ** (-(i + j))
        for i in range(1, _PROJECTION_DIGITS + 1)
        for j in range(1, _PROJECTION_DIGITS + 1)
        if i + j > _PROJECTION_DIGITS + 1
    )
    unit = 256.0 ** (-_PROJECTION_DIGITS)
    rounding = (unit + unit**2) / 4
    horner = roundoff_bound(2 * _PROJECTION_DIGITS) * (128 / 255) ** 2
    return nextafter(tail + rounding + horner, inf)


_SCALED_DIGIT_ERROR = _scaled_digit_error()


def _int8_slater(hidden, weight, bias, orbitals, occupied, panel, tile):
    batch, width = hidden.shape
    determinants, modes, order = orbitals.shape
    columns = 32
    slater, packed, counts = _pack_occupied(orbitals, occupied, panel)
    x, x_exp, x_max = _projection_digits(hidden, _PROJECTION_DIGITS)
    w, w_exp, w_max = _projection_digits(weight, _PROJECTION_DIGITS)
    grid = panel // tile, counts.numel(), determinants * triton.cdiv(order, columns)
    retry = hidden.new_empty((grid[0] * grid[1] * grid[2],), dtype=torch.bool)
    _project_int8_tiles[grid](
        x,
        w,
        x_exp,
        w_exp,
        bias,
        orbitals,
        packed,
        counts,
        slater,
        retry,
        batch,
        determinants,
        modes,
        order,
        width,
        panel,
        _PROJECTION_DIGITS,
        tile,
        columns,
        triton.next_power_of_2(width),
        num_warps=4,
        num_stages=1,
    )
    _restore_fp64_tiles[grid](
        hidden,
        weight,
        bias,
        orbitals,
        packed,
        counts,
        slater,
        retry,
        modes,
        order,
        width,
        panel,
        tile,
        columns,
        determinants,
        num_warps=4,
    )
    return slater, packed, counts, (x_max, w_max, x_exp, w_exp)


def _certify_projection(
    slater,
    width,
    bias,
    orbitals,
    occupied,
    scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
):
    from nqs_torch.linalg import slogdet

    from ..linalg.slogdet import (
        certify_signed_logs,
        inverse_preconditioner,
        inverse_residual_bound,
        refine_residual_bound,
        roundoff_bound,
    )

    determinants, modes, order = orbitals.shape
    inverse, info = inverse_preconditioner(slater)
    residual = inverse_residual_bound(inverse, slater)
    trace, weighted = torch.empty_like(residual), torch.empty_like(residual)
    stride_batch, stride_det, stride_row, stride_col = inverse.stride()
    _projection_error_bound[(residual.numel(),)](
        inverse,
        *scales,
        bias,
        orbitals,
        occupied,
        trace,
        weighted,
        determinants,
        modes,
        order,
        width,
        stride_batch,
        stride_det,
        stride_row,
        stride_col,
        triton.next_power_of_2(order),
        width * _SCALED_DIGIT_ERROR,
        roundoff_bound(2 * width),
        2 * roundoff_bound(4),
        1 + roundoff_bound(2 * order * order + 32),
        num_warps=4,
    )
    sign, logs = slogdet(slater)
    _, _, limit = certify_signed_logs(sign, logs, info, residual, trace, weighted, order)
    refine_residual_bound(inverse, slater, residual, ~(limit <= _LOG_ERROR_LIMIT))
    sign, logs, limit = certify_signed_logs(sign, logs, info, residual, trace, weighted, order)
    return sign, logs, ~(limit <= _LOG_ERROR_LIMIT)


def certified_projection_log(hidden, weight, bias, orbitals, occupied):
    """Return signed log amplitudes, recomputing uncertified rows in FP64."""
    from ..linalg.slogdet import repair_masked

    determinants, modes, order = orbitals.shape
    panel, tile = 128, 16
    with torch.cuda.device(hidden.device):
        slater, packed, counts, scales = _int8_slater(
            hidden, weight, bias, orbitals, occupied, panel, tile
        )
        sign, logs, retry = _certify_projection(
            slater, hidden.shape[-1], bias, orbitals, occupied, scales
        )
        # Retain the original panel capacity, letting counts keep the retry on-device.
        compact, selected = torch.empty_like(packed), torch.empty_like(counts)
        _select_retry_rows[(counts.numel(),)](
            packed, counts, retry, compact, selected, order, panel, num_warps=4
        )
        _project_occupied[(panel // tile, counts.numel(), determinants * triton.cdiv(order, tile))](
            hidden,
            weight,
            bias,
            orbitals,
            compact,
            selected,
            slater,
            modes,
            order,
            determinants,
            hidden.shape[-1],
            panel,
            tile,
        )
        phases, magnitudes = repair_masked(slater, retry)
        reference = signed_logsum(phases, magnitudes, stable_subtraction=True)
        guarded = torch.complex(logs, (sign < 0).to(logs.dtype) * torch.pi)
        return torch.where(retry, reference, guarded)
