"""Reduce the diagonal and one-based pivots of packed cuBLAS factors on device."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _multiply(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


@triton.jit
def _polar(
    source, lu, pivots, info, phase, logs, n: tl.constexpr, block: tl.constexpr, cx: tl.constexpr
):
    row = tl.program_id(0)
    k = tl.arange(0, block)
    valid = k < n
    offset = (row.to(tl.int64) * n * n + k * (n + 1)) * (2 if cx else 1)
    re = tl.load(lu + offset, valid, other=1.0)
    pivot = tl.load(pivots + row * n + k, valid, other=0)
    swaps = tl.sum(((pivot != k + 1) & valid).to(tl.int32), 0)
    singular = tl.load(info + row) > 0
    if cx:
        im = tl.load(lu + offset + 1, valid, other=0.0)
        # Normalize by component scale before squaring, including subnormal pivots.
        scale = tl.maximum(tl.abs(re), tl.abs(im))
        denom = tl.where(scale == 0, 1.0, scale)
        r, i = libdevice.div_rn(re, denom), libdevice.div_rn(im, denom)
        norm = tl.sqrt(r * r + i * i)
        safe = tl.where(norm == 0, 1.0, norm)
        pr, pi = tl.reduce((r / safe, i / safe), 0, _multiply)
        parity = 1.0 - 2.0 * (swaps & 1)
        tl.store(phase + 2 * row, tl.where(singular, 0.0, parity * pr))
        tl.store(phase + 2 * row + 1, tl.where(singular, 0.0, parity * pi))
        logabs = libdevice.log(scale) + libdevice.log(safe)
    else:
        negatives = tl.sum((re < 0).to(tl.int32), 0)
        tl.store(phase + row, tl.where(singular, 0.0, 1.0 - 2.0 * ((swaps + negatives) & 1)))
        logabs = libdevice.log(tl.abs(re))
    total = tl.sum(logabs, 0)
    tl.store(logs + row, tl.where(singular, -float("inf"), total))
    # cuBLAS complex pivot scoring can underflow or overflow when squaring.
    # Its real reciprocal can overflow on a nonzero subnormal pivot as well.
    extreme = tl.max(tl.abs(logabs), 0) > 450 * 0.6931471805599453
    if singular | extreme | (libdevice.isfinited(total) == 0):
        _repair(row, source, lu, phase, logs, n, block, cx)


@triton.jit
def _repair(row, source, work, phase, logs, n: tl.constexpr, block: tl.constexpr, cx: tl.constexpr):
    idx = tl.arange(0, block)
    live = idx < n
    stride = 2 if cx else 1
    offset = (row.to(tl.int64) * n * n + idx) * stride
    valid = tl.full((), True, tl.int1)
    # Reuse the disposable vendor factors as column-major scratch. A single warp
    # owns every read/write in a matrix, including rows beyond the first 32.
    for j in range(n):
        pos = offset + j * n * stride
        rr = tl.load(source + pos, live, other=0.0)
        tl.store(work + pos, rr, live)
        valid &= tl.min(libdevice.isfinited(rr).to(tl.int32), 0) != 0
        if cx:
            ii = tl.load(source + pos + 1, live, other=0.0)
            tl.store(work + pos + 1, ii, live)
            valid &= tl.min(libdevice.isfinited(ii).to(tl.int32), 0) != 0
    k = 0
    logabs = tl.full((), 0.0, tl.float64)
    pr = tl.full((), 1.0, tl.float64)
    pi = tl.full((), 0.0, tl.float64)
    while (k < n) & valid:
        pos = offset + k * n * stride
        cr = tl.load(work + pos, live, other=0.0)
        ci = tl.load(work + pos + 1, live, other=0.0) if cx else tl.full((block,), 0.0, tl.float64)
        mag = tl.maximum(tl.abs(cr), tl.abs(ci))
        scale, pivot = tl.max(tl.where(live, mag, -1.0), 0, return_indices=True)
        if scale == 0.0:
            logabs = tl.full((), -float("inf"), tl.float64)
            pr, pi = tl.full((), 0.0, tl.float64), tl.full((), 0.0, tl.float64)
            k = n
        else:
            r = libdevice.div_rn(tl.sum(tl.where(idx == pivot, cr, 0.0), 0), scale)
            i = libdevice.div_rn(tl.sum(tl.where(idx == pivot, ci, 0.0), 0), scale)
            norm2 = r * r + i * i
            norm = tl.sqrt(norm2)
            swap = 1.0 - 2.0 * (tl.sum((live & (idx < pivot)).to(tl.int32), 0) & 1)
            pr, pi = swap * (pr * r - pi * i) / norm, swap * (pr * i + pi * r) / norm
            logabs += libdevice.log(scale) + libdevice.log(norm)
            live &= idx != pivot
            u, v = libdevice.div_rn(cr, scale), libdevice.div_rn(ci, scale)
            fr, fi = (u * r + v * i) / norm2, (v * r - u * i) / norm2
            for j in range(k + 1, n):
                dest = offset + j * n * stride
                ar = tl.load(work + dest, idx < n, other=0.0)
                br = tl.sum(tl.where(idx == pivot, ar, 0.0), 0)
                if cx:
                    ai = tl.load(work + dest + 1, idx < n, other=0.0)
                    bi = tl.sum(tl.where(idx == pivot, ai, 0.0), 0)
                    tl.store(work + dest + 1, ai - (fr * bi + fi * br), live)
                    ar += fi * bi
                tl.store(work + dest, ar - fr * br, live)
            k += 1
    tl.store(logs + row, tl.where(valid, logabs, float("nan")))
    tl.store(phase + row * stride, tl.where(valid, pr, 0.0))
    if cx:
        tl.store(phase + row * stride + 1, tl.where(valid, pi, 0.0))


def slogdet(source, lu, pivots, info):
    """Read one packed matrix per program. Each phase has the input dtype."""
    phase = lu.new_empty(lu.shape[:-2])
    logs = torch.empty_like(phase, dtype=lu.real.dtype)
    n = lu.shape[-1]
    complex_input = lu.is_complex()
    # Triton launches on the current CUDA device, which may differ from the factors' device.
    with torch.cuda.device(lu.device):
        _polar[(logs.numel(),)](
            torch.view_as_real(source) if complex_input else source,
            torch.view_as_real(lu) if complex_input else lu,
            pivots,
            info,
            torch.view_as_real(phase) if complex_input else phase,
            logs,
            n,
            triton.next_power_of_2(n),
            complex_input,
            num_warps=1,
        )
    return torch.return_types.linalg_slogdet((phase, logs))


def roundoff_bound(operations):
    return operations / (2.0**53 - operations)


@triton.jit
def _inverse_preconditioner(Matrix, Inverse, Info, N: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    row, col = lane[:, None], lane[None, :]
    inside = (row < N) & (col < N)
    pointer = batch * N * N
    matrix = tl.load(Matrix + pointer + row * N + col, inside, 0).to(tl.float32)
    reverse = (row == col).to(tl.float32)
    permutation = tl.full((BLOCK,), -1, tl.int32)
    nonfinite = (tl.abs(matrix) >= float("inf")) | (matrix != matrix)
    valid = tl.sum(tl.sum(nonfinite.to(tl.int32), 1), 0) == 0

    # Pivot without moving rows. Each pivot records its column so that the
    # final store writes the inverse in the original coordinate order.
    k = 0
    while (k < N) & valid:
        values = tl.sum(tl.where(col == k, matrix, 0.0), 1)
        active = (lane < N) & (permutation < 0) & (tl.abs(values) < float("inf"))
        weights = tl.where(active, tl.abs(values), -1.0)
        pivot = tl.argmax(weights, 0)
        pivot_row = lane == pivot
        scale = tl.sum(tl.where(pivot_row, values, 0.0), 0)
        usable = (tl.abs(scale) > 0) & (tl.abs(scale) < float("inf"))
        usable &= tl.sum((active & pivot_row).to(tl.int32), 0) == 1
        valid &= usable
        scale = tl.where(usable, scale, 1.0)
        left = tl.sum(tl.where(pivot_row[:, None], matrix, 0.0), 0) / scale
        right = tl.sum(tl.where(pivot_row[:, None], reverse, 0.0), 0) / scale
        matrix = tl.where(pivot_row[:, None], left, matrix - values[:, None] * left)
        reverse = tl.where(pivot_row[:, None], right, reverse - values[:, None] * right)
        permutation = tl.where(pivot_row, k, permutation)
        k += 1

    location = tl.where(valid, permutation, lane)
    tl.store(Inverse + pointer + location[:, None] * N + col, tl.where(valid, reverse, 0), inside)
    tl.store(Info + batch, (~valid).to(tl.int32))


def inverse_preconditioner(matrix):
    """Produce a preconditioner. The caller must verify an FP64 residual."""
    assert matrix.dtype in (torch.float32, torch.float64) and matrix.is_contiguous()
    n = matrix.shape[-1]
    assert matrix.shape[-2] == n and 1 <= n <= 64
    result = torch.empty_like(matrix, dtype=torch.float32)
    info = torch.empty(matrix.shape[:-2], dtype=torch.int32, device=matrix.device)
    _inverse_preconditioner[(info.numel(),)](
        matrix, result, info, n, triton.next_power_of_2(n), num_warps=1 if n <= 32 else 4
    )
    return result, info


@triton.jit
def _fp32_residual_bound(
    R, S, Bound, N: tl.constexpr, BLOCK: tl.constexpr, U32: tl.constexpr, U64: tl.constexpr
):
    index = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    row, col = lane[:, None], lane[None, :]
    inside = (row < N) & (col < N)
    offset = index * N * N + row * N + col
    r = tl.load(R + offset, inside, 0.0)
    source = tl.load(S + offset, inside, 0.0)
    s = source.to(tl.float32)
    normal: tl.constexpr = 2.0**-126
    abs_r, abs_s = tl.abs(r), tl.abs(s)
    valid = ((abs_r >= normal) | (abs_r == 0)) & (abs_r < float("inf"))
    valid &= ((abs_s >= normal) | (abs_s == 0)) & (abs_s < float("inf"))
    usable = tl.sum(tl.sum((inside & ~valid).to(tl.int32), 1), 0) == 0
    result = tl.full((), float("inf"), tl.float64)
    if usable:
        product = tl.dot(r, s, input_precision="ieee", out_dtype=tl.float32).to(tl.float64)
        eye = (row == col).to(tl.float64)
        residual = tl.where(inside, tl.abs(eye - product), 0.0)
        # ||I-RS|| <= ||I-fl(R*S32)|| + ||R|| (||S32-S|| + gamma ||S32||).
        r_norm = tl.max(tl.sum(abs_r.to(tl.float64), 1), 0)
        s_norm = tl.max(tl.sum(abs_s.to(tl.float64), 1), 0)
        cast = tl.max(tl.sum(tl.abs(source - s.to(tl.float64)), 1), 0)
        rounded = tl.max(tl.sum(residual, 1), 0)
        bound = rounded + r_norm * (cast + U32 * s_norm) + 2 * N * N * normal
        result = tl.where(bound >= 0, bound * (1 + U64), float("inf"))
    tl.store(Bound + index, result)


def inverse_residual_bound(inverse, matrix):
    """Return a per-matrix upper bound for the real FP64 residual norm."""
    assert inverse.dtype == torch.float32 and matrix.dtype == torch.float64
    assert matrix.shape == inverse.shape and matrix.is_contiguous() and inverse.is_contiguous()
    order = matrix.shape[-1]
    assert 1 <= order <= 64 and matrix.shape[-2] == order
    out = matrix.new_empty(matrix.shape[:-2])
    block = max(16, triton.next_power_of_2(order))
    dot_rounds = 2 * order + 2
    gamma32 = dot_rounds / (2.0**24 - dot_rounds)
    _fp32_residual_bound[(out.numel(),)](
        inverse, matrix, out, order, block, gamma32, roundoff_bound(4 * order + 32), num_warps=4
    )
    return out


@triton.jit
def _fp64_residual_bound(
    R,
    S,
    Bound,
    Uncertain,
    D: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    DOT_PAD: tl.constexpr,
    SUM_PAD: tl.constexpr,
):
    index = tl.program_id(0)
    if tl.load(Uncertain + index // D):
        lane = tl.arange(0, BLOCK)
        row, col = lane[:, None], lane[None, :]
        inside = (row < N) & (col < N)
        offset = index * N * N + row * N + col
        r = tl.load(R + offset, inside, 0).to(tl.float64)
        s = tl.load(S + offset, inside, 0)
        product = tl.dot(r, s, input_precision="ieee", out_dtype=tl.float64)
        residual = tl.where(inside, tl.abs((row == col).to(tl.float64) - product), 0.0)
        r_norm = tl.max(tl.sum(tl.abs(r), 1), 0)
        s_norm = tl.max(tl.sum(tl.abs(s), 1), 0)
        bound = (tl.max(tl.sum(residual, 1), 0) + DOT_PAD * (1 + r_norm * s_norm)) * SUM_PAD
        old = tl.load(Bound + index)
        tl.store(Bound + index, tl.where(bound >= 0, tl.minimum(bound, old), old))


def refine_residual_bound(inverse, matrix, bound, uncertain):
    """Replace bounds only for uncertain walkers, retaining the tighter certificate."""
    count, order = matrix.shape[-3:-1]
    _fp64_residual_bound[(bound.numel(),)](
        inverse,
        matrix,
        bound,
        uncertain,
        count,
        order,
        max(16, triton.next_power_of_2(order)),
        roundoff_bound(2 * order + 2),
        1 + roundoff_bound(4 * order + 32),
        num_warps=8,
    )


@triton.jit
def _certify_signed_logs(
    Phase,
    Logs,
    Info,
    Residual,
    Trace,
    Weighted,
    Sign,
    Log,
    Limit,
    D: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    BOUND_PAD: tl.constexpr,
    SUM_PAD: tl.constexpr,
    ULP_PAD: tl.constexpr,
):
    walker = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    valid = j < D
    offset = walker * D + j
    residual = tl.load(Residual + offset, valid, 0.0)
    info = tl.load(Info + offset, valid, 0)
    safe = (info == 0) & (residual >= 0) & (residual < 1)
    denom = tl.where(safe, 1 - residual, 1.0)
    trace = tl.load(Trace + offset, valid, 0.0)
    weighted = tl.load(Weighted + offset, valid, 0.0)
    q = libdevice.div_rn(weighted, denom) * BOUND_PAD
    safe &= (q >= 0) & (q < 1)
    q = tl.where(safe, q, 0.0)
    bound = (trace + N * residual * q + libdevice.div_rn(N * q * q, 2 * (1 - q))) * SUM_PAD
    bound = tl.where(safe, bound, float("inf"))

    phase = tl.load(Phase + offset, valid, 0.0)
    logs = tl.load(Logs + offset, valid, -float("inf"))
    peak = tl.max(logs, 0)
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    terms = phase * libdevice.exp(logs - peak)
    total = tl.sum(terms, 0)
    size = tl.sum(tl.abs(terms), 0)
    error = tl.sum(tl.abs(terms) * libdevice.expm1(bound), 0) * SUM_PAD + ULP_PAD * size
    ratio = libdevice.div_rn(error, tl.abs(total))
    accurate = (tl.sum((valid & ~safe).to(tl.int32), 0) == 0) & (ratio >= 0) & (ratio < 1)
    log_error = -libdevice.log1p(-tl.where(accurate, ratio, 0.0)) * SUM_PAD
    limit = tl.where(accurate, log_error, float("inf"))
    sign = (total > 0).to(tl.float64) - (total < 0).to(tl.float64)
    tl.store(Sign + walker, sign)
    tl.store(Log + walker, peak + libdevice.log(tl.abs(total)))
    tl.store(Limit + walker, limit)


def certify_signed_logs(phase, logs, info, residual, trace, weighted, order):
    """Return one sign, log magnitude and conservative error bound per walker."""
    assert phase.ndim == 2 and phase.shape == logs.shape == residual.shape
    assert all(x.is_contiguous() for x in (phase, logs, info, residual, trace, weighted))
    walkers, count = phase.shape
    signs = torch.empty(walkers, dtype=phase.dtype, device=phase.device)
    values, limits = torch.empty_like(signs), torch.empty_like(signs)
    _certify_signed_logs[(walkers,)](
        phase,
        logs,
        info,
        residual,
        trace,
        weighted,
        signs,
        values,
        limits,
        count,
        order,
        triton.next_power_of_2(count),
        1 + roundoff_bound(8),
        1 + roundoff_bound(16),
        roundoff_bound(2 * count),
        num_warps=1,
    )
    return signs, values, limits


@triton.jit
def _repair_masked(
    source, scratch, retry, phases, logs, D: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    matrix = tl.program_id(0)
    if tl.load(retry + matrix // D):
        # One warp per matrix. _repair supports pivot scaling and exact nodes.
        _repair(matrix, source, scratch, phases, logs, N, BLOCK, False)


def repair_masked(source, retry):
    """Factor the selected FP64 Slaters and give other rows zero weight."""
    determinants, order = source.shape[1:3]
    phases = source.new_zeros(source.shape[:2])
    logs = source.new_full(source.shape[:2], -torch.inf)
    _repair_masked[(phases.numel(),)](
        source,
        torch.empty_like(source),
        retry,
        phases,
        logs,
        determinants,
        order,
        triton.next_power_of_2(order),
        num_warps=1,
    )
    return phases, logs
