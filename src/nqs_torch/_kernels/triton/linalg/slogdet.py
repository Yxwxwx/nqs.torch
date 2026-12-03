"""Reduce the diagonal and one-based pivots of packed vendor LU factors on device."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _multiply(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


@triton.jit
def _polar(
    source,
    lu,
    pivots,
    info,
    phase,
    logs,
    flags,
    n: tl.constexpr,
    block: tl.constexpr,
    cx: tl.constexpr,
    DEVICE_REPAIR: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, block)
    valid = k < n
    offset = (row.to(tl.int64) * n * n + k * (n + 1)) * (2 if cx else 1)
    re = tl.load(lu + offset, valid, other=1.0)
    pivot = tl.load(pivots + row * n + k, valid, other=0)
    swaps = tl.sum(((pivot != k + 1) & valid).to(tl.int32), 0)
    status = tl.load(info + row)
    singular = status > 0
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
    flagged = singular | extreme | (libdevice.isfinited(total) == 0)
    if DEVICE_REPAIR:
        if flagged:
            _repair(row, source, lu, phase, logs, n, block, cx)
    else:
        # The MUSA adapter excludes nonfinite inputs from muBLAS and marks them -1.
        tl.store(flags + row, flagged | (status < 0))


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
    in_kernel_repair = lu.device.type != "musa"
    flags = logs if in_kernel_repair else torch.empty_like(logs, dtype=torch.bool)
    _polar[(logs.numel(),)](
        torch.view_as_real(source) if complex_input else source,
        torch.view_as_real(lu) if complex_input else lu,
        pivots,
        info,
        torch.view_as_real(phase) if complex_input else phase,
        logs,
        flags,
        n,
        triton.next_power_of_2(n),
        complex_input,
        in_kernel_repair,
        num_warps=1,
    )
    if not in_kernel_repair:
        # Triton-MUSA 3.2 aborts while lowering the conditional FP64 pivot loop.
        from ...torch._musa_lu import repair_polar

        repair_polar(source, flags, phase, logs)
    return torch.return_types.linalg_slogdet((phase, logs))
