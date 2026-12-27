"""Fused scaled log-ratio and segmented reduction in FP64 or complex128."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .._complex import load_parts


@triton.jit
def _signed_polar(logs, unit, scale, status, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    re = tl.load(logs + 2 * i, i < n, 0.0)
    im = tl.load(logs + 2 * i + 1, i < n, 0.0)
    node = re == -float("inf")
    nan = (re != re) | (im != im)
    bad = (re == float("inf")) | ((tl.abs(im) == float("inf")) & ~node)
    # Keep the same precedence as the portable path, including NaN on a node.
    code = tl.max(tl.where(nan, 2, bad.to(tl.int32)), 0)
    if code != 0:
        tl.atomic_max(status, code)
    phase = tl.where(node | nan | bad, 0.0, im)
    tl.store(unit + i, tl.where(node, 0.0, libdevice.cos(phase)), i < n)
    tl.store(scale + i, tl.where(node, 0.0, re), i < n)


def signed_polar(logs, status):
    """Convert a contiguous complex128 tile and update one zeroed int32 flag."""
    n = logs.numel()
    unit = torch.empty_like(logs.real, memory_format=torch.contiguous_format)
    scale = torch.empty_like(unit)
    with torch.cuda.device(logs.device):
        _signed_polar[(triton.cdiv(n, 256),)](torch.view_as_real(logs), unit, scale, status, n, 256)
    return unit, scale


@triton.jit
def _polar_term(amp, scale, inv, val, weight, i, mask, col, K: tl.constexpr, S: tl.constexpr):
    p = tl.load(inv + i, mask, 0).to(tl.int64) * K + col
    a = tl.load(amp + p, mask, 0.0)
    v = tl.load(val + i, mask, 0.0)
    s = tl.load(scale + p * S, mask, 0.0)
    valid = mask & (a != 0) & (v != 0)
    log = tl.where(valid, libdevice.log(tl.abs(v)) + s, -float("inf"))
    if weight is not None:
        log += tl.load(weight + i, mask, 0.0)
    return tl.where(valid, tl.where(v < 0, -a, a), 0.0), log


@triton.jit
def _at_peak(a, log, peak):
    delta = tl.where(log > peak, 0.0, log - peak)
    return tl.where(a != 0, a * libdevice.exp(delta), 0.0)


@triton.jit
def _polar_rows(
    diag,
    ptr,
    val,
    amp,
    scale,
    inv,
    weight,
    center,
    peak,
    terms,
    n,
    K: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    row, col = pid // K, pid % K
    start = tl.load(ptr + row)
    stop = tl.load(ptr + row + 1)
    a, d = _polar_term(amp, scale, inv, diag, None, row, True, col, K, S)
    # Retain the first tile across the peak reduction. Only long tails need a second read.
    lanes = tl.arange(0, B)
    i = start + lanes
    u, t = _polar_term(amp, scale, inv + n, val, weight, i, i < stop, col, K, S)
    # A nonfinite row maximum resets the gauge to zero, including NaN in any term.
    m = tl.maximum(tl.where(d != d, float("inf"), d), tl.max(tl.where(t != t, float("inf"), t), 0))
    for j in range(start + B, stop, B):
        idx = j + lanes
        _, tail = _polar_term(amp, scale, inv + n, val, weight, idx, idx < stop, col, K, S)
        m = tl.maximum(m, tl.max(tl.where(tail != tail, float("inf"), tail), 0))
    m = tl.where(tl.abs(m) < float("inf"), m, 0.0)
    tl.store(peak + pid, m)
    tl.store(center + pid, _at_peak(a, d, m))
    tl.store(terms + i * K + col, _at_peak(u, t, m), i < stop)
    for j in range(start + B, stop, B):
        idx = j + lanes
        sign, tail = _polar_term(amp, scale, inv + n, val, weight, idx, idx < stop, col, K, S)
        tl.store(terms + idx * K + col, _at_peak(sign, tail, m), idx < stop)


def indexed_polar_rows(diag, offsets, values, amp, scale, inverse, log_multiplier):
    """Read distinct real columns through the inverse map without expanding both polar arrays."""
    n = len(diag)
    k = amp.size(1)
    data = (diag, values, amp, scale)
    if log_multiplier is not None:
        if log_multiplier.shape != values.shape:
            return None
        data += (log_multiplier,)
    if (
        n < 64
        or not 1 <= k <= 8
        or n * k >= 2**31
        or diag.shape != (n,)
        or values.ndim != 1
        or offsets.shape != (n + 1,)
        or offsets.dtype != torch.int64
        or inverse.shape != (n + len(values),)
        or inverse.dtype not in (torch.int32, torch.int64)
        or scale.shape != amp.shape
        or scale.stride() not in ((k, 1), (2 * k, 2))
        or any(x.dtype != torch.float64 for x in data)
        or any(
            x.device != amp.device or x.is_neg() or (x is not scale and not x.is_contiguous())
            for x in (*data, offsets, inverse)
        )
    ):
        return None
    if not bool(
        (offsets[0] == 0) & (offsets[-1] == len(values)) & (offsets[1:] >= offsets[:-1]).all()
    ):
        raise ValueError("invalid polar row offsets")
    center = amp.new_empty(n, k)
    peak = torch.empty_like(center)
    terms = amp.new_empty(len(values), k)
    block = min(2048, max(512, triton.next_power_of_2((len(values) + n - 1) // n)))
    with torch.cuda.device(amp.device):
        _polar_rows[(n * k,)](
            diag,
            offsets,
            values,
            amp,
            scale,
            inverse,
            log_multiplier,
            center,
            peak,
            terms,
            n,
            k,
            scale.stride(1),
            block,
            num_warps=16 if block == 2048 else 4,
            enable_fp_fusion=False,
        )
    # Preserve the per-row summation order, including contributions below one diagonal ULP.
    center.add_(torch.segment_reduce(terms, "sum", offsets=offsets))
    return center, peak


@triton.jit
def _invalid(magnitude, phase):
    return (
        (magnitude != magnitude)
        | (magnitude == float("inf"))
        | ((magnitude != -float("inf")) & ((phase != phase) | (tl.abs(phase) == float("inf"))))
    )


@triton.jit
def _local(
    diag,
    offsets,
    val,
    log_multiplier,
    log,
    inverse,
    output,
    status,
    batch,
    edge_count,
    padded: tl.constexpr,
    slots: tl.constexpr,
    complex_log: tl.constexpr,
    complex_value: tl.constexpr,
    mapped: tl.constexpr,
    weighted: tl.constexpr,
    validate: tl.constexpr,
    capacity: tl.constexpr,
    R: tl.constexpr,
    TILES: tl.constexpr,
):
    row = tl.program_id(0)
    if padded:
        start = row * slots
        end = start + slots
    else:
        start = tl.load(offsets + row)
        end = tl.load(offsets + row + 1)
    valid = True
    if validate:
        valid = (start >= 0) & (end >= start) & (end <= edge_count) & (end - start <= capacity)
        valid &= ((row != 0) | (start == 0)) & ((row + 1 != batch) | (end == edge_count))
        start = tl.where(valid, start, 0)
        end = tl.where(valid, end, 0)
    if TILES == 1:
        slot = row
    else:
        tile = tl.program_id(1)
        start += tile * R
        slot = row * TILES + tile
    i = start + tl.arange(0, R)
    ref = tl.load(inverse + row) if mapped else row
    j = tl.load(inverse + batch + i, i < end, 0) if mapped else batch + i
    if complex_log:
        x = tl.load(log + 2 * ref)
        y = tl.load(log + 2 * j, i < end, -float("inf"))
        center_phase = tl.load(log + 2 * ref + 1)
        neighbor_phase = tl.load(log + 2 * j + 1, i < end, 0)
        phase = tl.where(y == -float("inf"), 0.0, neighbor_phase - center_phase)
    else:
        x = tl.load(log + ref)
        y = tl.load(log + j, i < end, -float("inf"))
        center_phase = 0.0
        neighbor_phase = 0.0
    invalid = _invalid(x, center_phase) | (tl.sum(_invalid(y, neighbor_phase).to(tl.int32), 0) > 0)
    code = tl.where(invalid, 2, tl.where(x == -float("inf"), 1, 0))
    tl.store(status + slot, tl.where(valid, code, 3) if validate else code)
    # Diagnosed by the caller. Keep dummy rows finite until the error can be raised.
    x = tl.where(x == -float("inf"), 0.0, x)
    complex_out: tl.constexpr = complex_log or complex_value
    v, vi = load_parts(val, i, i < end, complex_value, 1.0)
    direct = False
    delta = y - x
    if weighted:
        delta += tl.load(log_multiplier + i, i < end, 0.0)
    nonzero = (v != 0) | (vi != 0)
    active = (i < end) & nonzero & (y != -float("inf"))
    if complex_log:
        is_pi = tl.abs(phase) == tl.full((), 3.141592653589793, tl.float64)
    if TILES == 1 and not complex_value:
        # The active terms and their full row sum stay inside FP64's exponent range.
        bounded = (
            (tl.abs(v) <= tl.full((), 2.0**256, tl.float64))
            & (tl.abs(v) >= tl.full((), 2.0**-256, tl.float64))
            & (tl.abs(delta) <= 256.0)
        )
        if complex_log:
            bounded &= (phase == 0) | is_pi
        direct = tl.sum((active & ~bounded).to(tl.int32), 0) == 0
    if direct:
        ratio = libdevice.exp(tl.where(active, delta, -float("inf")))
        term = tl.where(active, v, 0.0) * ratio
        if complex_log:
            term = tl.where(is_pi, -term, term)
        r = tl.sum(term, axis=0)
        w = tl.full((), 0, tl.float64)
        scale = tl.full((), 0, tl.float64)
        maximum = scale
    else:
        if complex_value:
            largest = tl.maximum(tl.abs(v), tl.abs(vi))
            safe = tl.where(largest > 0, largest, 1.0)
            vr = libdevice.div_rn(v, safe)
            vi = libdevice.div_rn(vi, safe)
            norm = libdevice.sqrt_rn(vr * vr + vi * vi)
            log_v = libdevice.log(safe) + libdevice.log(norm)
        else:
            log_v = libdevice.log(tl.abs(v))
        magnitude = tl.where(active, delta + log_v, -float("inf"))
        maximum = tl.max(magnitude, axis=0)
        scale = tl.where(maximum == -float("inf"), 0.0, maximum)
        w = tl.full((), 0, tl.float64)
        z = libdevice.exp(magnitude - scale)
        if complex_value:
            factor = libdevice.div_rn(z, tl.where(nonzero, norm, 1.0))
            if complex_log:
                c = tl.where(is_pi, -1.0, libdevice.cos(phase))
                s = tl.where(is_pi, 0.0, libdevice.sin(phase))
                r = tl.sum(factor * (vr * c - vi * s), axis=0)
                w = tl.sum(factor * (vi * c + vr * s), axis=0)
            else:
                r = tl.sum(factor * vr, axis=0)
                w = tl.sum(factor * vi, axis=0)
        else:
            z *= tl.where(v < 0, -1.0, 1.0)
            if complex_log:
                if tl.sum(((phase != 0) & ~is_pi).to(tl.int32), 0) != 0:
                    r = tl.sum(z * tl.where(is_pi, -1.0, libdevice.cos(phase)), axis=0)
                    w = tl.sum(z * tl.where(is_pi, 0.0, libdevice.sin(phase)), axis=0)
                else:
                    r = tl.sum(tl.where(is_pi, -z, z), axis=0)
            else:
                r = tl.sum(z, axis=0)
    if TILES > 1:
        # An empty tile carries -inf so it cannot suppress subnormal row contributions.
        tl.store(output + 3 * slot, maximum)
        tl.store(output + 3 * slot + 1, r)
        tl.store(output + 3 * slot + 2, w)
    else:
        if complex_out:
            if direct:
                imag = tl.full((), 0, tl.float64)
            else:
                imag = libdevice.copysign(libdevice.exp(scale + libdevice.log(tl.abs(w))), w)
                imag = tl.where(w == 0, 0.0, imag)
            tl.store(output + 2 * row + 1, imag)
        if direct:
            e = r
        else:
            e = libdevice.copysign(libdevice.exp(scale + libdevice.log(tl.abs(r))), r)
        tl.store(output + row * (2 if complex_out else 1), tl.load(diag + row) + e)


@triton.jit
def _merge(
    diag,
    partial,
    tile_status,
    output,
    status,
    tiles: tl.constexpr,
    complex_log: tl.constexpr,
    R: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, R)
    slot = row * tiles + tile
    maxima = tl.load(partial + 3 * slot, tile < tiles, -float("inf"))
    scale = tl.max(maxima, axis=0)
    scale = tl.where(scale == -float("inf"), 0.0, scale)
    factors = libdevice.exp(maxima - scale)
    r = tl.sum(factors * tl.load(partial + 3 * slot + 1, tile < tiles, 0), axis=0)
    e = libdevice.copysign(libdevice.exp(scale + libdevice.log(tl.abs(r))), r)
    tl.store(output + row * (2 if complex_log else 1), tl.load(diag + row) + e)
    if complex_log:
        w = tl.sum(factors * tl.load(partial + 3 * slot + 2, tile < tiles, 0), axis=0)
        imag = libdevice.copysign(libdevice.exp(scale + libdevice.log(tl.abs(w))), w)
        imag = tl.where(w == 0, 0.0, imag)
        tl.store(output + 2 * row + 1, imag)
    tl.store(status + row, tl.max(tl.load(tile_status + slot, tile < tiles, 0), axis=0))


def reduce_rows(
    diagonal, offsets, values, logs, inverse, capacity, log_multiplier=None, *, validate=False
):
    """Reduce contiguous rows with one or more blocks per row and no atomic accumulation."""
    b = len(diagonal)
    complex_value = values.is_complex()
    complex_out = logs.is_complex() or complex_value
    output = torch.empty(
        b, dtype=torch.complex128 if complex_out else torch.float64, device=logs.device
    )
    status = torch.empty(b, dtype=torch.uint8, device=logs.device)
    complex_log = logs.is_complex()
    flat = torch.view_as_real(logs) if complex_log else logs
    destination = torch.view_as_real(output) if complex_out else output
    weights = torch.view_as_real(values) if complex_value else values
    slots = values.shape[1] if offsets is None else 0
    block = triton.next_power_of_2(slots or capacity)
    tiles = 1
    partial, tile_status = destination, status
    if block > 4096:
        block = 512
        tiles = triton.cdiv(slots or capacity, block)
        partial = logs.real.new_empty((b, tiles, 3))
        tile_status = status.new_empty((b, tiles))
    _local[(b, tiles)](
        diagonal,
        offsets if offsets is not None else weights,
        weights,
        log_multiplier if log_multiplier is not None else weights,
        flat,
        inverse if inverse is not None else weights,
        partial,
        tile_status,
        b,
        values.numel() if validate else 0,
        offsets is None,
        slots,
        complex_log,
        complex_value,
        inverse is not None,
        log_multiplier is not None,
        validate,
        capacity if validate else 0,
        block,
        tiles,
        num_warps=4 if block <= 512 else 8,
    )
    if tiles > 1:
        _merge[(b,)](
            diagonal,
            partial,
            tile_status,
            destination,
            status,
            tiles,
            complex_out,
            triton.next_power_of_2(tiles),
            num_warps=1,
        )
    return output, status
