"""Select strong and weak events by magnitude from padded matrix rows."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .._complex import load_parts, store_parts


@triton.jit
def _abs(real, imag, COMPLEX: tl.constexpr):
    return libdevice.hypot(real, imag) if COMPLEX else tl.abs(real)


@triton.jit
def _integer_prefix(w, valid, index, GRID: tl.constexpr):
    total = tl.sum(w, 0)
    n = tl.sum(valid.to(tl.int32), 0).to(tl.int64)
    # Reserve a tick for each event and leave headroom for FP64 rounding.
    factor = libdevice.div_rn((GRID - 2 * n - 8).to(tl.float64), tl.where(n > 0, total, 1.0))
    ticks = tl.where(valid, (w * factor).to(tl.int64) + 1, 0)
    anchor = tl.argmax(w, 0, tie_break_left=True)
    rem = GRID - tl.sum(ticks, 0)
    ticks += tl.where((n > 0) & (index == anchor), rem, 0)
    return tl.cumsum(ticks), total


@triton.jit
def _scan(
    values,
    cdf,
    mass,
    counts,
    threshold: tl.float64,
    S: tl.constexpr,
    B: tl.constexpr,
    GRID: tl.constexpr,
    SOURCES: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    q = tl.arange(0, B)
    i = tile * B + q
    real, imag = load_parts(values, row * S + i, i < S, COMPLEX)
    v = _abs(real, imag, COMPLEX)
    source = i >= S - SOURCES
    weak = (v > 0) & ((v < threshold) | source)
    weights = tl.where(weak, v, 0.0)
    if SOURCES:
        # Sources already use threshold units. Reserve a slot for each weak
        # single, even if its weight divided by the threshold underflows.
        ratio = libdevice.div_rn(tl.where(source, 0.0, weights), threshold)
        minimum = tl.full((), 5e-324, tl.float64)
        weights = tl.where(source, weights, tl.where(weak, tl.maximum(ratio, minimum), 0.0))
    maximum = tl.max(weights, 0)
    w = libdevice.div_rn(weights, tl.where(maximum > 0, maximum, 1.0))
    level, total = _integer_prefix(w, weak, q, GRID)
    tl.store(cdf + row * S + i, level, i < S)
    index = row * tl.num_programs(1) + tile
    tl.store(mass + index, libdevice.log(maximum) + libdevice.log(total))
    tl.store(counts + index + 1, tl.sum(((v >= threshold) & ~source).to(tl.int32), 0))


@triton.jit
def _strong(
    values,
    prefix,
    selected,
    out_v,
    out_m,
    threshold: tl.float64,
    S: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    SOURCES: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tile * B + tl.arange(0, B)
    idx = row * S + i
    real, imag = load_parts(values, idx, i < S, COMPLEX)
    use = (_abs(real, imag, COMPLEX) >= threshold) & (i < S - SOURCES)
    start = tl.load(prefix + row * tl.num_programs(1) + tile) + row * M
    end = start + tl.cumsum(use.to(tl.int32)) - 1
    tl.store(selected + end, idx, use)
    store_parts(out_v, end, real, imag, use, COMPLEX)
    tl.store(out_m + end, 0.0, use)


@triton.jit
def _tile_cdf(mass, tile_cdf, T: tl.constexpr, P: tl.constexpr, GRID: tl.constexpr):
    row = tl.program_id(0)
    q = tl.arange(0, P)
    logs = tl.load(mass + row * T + q, q < T, -float("inf"))
    valid = logs != -float("inf")
    maximum = tl.max(logs, 0)
    active = maximum != -float("inf")
    w = tl.where(valid, libdevice.exp(logs - tl.where(active, maximum, 0.0)), 0.0)
    level, _ = _integer_prefix(w, valid, q, GRID)
    tl.store(tile_cdf + row * T + q, level, q < T)


@triton.jit
def _draw(
    values,
    cdf,
    tile_cdf,
    prefix,
    levels,
    selected,
    out_v,
    out_m,
    S: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    GRID: tl.constexpr,
    COMPLEX: tl.constexpr,
    TILE_STEPS: tl.constexpr,
    SLOT_STEPS: tl.constexpr,
):
    row = tl.program_id(0)
    active = tl.load(tile_cdf + row * T + T - 1) != 0
    d = tl.program_id(1) * D + tl.arange(0, D)
    use = (d < M) & active
    u = tl.load(levels + row * (2 * M) + d, use, 0)
    lo = tl.full((D,), 0, tl.int32)
    hi = tl.full((D,), T - 1, tl.int32)
    for _ in tl.static_range(TILE_STEPS):
        mid = (lo + hi) // 2
        below = tl.load(tile_cdf + row * T + mid, use, GRID) <= u
        lo = tl.where(below, mid + 1, lo)
        hi = tl.where(below, hi, mid)
    tile = lo
    tile_end = tl.load(tile_cdf + row * T + tile, use, GRID)
    tile_before = tl.load(tile_cdf + row * T + tile - 1, use & (tile > 0), 0)
    u = tl.load(levels + row * (2 * M) + M + d, use, 0)
    begin = tile * B
    lo = begin
    hi = tl.minimum(begin + B, S) - 1
    for _ in tl.static_range(SLOT_STEPS):
        mid = (lo + hi) // 2
        below = tl.load(cdf + row * S + mid, use, GRID) <= u
        lo = tl.where(below, mid + 1, lo)
        hi = tl.where(below, hi, mid)
    idx = row * S + lo
    bottom = tl.load(cdf + idx - 1, use & (lo > begin), 0)
    top = tl.load(cdf + idx, use, GRID)
    probability = (top - bottom).to(tl.float64) * (tile_end - tile_before).to(tl.float64)
    multiplier = -libdevice.log(probability * (M / (GRID * GRID)))
    real, imag = load_parts(values, idx, use, COMPLEX)
    end = tl.load(prefix + (row + 1) * T) + row * M + d
    tl.store(selected + end, tl.where(active, idx, -row - 1), d < M)
    store_parts(out_v, end, real, imag, d < M, COMPLEX)
    tl.store(out_m + end, tl.where(active, multiplier, 0.0), d < M)


def sample_rows(values, threshold, draws, generator, rng_steps, *, source_count=0):
    """Return row offsets, selected slots, actual coefficients and log reweights."""
    batch, slots = values.shape
    complex_values = values.is_complex()
    flat = torch.view_as_real(values) if complex_values else values
    block = 1024
    tiles = triton.cdiv(slots, block)
    cdf = torch.empty_like(values, dtype=torch.int64)
    mass = values.real.new_empty((batch, tiles))
    counts = values.new_zeros(batch * tiles + 1, dtype=torch.int32)
    _scan[(batch, tiles)](
        flat, cdf, mass, counts, threshold, slots, block, rng_steps, source_count, complex_values
    )
    prefix = counts.cumsum(0, dtype=torch.int32)
    offsets = prefix[::tiles] + torch.arange(batch + 1, device=values.device) * draws
    n, max_row = torch.stack((offsets[-1], offsets.diff().max())).tolist()
    selected = values.new_empty(n, dtype=torch.int32)
    out_v, out_m = values.new_empty(n), mass.new_empty(n)
    flat_out = torch.view_as_real(out_v) if complex_values else out_v
    _strong[(batch, tiles)](
        flat,
        prefix,
        selected,
        flat_out,
        out_m,
        threshold,
        slots,
        block,
        draws,
        source_count,
        complex_values,
    )
    levels = torch.randint(rng_steps, (batch, 2, draws), device=values.device, generator=generator)
    tile_cdf = torch.empty_like(mass, dtype=torch.int64)
    _tile_cdf[(batch,)](mass, tile_cdf, tiles, triton.next_power_of_2(tiles), rng_steps)
    width = min(128, triton.next_power_of_2(draws))
    _draw[(batch, triton.cdiv(draws, width))](
        flat,
        cdf,
        tile_cdf,
        prefix,
        levels,
        selected,
        flat_out,
        out_m,
        slots,
        block,
        tiles,
        draws,
        width,
        rng_steps,
        complex_values,
        (tiles - 1).bit_length(),
        block.bit_length() - 1,
    )
    return offsets, selected, out_v, out_m, max_row
