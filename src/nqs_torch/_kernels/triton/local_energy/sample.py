"""Select strong and weak events by magnitude from padded matrix rows."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...._backend import is_volta
from .._complex import load_parts, store_parts


@triton.jit
def _abs(real, imag, COMPLEX: tl.constexpr):
    return libdevice.hypot(real, imag) if COMPLEX else tl.abs(real)


@triton.jit
def _occupation_mass(
    values,
    keys,
    amplitudes,
    mass,
    threshold: tl.float64,
    draws,
    CAPPED: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
    L: tl.constexpr,
    BITS: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    # Mix the normalized |H| and |H| times the product of site amplitudes.
    # Scaling both sums by max |H| keeps even a row of tiny couplings usable.
    i = tl.arange(0, B)
    slot = tl.program_id(0) * S + i
    real, imag = load_parts(values, slot, i < S, COMPLEX)
    mag = _abs(real, imag, COMPLEX)
    weak = tl.where(mag < threshold, mag, 0.0)
    peak = tl.max(weak, 0)
    p = libdevice.div_rn(weak, tl.where(peak > 0, peak, 1.0))
    word = tl.load(keys + slot, i < S, 0).to(tl.uint64)
    prior = tl.full((B,), 1.0, tl.float64)
    for j in range(L):
        code = ((word >> (BITS * j)) & ((1 << BITS) - 1)).to(tl.int32)
        prior *= tl.load(amplitudes + (j << BITS) + code)
    q = p * prior
    total = tl.sum(q, 0)
    ratio = libdevice.div_rn(tl.sum(p, 0), tl.where(total > 0, total, 1.0))
    if CAPPED:
        # Keep a 5% |H| component. Redistribute large masses that would
        # repeatedly hit the same ket on a systematic grid.
        w = p + 19.0 * q * ratio
        cap = libdevice.div_rn(tl.sum(w, 0), draws.to(tl.float64))
        for _ in range(6):
            rest = w < cap
            free = tl.maximum(draws - tl.sum((~rest).to(tl.int32), 0), 1)
            tail = tl.sum(tl.where(rest, w, 0.0), 0)
            updated = libdevice.div_rn(tail, free.to(tl.float64))
            cap = tl.where(updated > 0, updated, cap)
        w = tl.minimum(w, cap)
    else:
        w = p + q * ratio
    tl.store(mass + slot, w, i < S)


def occupation_mass(values, keys, amplitudes, threshold, *, systematic_draws=0):
    """Proposal mass only. The retained coefficients always come from values."""
    rows, slots = values.shape
    mass = torch.empty_like(values.real, memory_format=torch.contiguous_format)
    _occupation_mass[(rows,)](
        torch.view_as_real(values) if values.is_complex() else values,
        keys,
        amplitudes,
        mass,
        threshold,
        systematic_draws,
        systematic_draws > 1,
        slots,
        triton.next_power_of_2(slots),
        len(amplitudes),
        amplitudes.shape[1].bit_length() - 1,
        values.is_complex(),
        num_warps=8,
    )
    return mass


@triton.jit
def _integer_prefix(w, valid, index, GRID: tl.constexpr):
    total = tl.sum(w, 0)
    n = tl.sum(valid.to(tl.int32), 0).to(tl.int64)
    # Reserve a tick for each event and leave headroom for FP64 rounding.
    factor = libdevice.div_rn((GRID - 2 * n - 8).to(tl.float64), tl.where(n > 0, total, 1.0))
    ticks = tl.where(valid, (w * factor).to(tl.int64) + 1, 0)
    # Both callers normalize the largest weight to one. A single integer
    # reduction selects the same leftmost maximum without reducing pairs.
    anchor = tl.min(tl.where(w == 1.0, index, 0x7FFFFFFF), 0)
    rem = GRID - tl.sum(ticks, 0)
    ticks += tl.where((n > 0) & (index == anchor), rem, 0)
    return tl.cumsum(ticks), total


@triton.jit(do_not_specialize=["tile_start"])
def _scan(
    values,
    proposal,
    cdf,
    mass,
    counts,
    threshold: tl.float64,
    tile_start,
    S: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    GRID: tl.constexpr,
    SOURCES: tl.constexpr,
    COMPLEX: tl.constexpr,
    STORE_CDF: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    q = tl.arange(0, B)
    i = tile * B + q
    real, imag = load_parts(values, row * S + i, i < S, COMPLEX)
    v = _abs(real, imag, COMPLEX)
    source = i >= S - SOURCES
    weak = (v > 0) & ((v < threshold) | source)
    weights = tl.where(weak, v, 0.0)
    if proposal is not None:
        # A whole tile can be far below the largest coefficient of this row.
        mass_i = tl.load(proposal + row * S + i, i < S, 0.0)
        weights = tl.where(weak, tl.maximum(mass_i, tl.full((), 5e-324, tl.float64)), 0.0)
    if SOURCES:
        # Sources already use threshold units. Reserve a slot for each weak
        # single, even if its weight divided by the threshold underflows.
        ratio = libdevice.div_rn(tl.where(source, 0.0, weights), threshold)
        minimum = tl.full((), 5e-324, tl.float64)
        weights = tl.where(source, weights, tl.where(weak, tl.maximum(ratio, minimum), 0.0))
    maximum = tl.max(weights, 0)
    w = libdevice.div_rn(weights, tl.where(maximum > 0, maximum, 1.0))
    level, total = _integer_prefix(w, weak, q, GRID)
    if STORE_CDF:
        tl.store(cdf + row * S + i, level, i < S)
    index = row * T + tile_start + tile
    tl.store(mass + index, libdevice.log(maximum) + libdevice.log(total))
    tl.store(counts + index + 1, tl.sum(((v >= threshold) & ~source).to(tl.int32), 0))


@triton.jit(do_not_specialize=["tile_start"])
def _strong(
    values,
    keys,
    prefix,
    selected,
    out_v,
    out_m,
    threshold: tl.float64,
    tile_start,
    S: tl.constexpr,
    FULL_S: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    SOURCES: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    # Skip tiles with no deterministic elements before rereading their coefficients.
    ptr = prefix + row * T + tile_start + tile
    base = tl.load(ptr)
    if base == tl.load(ptr + 1):
        return
    i = tile * B + tl.arange(0, B)
    idx = row * S + i
    real, imag = load_parts(values, idx, i < S, COMPLEX)
    use = (_abs(real, imag, COMPLEX) >= threshold) & (i < S - SOURCES)
    start = base + row * M
    end = start + tl.cumsum(use.to(tl.int32)) - 1
    slot = row * FULL_S + tile_start * B + i
    if keys is not None:
        slot = tl.load(keys + slot, use, 0)
    tl.store(selected + end, slot, use)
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


@triton.jit(do_not_specialize=["width", "draws"])
def _draw_counts(cdf, levels, counts, width, draws, BINS: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    u = tl.load(levels + row * draws + d, d < draws, 0)
    col = tl.full((D,), 0, tl.int32)
    step: tl.constexpr = BINS // 2
    for i in tl.static_range(BINS.bit_length() - 1):
        mid = col + (step >> i) - 1
        hi = tl.load(cdf + row * width + mid, mid < width, 0)
        col += tl.where((mid < width) & (u >= hi), step >> i, 0)
    freq = tl.histogram(col, BINS, mask=d < draws)
    slot = tl.arange(0, BINS)
    tl.store(counts + row * width + slot, freq, slot < width)


def draw_counts(cdf, levels):
    """Histogram integer CDF draws without writing a row-by-draw index matrix."""
    rows, draws = levels.shape
    width = cdf.shape[1]
    bins = max(32, triton.next_power_of_2(width))
    counts = torch.empty_like(cdf)
    _draw_counts[(rows,)](cdf, levels, counts, width, draws, bins, triton.next_power_of_2(draws))
    return counts


@triton.jit
def _prefix_count(t, base, M: tl.constexpr, GRID: tl.constexpr):
    # Count unwrapped points before t and before t + GRID. The constant
    # offset cancels in adjacent differences and is included in order.
    step: tl.constexpr = GRID // M
    delta = t - base + (step - 1)
    return tl.minimum(M, tl.maximum(delta, 0) // step) + tl.minimum(M, (delta + GRID) // step)


@triton.jit(do_not_specialize=["tile_start"])
def _draw(
    values,
    keys,
    centers,
    cdf,
    tile_cdf,
    prefix,
    levels,
    selected,
    out_v,
    out_m,
    tile_start,
    S: tl.constexpr,
    FULL_S: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    GRID: tl.constexpr,
    COMPLEX: tl.constexpr,
    SYSTEMATIC: tl.constexpr,
):
    row = tl.program_id(0)
    active = tl.load(tile_cdf + row * T + T - 1) != 0
    d = tl.program_id(1) * D + tl.arange(0, D)
    use = (d < M) & active
    if SYSTEMATIC:
        # A uniform circular shift preserves every draw's grid marginal.
        stride: tl.constexpr = GRID // M
        base = tl.load(levels + row * (2 * M))
        level = base + d.to(tl.int64) * stride
        u = level & (GRID - 1)
    else:
        u = tl.load(levels + row * (2 * M) + d, use, 0)
    lo = tl.full((D,), 0, tl.int32)
    hi = tl.full((D,), T - 1, tl.int32)
    for _ in tl.static_range((T - 1).bit_length()):
        mid = (lo + hi) // 2
        below = tl.load(tile_cdf + row * T + mid, use, GRID) <= u
        lo = tl.where(below, mid + 1, lo)
        hi = tl.where(below, hi, mid)
    tile = lo
    use &= (tile >= tile_start) & (tile < tile_start + (S + B - 1) // B)
    tile_end = tl.load(tile_cdf + row * T + tile, use, GRID)
    tile_before = tl.load(tile_cdf + row * T + tile - 1, use & (tile > 0), 0)
    if SYSTEMATIC:
        # Conditional on the tile counts, independently shift the second grid.
        # Integer division leaves a short remainder for non-dyadic draw counts.
        if GRID % M == 0:
            adj = (stride - 1) - (base & (stride - 1))
            first = (tile_before + adj) // stride
            end = (tile_end + adj) // stride
            order = u // stride
        else:
            first = _prefix_count(tile_before, base, M, GRID)
            end = _prefix_count(tile_end, base, M, GRID)
            order = tl.where(level < GRID, d + M, d)
        count = tl.maximum(1, end - first)
        shift = tl.load(levels + row * (2 * M) + M + tile % M, use, 0)
        u = (shift + (order - first) * (GRID // count)) & (GRID - 1)
    else:
        u = tl.load(levels + row * (2 * M) + M + d, use, 0)
    begin = (tile - tile_start) * B
    lo = begin
    hi = tl.minimum(begin + B, S) - 1
    for _ in tl.static_range(B.bit_length() - 1):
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
    emit = use | (~active & (d < M) & (tile_start == 0))
    selected_slot = row * FULL_S + tile_start * B + lo
    if keys is None:
        event = tl.where(active, selected_slot, -row - 1)
    else:
        # Rows without weak edges emit zero coefficients at the bra.
        event = tl.where(active, tl.load(keys + selected_slot, use, 0), tl.load(centers + row))
    tl.store(selected + end, event, emit)
    store_parts(out_v, end, real, imag, emit, COMPLEX)
    tl.store(out_m + end, tl.where(active, multiplier, 0.0), emit)


def sample_rows(
    values,
    threshold,
    draws,
    generator,
    rng_steps,
    *,
    source_count=0,
    max_events=None,
    proposal=None,
    levels=None,
    systematic=False,
    packed=None,
):
    """Emit selected slots, or directly their keys given packed (bras, padded kets)."""
    return _sample(
        values,
        *values.shape,
        threshold,
        draws,
        generator,
        rng_steps,
        source_count,
        max_events=max_events,
        proposal=proposal,
        levels=levels,
        systematic=systematic,
        packed=packed,
    )


def sample_segments(
    prototype,
    batch,
    slots,
    fill,
    threshold,
    draws,
    generator,
    rng_steps,
    *,
    max_events=None,
    levels=None,
    systematic=False,
):
    """Use the same tile CDF and RNG while keeping only one slot range live."""
    return _sample(
        prototype,
        batch,
        slots,
        threshold,
        draws,
        generator,
        rng_steps,
        0,
        fill,
        max_events=max_events,
        levels=levels,
        systematic=systematic,
    )


def _sample(
    prototype,
    batch,
    slots,
    threshold,
    draws,
    generator,
    rng_steps,
    sources,
    fill=None,
    *,
    max_events=None,
    proposal=None,
    levels=None,
    systematic=False,
    packed=None,
):
    complex_values = prototype.is_complex()
    block = 1024
    tiles = triton.cdiv(slots, block)
    tile_chunk = tiles if fill is None else min(tiles, 128)
    mass = prototype.real.new_empty((batch, tiles))
    counts = prototype.new_zeros(batch * tiles + 1, dtype=torch.int32)
    cdf = prototype.new_empty((batch, min(slots, tile_chunk * block)), dtype=torch.int64)

    def segments():
        for tile in range(0, tiles, tile_chunk):
            start = tile * block
            values = (
                prototype if fill is None else fill(start, min(slots - start, tile_chunk * block))
            )
            yield tile, values.shape[1], torch.view_as_real(values) if complex_values else values
            del values

    for tile, width, flat in segments():
        _scan[(batch, triton.cdiv(width, block))](
            flat,
            proposal,
            cdf,
            mass,
            counts,
            threshold,
            tile,
            width,
            tiles,
            block,
            rng_steps,
            sources,
            complex_values,
            fill is None,
            num_warps=1,
        )
        del flat
    prefix = counts.cumsum(0, dtype=torch.int32)
    offsets = prefix[::tiles] + torch.arange(batch + 1, device=prototype.device) * draws
    n, max_row = torch.stack((offsets[-1], offsets.diff().max())).tolist()
    if max_events is not None and n > max_events:
        raise MemoryError(
            f"stochastic block needs {n} retained events; workspace holds {max_events}"
        )
    centers, keys = (None, None) if packed is None else packed
    selected = prototype.new_empty(n, dtype=torch.int32) if keys is None else keys.new_empty(n)
    out_v, out_m = prototype.new_empty(n), mass.new_empty(n)
    flat_out = torch.view_as_real(out_v) if complex_values else out_v
    if levels is None:
        levels = torch.randint(
            rng_steps, (batch, 2, draws), device=prototype.device, generator=generator
        )
    tile_cdf = torch.empty_like(mass, dtype=torch.int64)
    _tile_cdf[(batch,)](mass, tile_cdf, tiles, triton.next_power_of_2(tiles), rng_steps)
    # Independent searches in the same row reuse the upper CDF levels.
    wide = (
        keys is not None
        and not systematic
        and not complex_values
        and draws >= 512
        and is_volta(prototype.device)
    )
    width = min(1024 if wide else 128, triton.next_power_of_2(draws))
    for tile, segment, flat in segments():
        tile_count = triton.cdiv(segment, block)
        if fill is not None:
            _scan[(batch, tile_count)](
                flat,
                None,
                cdf,
                mass,
                counts,
                threshold,
                tile,
                segment,
                tiles,
                block,
                rng_steps,
                0,
                complex_values,
                True,
                num_warps=1,
            )
        _strong[(batch, tile_count)](
            flat,
            keys,
            prefix,
            selected,
            flat_out,
            out_m,
            threshold,
            tile,
            segment,
            slots,
            tiles,
            block,
            draws,
            sources,
            complex_values,
        )
        _draw[(batch, triton.cdiv(draws, width))](
            flat,
            keys,
            centers,
            cdf,
            tile_cdf,
            prefix,
            levels,
            selected,
            flat_out,
            out_m,
            tile,
            segment,
            slots,
            block,
            tiles,
            draws,
            width,
            rng_steps,
            complex_values,
            systematic,
            num_warps=8 if wide else 4,
        )
        del flat
    return offsets, selected, out_v, out_m, max_row
