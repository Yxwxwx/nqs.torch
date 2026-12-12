"""Encode NNBF features and occupied orbital rows with one ordered prefix scan."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rows(out, occupied, mode, width: tl.constexpr, order: tl.constexpr):
    indices = tl.cumsum(occupied.to(tl.int32), 0) - 1
    tl.store(out + indices, mode, occupied & (indices < order))
    count = tl.sum(occupied.to(tl.int32), 0)
    tl.store(out + mode, width, (mode >= count) & (mode < order))


@triton.jit
def _encode(
    x,
    features,
    rows,
    sx,
    sp,
    WIDTH: tl.constexpr,
    ORDER: tl.constexpr,
    SPIN_RESOLVED: tl.constexpr,
    RESTRICTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    mode = tl.arange(0, BLOCK)
    if RESTRICTED:
        state = tl.load(x + row * sx + mode * sp, mode < WIDTH, 0)
        alpha = (state & 1) != 0
        beta = (state >> 1) != 0
        f = alpha.to(tl.int32) + beta.to(tl.int32) - 1
        _rows(rows + row * (2 * ORDER), alpha, mode, WIDTH, ORDER)
        _rows(rows + row * (2 * ORDER) + ORDER, beta, mode, WIDTH, ORDER)
    else:
        if SPIN_RESOLVED:
            state = tl.load(x + row * sx + (mode // 2) * sp, mode < WIDTH, 0)
            occupied = tl.where((mode & 1) == 0, (state & 1) != 0, (state >> 1) != 0)
        else:
            occupied = tl.load(x + row * sx + mode * sp, mode < WIDTH, 0) != 0
        f = occupied.to(tl.int32) * 2 - 1
        _rows(rows + row * ORDER, occupied, mode, WIDTH, ORDER)
    tl.store(features + row * WIDTH + mode, f, mode < WIDTH)


def encode(x, width, order, spin_resolved, restricted, feature_dtype):
    """Produce contiguous features and sorted occupied IDs without an index sort."""
    features = x.new_empty((len(x), width), dtype=feature_dtype)
    rows = x.new_empty((len(x), 2, order) if restricted else (len(x), order))
    if len(x):
        with torch.cuda.device(x.device):
            _encode[(len(x),)](
                x,
                features,
                rows,
                *x.stride(),
                width,
                order,
                spin_resolved,
                restricted,
                triton.next_power_of_2(width),
                num_warps=1,
            )
    return features, rows


@triton.jit
def _spin_rows(
    x,
    occupations,
    rows,
    phase,
    sx,
    sp,
    spin,
    WIDTH: tl.constexpr,
    ORDER: tl.constexpr,
    HOLES: tl.constexpr,
    REVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    mode = tl.arange(0, BLOCK)
    site = mode // 2
    valid = mode < WIDTH
    state = tl.load(x + row * sx + site * sp, valid, 0).to(tl.int32)
    odd = (mode & 1) != 0
    bit = mode & 1
    sign = 0
    if REVERSE:
        # Pick the first singly occupied spatial orbital in electron order.
        first = tl.min(tl.where((state == 1) | (state == 2), mode, WIDTH), 0)
        flip = tl.sum(((mode == first) & (state == 2)).to(tl.int32), 0)
        bit = bit ^ flip
        beta_singles = tl.sum(((state == 2) & odd).to(tl.int32), 0)
        sign = flip & (beta_singles + spin)
    if HOLES:
        state = 3 - state
    occupied = valid & (((state >> bit) & 1) != 0)
    _rows(rows + row * ORDER, occupied, mode, WIDTH, ORDER)
    charge = (state & 1) + (state >> 1)
    tl.store(occupations + row * (WIDTH // 2) + site, charge, valid & ~odd)
    if HOLES:
        sign = sign ^ (tl.sum((occupied & odd).to(tl.int32), 0) & 1)
    tl.store(phase + row, 1 - 2 * sign)


def spin_rows(x, order, holes, reverse, spin):
    """Compute spatial charges, ordered modes and the original Fock sign in one warp."""
    width = 2 * x.shape[1]
    rows = x.new_empty((len(x), order))
    charge = x.new_empty(x.shape)
    phase = x.new_empty(len(x))
    with torch.cuda.device(x.device):
        _spin_rows[(len(x),)](
            x,
            charge,
            rows,
            phase,
            *x.stride(),
            spin,
            width,
            order,
            holes,
            reverse,
            triton.next_power_of_2(width),
            num_warps=1,
        )
    return charge, rows, phase
