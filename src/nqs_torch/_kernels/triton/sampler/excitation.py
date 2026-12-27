"""Select the occupied and virtual ranks of sampled fermionic hops."""

import torch
import triton
import triton.language as tl


@triton.jit
def _exchange(x, u, out, count, sx, sp, sites: tl.constexpr, B: tl.constexpr, L: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    pos = tl.arange(0, L)
    valid = (row[:, None] < count) & (pos[None, :] < sites)
    state = tl.load(x + row[:, None] * sx + pos[None, :] * sp, valid, 0)
    active = row < count
    chosen = tl.full((B, L), False, tl.int1)
    for spin in tl.static_range(2):
        single = state == spin + 1
        n = tl.sum(single.to(tl.int32), 1)
        draw = tl.load(u + row * 2 + spin, row < count, 0.0)
        rank = (draw * n).to(tl.int32) + 1
        chosen |= single & (tl.cumsum(single.to(tl.int32), 1) == rank[:, None])
        active &= n > 0
    value = tl.where(active[:, None] & chosen, 3 - state, state)
    tl.store(out + row[:, None] * sites + pos[None, :], value, valid)


def spin_exchange(x, uniform):
    """Use the same two FP64 draws per row as the portable exchange rule."""
    out = x.new_empty(x.shape)
    width = triton.next_power_of_2(x.shape[1])
    rows = min(16, 128 // width)
    with torch.cuda.device(x.device):
        _exchange[(triton.cdiv(len(x), rows),)](
            x, uniform, out, len(x), *x.stride(), x.shape[1], rows, width
        )
    return out


@triton.jit
def _select(states, sites, active, offsets, spin_ptr, src0, dst0, src1, dst1):
    spin = tl.load(spin_ptr + offsets, active, 0).to(tl.int32)
    donor_rank = tl.load(src0 + offsets, active, 0)
    virtual_rank = tl.load(dst0 + offsets, active, 0)
    donor_rank = tl.where(spin == 0, donor_rank, tl.load(src1 + offsets, active, 0))
    virtual_rank = tl.where(spin == 0, virtual_rank, tl.load(dst1 + offsets, active, 0))
    occupied = (states >> spin[:, None]) & 1
    donors = (occupied == 1) & active[:, None]
    empty = (occupied == 0) & active[:, None] & (sites[None, :] >= 0)
    left_rank = tl.cumsum(donors.to(tl.int32), axis=1) - 1
    right_rank = tl.cumsum(empty.to(tl.int32), axis=1, reverse=True) - 1
    donor = tl.max(tl.where(donors & (left_rank == donor_rank[:, None]), sites[None, :], -1), 1)
    virtual = tl.max(tl.where(empty & (right_rank == virtual_rank[:, None]), sites[None, :], -1), 1)
    return spin, donor, virtual


@triton.jit
def _moves(
    x,
    channel,
    src0,
    dst0,
    src1,
    dst1,
    out,
    batch,
    sites: tl.constexpr,
    stride_row: tl.constexpr,
    stride_site: tl.constexpr,
    degree: tl.constexpr,
    B: tl.constexpr,
    L: tl.constexpr,
):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    pos = tl.arange(0, L)
    active = rows < batch
    mask = active[:, None] & (pos[None, :] < sites)
    # Padded sites are excluded from both prefix counts.
    states = tl.load(x + rows[:, None] * stride_row + pos[None, :] * stride_site, mask, 0)
    positions = tl.where(pos < sites, pos, -1)
    spin, donor, virtual = _select(
        states, positions, active, rows * degree, channel, src0, dst0, src1, dst1
    )
    legal = (donor >= 0) & (virtual >= 0)
    flips = tl.where(
        (pos[None, :] == donor[:, None]) | (pos[None, :] == virtual[:, None]), 1 << spin[:, None], 0
    )
    if degree == 2:
        second_spin, second_donor, second_virtual = _select(
            states, positions, active, rows * degree + 1, channel, src0, dst0, src1, dst1
        )
        legal &= (second_donor >= 0) & (second_virtual >= 0)
        legal &= (spin != second_spin) | ((donor != second_donor) & (virtual != second_virtual))
        flips ^= tl.where(
            (pos[None, :] == second_donor[:, None]) | (pos[None, :] == second_virtual[:, None]),
            1 << second_spin[:, None],
            0,
        )
    tl.store(
        out + rows[:, None] * sites + pos[None, :],
        states ^ tl.where(legal[:, None], flips, 0),
        mask,
    )


def fermion_moves(x, channel, draws):
    """Use the same sampled ranks as the reference, with virtuals counted from the right."""
    out = x.new_empty(x.shape)
    first = draws[0]
    second = draws[-1]
    sites = x.shape[1]
    with torch.cuda.device(x.device):
        _moves[(triton.cdiv(len(x), 4),)](
            x,
            channel,
            *first,
            *second,
            out,
            len(x),
            sites,
            *x.stride(),
            channel.shape[1],
            4,
            triton.next_power_of_2(sites),
            num_warps=2 if sites <= 16 else 4,
        )
    return out


@triton.jit
def _uniform_moves(
    x,
    draw,
    limits,
    offsets,
    donors,
    acceptors,
    out,
    batch,
    up,
    down,
    row_stride,
    site_stride,
    sites: tl.constexpr,
    spins: tl.constexpr,
    groups: tl.constexpr,
    rows: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    valid = row < batch
    # Decode the same scalar draw as the portable layout (null, singles, doubles).
    index = tl.load(draw + row, valid, 0).to(tl.int32)
    group = tl.full((rows,), 0, tl.int32)
    for i in tl.static_range(groups - 1):
        group += (index >= tl.load(limits + i)).to(tl.int32)
    table = offsets + 4 * group
    rank = index - tl.load(table).to(tl.int32)
    stride = tl.load(table + 3).to(tl.int32)
    src = donors + 2 * (tl.load(table + 1).to(tl.int32) + rank // stride)
    dst = acceptors + 2 * (tl.load(table + 2).to(tl.int32) + rank % stride)
    a = tl.load(src).to(tl.int32)
    b = tl.load(src + 1).to(tl.int32)
    c = tl.load(dst).to(tl.int32)
    d = tl.load(dst + 1).to(tl.int32)
    pos = tl.arange(0, width)
    mask = valid[:, None] & (pos[None, :] < sites)
    value = tl.load(x + row[:, None] * row_stride + pos[None, :] * site_stride, mask, 0).to(
        tl.int32
    )
    result = value
    for spin in tl.static_range(spins):
        # Invert the occupied-first stable ordering with one prefix scan.
        occupied = (value >> spin) & 1
        prefix = tl.cumsum(occupied, 1)
        count = up if spin == 0 else down
        idx = spin * sites + tl.where(occupied == 1, prefix - 1, count + pos[None, :] - prefix)
        flip = (idx == a[:, None]) | (idx == b[:, None]) | (idx == c[:, None]) | (idx == d[:, None])
        result ^= flip.to(tl.int32) << spin
    tl.store(out + row[:, None] * sites + pos[None, :], result, mask)


def uniform_moves(x, draw, limits, offsets, donors, acceptors, populations):
    """Select uniform excitations in fixed-population channels without sorting."""
    out = x.new_empty(x.shape)
    width = triton.next_power_of_2(x.shape[1])
    rows = min(16, 128 // width)
    with torch.cuda.device(x.device):
        _uniform_moves[(triton.cdiv(len(x), rows),)](
            x,
            draw,
            limits,
            offsets,
            donors,
            acceptors,
            out,
            len(x),
            populations[0],
            populations[-1],
            *x.stride(),
            x.shape[1],
            len(populations),
            len(limits),
            rows,
            width,
            num_warps=4,
        )
    return out
