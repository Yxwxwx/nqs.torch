"""Triton kernels for the packed and dense Hubbard row protocols."""

import triton
import triton.language as tl

from .._bits import parity, popcount32


@triton.jit
def _pack(x, codes, offsets, batch, sites: tl.constexpr, slots: tl.constexpr, local: tl.constexpr):
    modes: tl.constexpr = sites if local else 2 * sites
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    mode = tl.arange(0, triton.next_power_of_2(modes))
    occ = tl.load(
        x + rows[:, None] * modes + mode[None, :],
        (rows[:, None] < batch) & (mode[None, :] < modes),
        0,
    ).to(tl.uint32)
    code = tl.sum(occ << (mode[None, :] * (2 if local else 1)), 1)
    tl.store(codes + rows, code, rows < batch)
    tl.store(offsets + rows, rows.to(tl.int64) * slots, rows <= batch)


@triton.jit
def _rows(
    codes,
    flips,
    interior,
    hopping,
    out,
    values,
    batch,
    modes: tl.constexpr,
    slots: tl.constexpr,
    dense: tl.constexpr,
    NATIVE_POPC: tl.constexpr,
    block: tl.constexpr,
):
    # Flat row-slot tiles avoid padding a 65-slot row to 128 slots.
    idx = tl.program_id(0) * block + tl.arange(0, block)
    active = idx < batch * slots
    row, slot = idx // slots, idx % slots
    code = tl.load(codes + row, active, 0).to(tl.uint32)
    flip = tl.load(flips + slot).to(tl.uint32)
    between = tl.load(interior + slot).to(tl.uint32)
    hop = tl.load(hopping + slot)
    legal = (popcount32((code & flip).to(tl.int32), NATIVE_POPC) == 1) & (hop != 0)
    odd = parity((code & between).to(tl.int32), NATIVE_POPC)
    both = popcount32((code & (code >> 1) & 0x55555555).to(tl.int32), NATIVE_POPC)
    diagonal = both.to(tl.float64) * tl.load(hopping + slots) + tl.load(hopping + slots + 1)
    v = tl.where(slot == 0, diagonal, tl.where(legal, tl.where(odd == 0, hop, -hop), 0.0))
    ket = code ^ tl.where(legal, flip, 0)
    tl.store(values + idx, v, active)
    if dense:
        bit = tl.arange(0, triton.next_power_of_2(modes))
        out_ids = idx[:, None] * modes + bit[None, :]
        occ = (ket[:, None] >> bit[None, :]) & 1
        tl.store(out + out_ids, occ, active[:, None] & (bit[None, :] < modes))
    else:
        tl.store(out + idx, ket, active)


def launch(x, code, offsets, y, v, tables, n, sites, slots, dense):
    _pack[(triton.cdiv(n + 1, 32),)](x.contiguous(), code, offsets, n, sites, slots, not dense)
    block = 128
    _rows[(triton.cdiv(n * slots, block),)](
        code, *tables, y, v, n, 2 * sites, slots, dense, x.device.type != "musa", block
    )
