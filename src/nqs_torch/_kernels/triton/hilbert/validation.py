"""Triton validation for ordered Abelian product states."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _validate(
    x,
    dims,
    table,
    result,
    metadata,
    batch,
    sites: tl.constexpr,
    width: tl.constexpr,
    ops: tl.constexpr,
    target: tl.constexpr,
    axes: tl.constexpr,
    DEVICE_TABLE: tl.constexpr,
    error_codes: tl.constexpr,
    B: tl.constexpr,
    L: tl.constexpr,
):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, L)
    mask = (rows[:, None] < batch) & (col[None, :] < sites)
    s = tl.load(x + rows[:, None] * sites + col[None, :], mask, 0)
    n = tl.load(dims + col, col < sites, 1)
    in_bounds = (s >= 0) & (s < n[None, :])
    bad_state = tl.sum((~in_bounds).to(tl.int32), axis=1) != 0
    valid_sector = tl.full((B,), True, tl.int1)
    for k in tl.static_range(axes):
        if DEVICE_TABLE:
            op, expected = tl.load(metadata + k), tl.load(metadata + axes + k)
        else:
            op, expected = ops[k], target[k]
        offset = (col[None, :] * width + tl.where(in_bounds, s, 0)) * axes + k
        charge = tl.load(table + offset, mask, 0)
        if op == -1:
            total = tl.xor_sum(charge, axis=1)
        else:
            total = tl.sum(charge, axis=1)
            if op:
                total = total % op
                total = tl.where(total < 0, total + op, total)
        valid_sector &= total == expected
    if error_codes:
        value = tl.where(bad_state, 2, tl.where(valid_sector, 0, 1))
    else:
        value = (~bad_state) & valid_sector
    tl.store(result + rows, value, rows < batch)


@lru_cache(maxsize=64)
def _axis_metadata(device, operations, target):
    # MP22's 3.2 compiler cannot index a tuple constexpr. These immutable axes fit in 128 bytes.
    return torch.tensor((*operations, *target), device=device, dtype=torch.int64)


def space_flags(x, dims, table, operations, target, *, error_codes=False):
    """Return per-row legality or diagnostic codes on the same device as x."""
    b, sites = x.shape
    flags = torch.empty(b, device=x.device, dtype=torch.uint8 if error_codes else torch.bool)
    if not b:
        return flags
    device_table = x.device.type == "musa"
    metadata = _axis_metadata(x.device, operations, target) if device_table else dims
    _validate[(triton.cdiv(b, 32),)](
        x.contiguous(),
        dims,
        table,
        flags,
        metadata,
        b,
        sites,
        table.shape[1],
        operations,
        target,
        len(operations),
        device_table,
        error_codes,
        32,
        triton.next_power_of_2(sites),
    )
    return flags
