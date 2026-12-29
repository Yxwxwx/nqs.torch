"""Occupied FP64 affine maps using exact integer partial products on SM89."""

import torch
import triton
import triton.language as tl

from ..linalg.products import _digits, _product


@triton.jit(do_not_specialize=["rows"])
def _occupied(x, indices, counts, rows, S: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    site = tl.program_id(1)
    active = tl.load(x + i * S + site, i < rows, 0) != 0
    pos = tl.cumsum(active.to(tl.int32), 0)
    start = tl.atomic_add(counts + site, tl.sum(active.to(tl.int32), 0))
    tl.store(indices + site * rows + start + pos - 1, i, active)


@triton.jit(do_not_specialize=["rows"])
def _project(
    x,
    w,
    xp,
    wp,
    bias,
    indices,
    counts,
    out,
    flags,
    rows,
    S: tl.constexpr,
    D: tl.constexpr,
    ORDER: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    RETRY: tl.constexpr,
):
    site = tl.program_id(1)
    start = tl.program_id(0) * M
    # Four smaller retry tiles share one flag from the integer pass.
    split: tl.constexpr = 2 if RETRY else 1
    slot = tl.program_id(0) // split + (tl.num_programs(0) // split) * (
        site + tl.num_programs(1) * (tl.program_id(2) // split)
    )
    if RETRY:
        if not tl.load(flags + slot):
            return
    count = tl.load(counts + site)
    if start >= count:
        if not RETRY:
            tl.store(flags + slot, False)
        return
    pos = start + tl.arange(0, M)
    row = tl.load(indices + rows * site + pos, pos < count, 0)
    j = tl.program_id(2) * N + tl.arange(0, N)
    col = tl.where(j < D, (j // ORDER * S + site) * ORDER + j % ORDER, 0)
    valid = (pos < count)[:, None] & (j < D)[None, :]
    dest = out + row[:, None] * D * S + col[None, :]
    if RETRY:
        # Only replace failed entries. Atomic list ordering must not change a neighbor's result.
        prior = tl.load(dest, valid, 0.0)
        if tl.sum((prior != prior).to(tl.int32)) == 0:
            return
        value = tl.zeros((M, N), tl.float64)
        for block in range(H // 16):
            k = block * 16 + tl.arange(0, 16)
            a = tl.load(x + row[:, None] * H + k[None, :])
            b = tl.load(w + col[None, :] * H + k[:, None])
            value = tl.dot(a, b, value, input_precision="ieee", out_dtype=tl.float64)
        tl.store(dest, value + tl.load(bias + col)[None, :], prior != prior)
    else:
        tl.static_assert(H <= 512 and H % 64 == 0)
        result, ok = _product(x, w, xp, wp, bias, row, col, rows, D * S, H, M, N, False)
        tl.store(dest, tl.where(ok, result, float("nan")), valid)
        tl.store(flags + slot, tl.sum((valid & ~ok).to(tl.int32)) != 0)


def occupied_projection(x, weight, bias, occupations, order, workspace):
    """Bound both integer panels, powers, row indices, counts and retry flags."""
    batch, sites = occupations.shape
    width = len(weight) // sites
    m, n = 32, 16
    # Keep the ten input digits within 50 MiB for reuse across occupied sites on Ada.
    for limit in (20480, 16384, 12288, 8192):
        panel = min(batch, limit)
        if panel * x.shape[1] > (5 << 20):
            continue
        scratch = (
            (panel + len(weight)) * (10 * x.shape[1] + 4)
            + 4 * sites * (panel + 1)
            + triton.cdiv(panel, m) * sites * triton.cdiv(width, n)
        )
        if scratch <= workspace:
            break
    else:
        return None
    with torch.cuda.device(x.device):
        result = x.new_zeros((batch, len(weight)))
        b, wp = _digits(weight)
        for offset in range(0, batch, panel):
            part = slice(offset, offset + panel)
            rows = len(x[part])
            a, xp = _digits(x[part])
            indices = x.new_empty((sites, rows), dtype=torch.int32)
            counts = indices.new_zeros(sites)
            _occupied[(triton.cdiv(rows, 256), sites)](
                occupations[part], indices, counts, rows, sites
            )
            grid = triton.cdiv(rows, m), sites, triton.cdiv(width, n)
            flags = x.new_empty(grid, dtype=torch.bool)
            args = (
                bias,
                indices,
                counts,
                result[part],
                flags,
                rows,
                sites,
                width,
                order,
                x.shape[1],
            )
            _project[grid](a, b, xp, wp, *args, m, n, False, num_warps=2, num_stages=1)
            retry = grid[0] * 2, sites, grid[2] * 2
            _project[retry](
                x[part], weight, None, None, *args, m // 2, n // 2, True, num_warps=1, num_stages=1
            )
            del args, a, xp, indices, counts, flags
    return result
