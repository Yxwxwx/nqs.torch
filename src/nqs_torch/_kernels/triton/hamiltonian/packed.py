"""CUDA packing and word-based row generation using scheduler-local PyTorch streams."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    x,
    codes,
    n_rows,
    sites: tl.constexpr,
    bits: tl.constexpr,
    stride_row: tl.constexpr,
    stride_site: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    word = tl.program_id(1)
    site = tl.arange(0, S)
    col = word * (64 // bits) + site
    x = tl.load(
        x + rows[:, None] * stride_row + col[None, :] * stride_site,
        (rows[:, None] < n_rows) & (col[None, :] < sites),
        0,
    ).to(tl.uint32 if codes.dtype.element_ty == tl.int32 else tl.uint64)
    y = tl.sum(x << (bits * site[None, :]), 1)
    tl.store(codes + word * n_rows + rows, y, rows < n_rows)


def pack_cuda(x, bits):
    b, n = x.shape
    dtype = torch.int32 if n * bits <= 32 else torch.int64
    words = triton.cdiv(n * bits, 64)
    codes = torch.empty(b if words <= 1 else (words, b), device=x.device, dtype=dtype)
    if b:
        _pack[(triton.cdiv(b, 32), max(1, words))](
            x, codes, b, n, bits, *x.stride(), 32, triton.next_power_of_2(min(n, 64 // bits))
        )
    return codes


@triton.jit(do_not_specialize=["stride_word"])
def _unpack(
    words,
    x,
    size,
    sites: tl.constexpr,
    bits: tl.constexpr,
    stride: tl.constexpr,
    stride_word,
    wide: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    site = tl.arange(0, S)
    # The pitch is the unique count for a two-word batch and varies with each draw.
    if wide:
        offset = row[:, None] * stride + (bits * site[None, :] // 64) * stride_word
        word = tl.load(words + offset, (row[:, None] < size) & (site[None, :] < sites), 0)
        values = (word.to(tl.uint64) >> ((bits * site[None, :]) & 63)) & ((1 << bits) - 1)
    else:
        word = tl.load(words + row * stride, row < size, 0).to(
            tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
        )
        values = (word[:, None] >> (bits * site[None, :])) & ((1 << bits) - 1)
    tl.store(
        x + row[:, None] * sites + site[None, :],
        values.to(tl.int64),
        (row[:, None] < size) & (site[None, :] < sites),
    )


def unpack_cuda(codes, sites, bits):
    """Decode one or multiple unsigned occupation words held in signed storage."""
    size = codes.shape[-1]
    result = torch.empty((size, sites), dtype=torch.int64, device=codes.device)
    if size:
        _unpack[(triton.cdiv(size, 32),)](
            codes,
            result,
            size,
            sites,
            bits,
            codes.stride(-1),
            codes.stride(0) if codes.ndim > 1 else 0,
            codes.ndim > 1,
            32,
            triton.next_power_of_2(sites),
        )
    return result


@triton.jit
def _diagonal(words, h, interaction, out, modes: tl.constexpr, K: tl.constexpr, ecore, batch=0):
    row = tl.program_id(0)
    word = tl.load(words + row).to(tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64)
    i = tl.arange(0, K)
    if modes > 64:
        high = tl.load(words + batch + row).to(tl.uint64)
        word = tl.where(i < 64, word, high)
        occ = (word >> (i & 63)) & 1
    else:
        occ = (word >> i) & 1
    h1 = tl.load(h + i, i < modes, 0)
    two = tl.load(
        interaction + i[:, None] * modes + i[None, :],
        (i[:, None] < modes) & (i[None, :] < modes),
        0,
    )
    e = tl.sum(h1 * occ, 0) + 0.5 * tl.sum(tl.sum(two * occ[:, None] * occ[None, :], 1), 0)
    tl.store(out + row, e + tl.load(ecore))


@triton.jit
def _exchange(
    words,
    d_sites,
    d_weights,
    x_sites,
    x_weights,
    diagonal,
    keys,
    values,
    n_diag: tl.constexpr,
    n_x: tl.constexpr,
    c,
    D: tl.constexpr,
    X: tl.constexpr,
):
    row = tl.program_id(0)
    word = tl.load(words + row).to(tl.uint32)
    if n_diag:
        i = tl.arange(0, D)
        a = tl.load(d_sites + 2 * i, i < n_diag, 0)
        b = tl.load(d_sites + 2 * i + 1, i < n_diag, 0)
        idx = 2 * ((word >> a) & 1) + ((word >> b) & 1)
        d = tl.sum(tl.load(d_weights + 4 * i + idx, i < n_diag, 0), 0)
    else:
        d = 0.0
    tl.store(diagonal + row, d + tl.load(c))
    if n_x:
        i = tl.arange(0, X)
        a = tl.load(x_sites + i * 2, i < n_x, 0)
        b = tl.load(x_sites + i * 2 + 1, i < n_x, 0)
        idx = 2 * ((word >> a) & 1) + ((word >> b) & 1)
        v = tl.load(x_weights + 4 * i + idx, i < n_x, 0)
        targets = word ^ tl.where(v != 0, (1 << a) | (1 << b), 0)
        tl.store(keys + row * n_x + i, targets, i < n_x)
        tl.store(values + row * n_x + i, v, i < n_x)


def exchange_rows(words, tables):
    batch = len(words)
    n_diag, n_x = len(tables[0]), len(tables[2])
    diagonal = torch.empty(batch, dtype=torch.float64, device=words.device)
    keys = torch.empty((batch, n_x), dtype=torch.int32, device=words.device)
    values = torch.empty((batch, n_x), dtype=torch.float64, device=words.device)
    if batch:
        _exchange[(batch,)](
            words,
            *tables[:4],
            diagonal,
            keys,
            values,
            n_diag,
            n_x,
            tables[4],
            triton.next_power_of_2(max(1, n_diag)),
            triton.next_power_of_2(max(1, n_x)),
        )
    return diagonal, keys, values


@triton.jit
def _validate(
    x,
    dims,
    table,
    errors,
    batch,
    sites: tl.constexpr,
    width: tl.constexpr,
    ops: tl.constexpr,
    target: tl.constexpr,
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
    for k in tl.static_range(len(ops)):
        offset = (col[None, :] * width + tl.where(in_bounds, s, 0)) * len(ops) + k
        charge = tl.load(table + offset, mask, 0)
        if ops[k] == -1:
            total = tl.xor_sum(charge, axis=1)
        else:
            total = tl.sum(charge, axis=1)
            if ops[k]:
                total = total % ops[k]
                total = tl.where(total < 0, total + ops[k], total)
        valid_sector &= total == target[k]
    code = tl.where(bad_state, 2, tl.where(valid_sector, 0, 1))
    tl.store(errors + rows, code, rows < batch)


def validate_space_cuda(x, dims, table, operations, target):
    """Coalesce bounds and sector validation into one device readback."""
    if not len(x):
        return 0
    b, sites = x.shape
    errors = torch.empty(b, device=x.device, dtype=torch.uint8)
    _validate[(triton.cdiv(b, 32),)](
        x.contiguous(),
        dims,
        table,
        errors,
        b,
        sites,
        table.shape[1],
        operations,
        target,
        32,
        triton.next_power_of_2(sites),
    )
    return int(errors.max().item())
