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
    i = tl.arange(0, K)
    h1 = tl.load(h + i, i < modes, 0)
    if modes > 64:
        # A full K² tile spills hundreds of registers on multiword configurations.
        B: tl.constexpr = 8 if K == 128 else 4
        word = tl.load(words + (i // 64) * batch + row, i < modes, 0).to(tl.uint64)
        occ = (word >> (i & 63)) & 1
        potential = tl.zeros((K,), tl.float64)
        for start in range(0, modes, B):
            j = start + tl.arange(0, B)
            packed = tl.load(words + (start // 64) * batch + row).to(tl.uint64)
            active = (packed >> (j & 63)) & 1
            two = tl.load(
                interaction + j[:, None] * modes + i[None, :],
                (j[:, None] < modes) & (i[None, :] < modes),
                0.0,
            )
            potential += tl.sum(two * active[:, None], 0)
        e = tl.sum(h1 * occ, 0) + 0.5 * tl.sum(potential * occ, 0)
    else:
        word = tl.load(words + row).to(
            tl.uint32 if words.dtype.element_ty == tl.int32 else tl.uint64
        )
        occ = (word >> i) & 1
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
