"""Fused matrix-free SpMM for the packed binary sector, with FP64 components."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _apply_exchange(
    codes,
    ranks,
    diag_shifts,
    diag_value,
    pair_shifts,
    pair_value,
    vector,
    output,
    size,
    constant,
    columns: tl.constexpr,
    nd: tl.constexpr,
    ne: tl.constexpr,
    complex_dtype: tl.constexpr,
    block: tl.constexpr,
    start=0,
):
    # The column axis is contiguous. No full-system connection table is loaded or written.
    idx = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row, column = idx // columns, idx % columns
    valid = row < size
    if codes is None:
        code = (row + start).to(tl.int32)
    else:
        code = tl.load(codes + row, valid, 0)
    origin = (row + start) * columns + column
    diagonal_r = tl.full((block,), 0.0, tl.float64) + tl.load(constant)
    if complex_dtype:
        diagonal_i = tl.full((block,), 0.0, tl.float64) + tl.load(constant + 1)
    for i in range(nd):
        a = tl.load(diag_shifts + 2 * i)
        b = tl.load(diag_shifts + 2 * i + 1)
        first = (code >> a) & 1
        pattern = first * 2 + ((code >> b) & 1)
        if complex_dtype:
            diagonal_r += tl.load(diag_value + (4 * i + pattern) * 2)
            diagonal_i += tl.load(diag_value + (4 * i + pattern) * 2 + 1)
        else:
            diagonal_r += tl.load(diag_value + 4 * i + pattern)
    if complex_dtype:
        xr = tl.load(vector + 2 * origin, valid, 0)
        xi = tl.load(vector + 2 * origin + 1, valid, 0)
        out_r = diagonal_r * xr - diagonal_i * xi
        out_i = diagonal_r * xi + diagonal_i * xr
    else:
        out_r = diagonal_r * tl.load(vector + origin, valid, 0)
    for i in range(ne):
        a = tl.load(pair_shifts + 2 * i)
        b = tl.load(pair_shifts + 2 * i + 1)
        left, right = (code >> a) & 1, (code >> b) & 1
        pattern = left * 2 + right
        other_code = code ^ ((1 << a) | (1 << b))
        if ranks is None:
            enabled = valid
            other = other_code
        else:
            enabled = valid & (left != right)
            other = tl.load(ranks + other_code, enabled, 0)
        loc = other.to(tl.int64) * columns + column
        if complex_dtype:
            weight_r = tl.load(pair_value + (4 * i + pattern) * 2)
            weight_i = tl.load(pair_value + (4 * i + pattern) * 2 + 1)
            xr = tl.load(vector + 2 * loc, enabled, 0)
            xi = tl.load(vector + 2 * loc + 1, enabled, 0)
            out_r += weight_r * xr - weight_i * xi
            out_i += weight_r * xi + weight_i * xr
        else:
            weight_r = tl.load(pair_value + 4 * i + pattern)
            out_r += weight_r * tl.load(vector + loc, enabled, 0)
    if complex_dtype:
        tl.store(output + 2 * idx, out_r, valid)
        tl.store(output + 2 * idx + 1, out_i, valid)
    else:
        tl.store(output + idx, out_r, valid)


def make_apply(codes, ranks, diagonal, exchange, constant, dtype, device, *, start=0, size):
    """Upload sector words, ranks and O(local terms) lookup tables once."""
    if codes is not None:
        codes = torch.as_tensor(codes.astype(np.int32), device=device)
        ranks = torch.as_tensor(ranks, device=device)

    def tables(entries):
        shifts = np.asarray(list(entries), dtype=np.int32)
        values = np.asarray(list(entries.values()), dtype=dtype).view(np.float64)
        return torch.as_tensor(shifts, device=device), torch.as_tensor(values, device=device)

    diagonal = tables(diagonal)
    exchange = tables(exchange)
    c = complex(constant)
    constant = torch.tensor([c.real, c.imag], dtype=torch.float64, device=device)
    nd, ne = diagonal[0].shape[0], exchange[0].shape[0]

    def matmat(v):
        x = v.contiguous()
        y = x.new_empty((size, x.shape[1]))
        if not y.numel():
            return y
        components_in, components_out = x, y
        is_complex = x.is_complex()
        if is_complex:
            components_in = torch.view_as_real(x.resolve_conj())
            components_out = torch.view_as_real(y)
        block = 128
        _apply_exchange[(triton.cdiv(y.numel(), block),)](
            codes,
            ranks,
            *diagonal,
            *exchange,
            components_in,
            components_out,
            y.shape[0],
            constant,
            x.shape[1],
            nd,
            ne,
            is_complex,
            block,
            start=start,
        )
        return y

    return matmat
