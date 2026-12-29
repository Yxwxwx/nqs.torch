"""FP64 scaled cofactors from pivoted elimination of all but the last column."""

from math import prod

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nqs_torch._dispatch import cofactor_warps, use_native_cofactors


@triton.jit
def _cofactors(
    matrix, weight, scale, result, order: tl.constexpr, block: tl.constexpr, single: tl.constexpr
):
    m = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, block)
    row, col = i[:, None], i[None, :]
    active = (row < order) & (col < order)
    a = tl.load(matrix + m * order * order + row * order + col, active, 0.0)
    w = tl.load(weight + m)
    s = tl.load(scale + m)
    finite = tl.sum(tl.sum((tl.abs(a) <= 1.7976931348623157e308).to(tl.int32), 1), 0)
    # Scale rows and columns independently so global scale disparities do not
    # cause overflow in the sweep. A zero row/column contributes unit scale.
    row_norm = tl.max(tl.abs(a), 1)
    row_norm = tl.where(row_norm > 0, row_norm, 1.0)
    a = libdevice.div_rn(a, row_norm[:, None])
    col_norm = tl.max(tl.abs(a), 0)
    col_norm = tl.where(col_norm > 0, col_norm, 1.0)
    a = libdevice.div_rn(a, col_norm[None, :])
    row_log, col_log = libdevice.log(row_norm), libdevice.log(col_norm)
    terms = row_log + col_log
    if single:
        # Keep the four-warp normalization tree, including its odd-stride layout.
        if order % 2:
            pairs = tl.sum(tl.reshape(terms, (2, 4, 2)), 0)
        else:
            pairs = tl.sum(tl.reshape(terms, (4, 2, 2)), 1)
        quads = tl.sum(pairs, 1)
        total = tl.sum(tl.sum(tl.reshape(quads, (2, 2)), 0), 0)
    else:
        total = tl.sum(terms, 0)
    log_factor = libdevice.log(tl.abs(w)) - s + total
    phase = tl.where(w < 0.0, -1.0, 1.0)
    row_ids, col_ids = i, i
    valid_rank = (finite == block * block) & (w != 0.0)

    for k in range(order - 1):
        if valid_rank:
            column = tl.sum(tl.where(col == k, a, 0.0), 1)
            pivot_size, pivot_row = tl.max(
                tl.where((i >= k) & (i < order), tl.abs(column), -1.0), 0, return_indices=True
            )
            pivot_col = k
            if pivot_size < 1.4901161193847656e-8:  # sqrt(FP64 epsilon) after equilibration
                # A weak column can occur at a node even when other columns
                # can still extend the invertible leading block.
                trailing = tl.where(active & (row >= k) & (col >= k), tl.abs(a), -1.0)
                candidates, columns = tl.max(trailing, 1, return_indices=True)
                pivot_size, pivot_row = tl.max(candidates, 0, return_indices=True)
                pivot_col = tl.sum(tl.where(i == pivot_row, columns, 0), 0)
                other = tl.sum(tl.where(col == pivot_col, a, 0.0), 1)
                a = tl.where(
                    col == k, other[:, None], tl.where(col == pivot_col, column[:, None], a)
                )
                old = tl.sum(tl.where(i == k, col_ids, 0), 0)
                new = tl.sum(tl.where(i == pivot_col, col_ids, 0), 0)
                col_ids = tl.where(i == k, new, tl.where(i == pivot_col, old, col_ids))

            valid_rank = pivot_size > 0.0
            if valid_rank:
                old_row = tl.sum(tl.where(row == k, a, 0.0), 0)
                chosen = tl.sum(tl.where(row == pivot_row, a, 0.0), 0)
                a = tl.where(
                    row == k, chosen[None, :], tl.where(row == pivot_row, old_row[None, :], a)
                )
                old = tl.sum(tl.where(i == k, row_ids, 0), 0)
                new = tl.sum(tl.where(i == pivot_row, row_ids, 0), 0)
                row_ids = tl.where(i == k, new, tl.where(i == pivot_row, old, row_ids))
                column = tl.sum(tl.where(col == k, a, 0.0), 1)
                pivot = tl.sum(tl.where(i == k, chosen, 0.0), 0)
                reciprocal = libdevice.div_rn(tl.full((), 1.0, tl.float64), pivot)
                multiplier = column * reciprocal
                a = tl.fma(-multiplier[:, None], chosen[None, :], a)
                a = tl.where(row == k, chosen[None, :] * reciprocal, a)
                a = tl.where(col == k, tl.where(row == k, reciprocal, -multiplier[:, None]), a)
                log_factor += libdevice.log(tl.abs(pivot))
                phase *= tl.where((pivot < 0.0) ^ (pivot_row != k) ^ (pivot_col != k), -1.0, 1.0)

    # After sweeping to [B^-1, u; -v, S], the pivoted input's adjugate is
    # det(B) times [S B^-1 + u v, -u; -v, 1]. S can be exactly zero.
    last = order - 1
    u = tl.sum(tl.where(col == last, a, 0.0), 1)
    neg_v = tl.sum(tl.where(row == last, a, 0.0), 0)
    schur = tl.sum(tl.where(i == last, u, 0.0), 0)
    adj = tl.fma(-u[:, None], neg_v[None, :], schur * a)
    adj = tl.where(col == last, -u[:, None], adj)
    adj = tl.where(row == last, neg_v[None, :], adj)
    adj = tl.where((row == last) & (col == last), 1.0, adj)
    # Transpose the adjugate and undo both pivot permutations. Cofactor (r,c)
    # excludes the scale of original row r and original column c.
    row_log = tl.gather(row_log, row_ids, 0)
    col_log = tl.gather(col_log, col_ids, 0)
    logabs = libdevice.log(tl.abs(adj)) + log_factor - row_log[None, :] - col_log[:, None]
    value = phase * tl.where(adj < 0, -1.0, 1.0) * libdevice.exp(logabs)
    value = tl.where(valid_rank & (adj != 0.0), value, 0.0)
    value = tl.where(finite == block * block, value, float("nan"))
    offset = m * order * order + row_ids[None, :] * order + col_ids[:, None]
    tl.store(result + offset, value, active)


def cofactors(matrix, weight, scale):
    """Evaluate signed, weighted cofactors for physical [..., N, N] FP64 batches."""
    count = prod(matrix.shape[:-2])
    order = matrix.shape[-1]
    if not count:
        return torch.empty_like(matrix, memory_format=torch.contiguous_format)
    weight = weight.resolve_neg().contiguous()
    inputs = (
        matrix.resolve_neg().contiguous(),
        weight,
        scale.resolve_neg().expand_as(weight).contiguous(),
    )
    if use_native_cofactors(matrix, count) and all(
        t.dtype == torch.float64 and not t.requires_grad and not t.is_neg() for t in inputs
    ):
        from nqs_torch._native import native_operator

        sweep = native_operator(matrix.device, "weighted_cofactors")
        if sweep is not None:
            return sweep(*inputs)

    num_warps = cofactor_warps(matrix)
    result = torch.empty_like(matrix, memory_format=torch.contiguous_format)
    with torch.cuda.device(matrix.device):
        _cofactors[(count,)](
            *inputs,
            result,
            order,
            triton.next_power_of_2(order),
            num_warps == 1 and 8 < order <= 16,
            num_warps=num_warps,
        )
    return result


@triton.jit
def _swap_rows(a, row, k, pivot):
    old = tl.sum(tl.where(row == k, a, 0.0), 0)
    chosen = tl.sum(tl.where(row == pivot, a, 0.0), 0)
    return tl.where(row == k, chosen[None, :], tl.where(row == pivot, old[None, :], a))


@triton.jit
def _swap_ids(ids, i, k, pivot):
    old = tl.sum(tl.where(i == k, ids, 0), 0)
    new = tl.sum(tl.where(i == pivot, ids, 0), 0)
    return tl.where(i == k, new, tl.where(i == pivot, old, ids))


@triton.jit
def _mul(x, y, u, v):
    return x * u - y * v, x * v + y * u


@triton.jit
def _complex_sweep(matrix, weight, scale, result, order: tl.constexpr, block: tl.constexpr):
    # Complete pivoting keeps the final Schur complement out of every divisor.
    m = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, block)
    r, c = i[:, None], i[None, :]
    mask = (r < order) & (c < order)
    offset = 2 * (m * order * order + r * order + c)
    x = tl.load(matrix + offset, mask, 0.0)
    y = tl.load(matrix + offset + 1, mask, 0.0)
    wr = tl.load(weight + 2 * m)
    wi = tl.load(weight + 2 * m + 1)
    norm = tl.maximum(tl.abs(x), tl.abs(y))
    finite = tl.sum(
        tl.sum(
            ((tl.abs(x) <= 1.7976931348623157e308) & (tl.abs(y) <= 1.7976931348623157e308)).to(
                tl.int32
            ),
            1,
        ),
        0,
    )
    rs = tl.max(norm, 1)
    rs = tl.where(rs > 0, rs, 1.0)
    x, y = libdevice.div_rn(x, rs[:, None]), libdevice.div_rn(y, rs[:, None])
    cs = tl.max(tl.maximum(tl.abs(x), tl.abs(y)), 0)
    cs = tl.where(cs > 0, cs, 1.0)
    x, y = libdevice.div_rn(x, cs[None, :]), libdevice.div_rn(y, cs[None, :])
    lr, lc = libdevice.log(rs), libdevice.log(cs)
    ws = tl.maximum(tl.abs(wr), tl.abs(wi))
    valid = (ws > 0) & (finite == block * block)
    logdet = libdevice.log(ws) - tl.load(scale + m) + tl.sum(lr + lc, 0)
    wr, wi = wr / ws, wi / ws
    rows, cols = i, i
    for k in range(order - 1):
        if valid:
            tail = tl.where(mask & (r >= k) & (c >= k), tl.maximum(tl.abs(x), tl.abs(y)), -1.0)
            sizes, indices = tl.max(tail, 1, return_indices=True)
            size, pr = tl.max(sizes, 0, return_indices=True)
            pc = tl.sum(tl.where(i == pr, indices, 0), 0)
            valid = size > 0
            if valid:
                rows = _swap_ids(rows, i, k, pr)
                cols = _swap_ids(cols, i, k, pc)
                x = tl.trans(_swap_rows(tl.trans(_swap_rows(x, r, k, pr)), r, k, pc))
                y = tl.trans(_swap_rows(tl.trans(_swap_rows(y, r, k, pr)), r, k, pc))
                xr = tl.sum(tl.where(r == k, x, 0.0), 0)
                yr = tl.sum(tl.where(r == k, y, 0.0), 0)
                xc = tl.sum(tl.where(c == k, x, 0.0), 1)
                yc = tl.sum(tl.where(c == k, y, 0.0), 1)
                u = tl.sum(tl.where(i == k, xr, 0.0), 0) / size
                v = tl.sum(tl.where(i == k, yr, 0.0), 0) / size
                sign = tl.where((pr != k) ^ (pc != k), -1.0, 1.0)
                wr, wi = _mul(wr, wi, u * sign, v * sign)
                logdet += libdevice.log(size)
                inv = 1.0 / (u * u + v * v) / size
                a, b = u * inv, -v * inv
                mx, my = _mul(xc, yc, a, b)
                tx, ty = _mul(mx[:, None], my[:, None], xr[None, :], yr[None, :])
                sx, sy = _mul(xr, yr, a, b)
                x = tl.where(r == k, sx[None, :], x - tx)
                y = tl.where(r == k, sy[None, :], y - ty)
                x = tl.where(c == k, tl.where(r == k, a, -mx[:, None]), x)
                y = tl.where(c == k, tl.where(r == k, b, -my[:, None]), y)

    last = order - 1
    ux = tl.sum(tl.where(c == last, x, 0.0), 1)
    uy = tl.sum(tl.where(c == last, y, 0.0), 1)
    vx = tl.sum(tl.where(r == last, x, 0.0), 0)
    vy = tl.sum(tl.where(r == last, y, 0.0), 0)
    sx = tl.sum(tl.where(i == last, ux, 0.0), 0)
    sy = tl.sum(tl.where(i == last, uy, 0.0), 0)
    ax, ay = _mul(x, y, sx, sy)
    bx, by = _mul(ux[:, None], uy[:, None], vx[None, :], vy[None, :])
    ax = tl.where(c == last, -ux[:, None], ax - bx)
    ay = tl.where(c == last, -uy[:, None], ay - by)
    ax = tl.where(r == last, tl.where(c == last, 1.0, vx[None, :]), ax)
    ay = tl.where(r == last, tl.where(c == last, 0.0, vy[None, :]), ay)
    ax, ay = _mul(ax, ay, wr, wi)
    logs = logdet - tl.gather(lr, rows, 0)[None, :] - tl.gather(lc, cols, 0)[:, None]
    offset = 2 * (m * order * order + rows[None, :] * order + cols[:, None])
    for j in tl.static_range(2):
        part = ax if j == 0 else ay
        value = tl.where(part < 0, -1.0, 1.0) * libdevice.exp(libdevice.log(tl.abs(part)) + logs)
        value = tl.where(valid & (part != 0), value, 0.0)
        value = tl.where(finite == block * block, value, float("nan"))
        tl.store(result + offset + j, value, mask)


def complex_cofactors(matrix, weight, scale):
    """Compute scaled complex128 cofactor tiles including rank N-1 nodes."""
    count = prod(matrix.shape[:-2])
    order = matrix.shape[-1]
    result = torch.empty_like(matrix, memory_format=torch.contiguous_format)
    if count:
        with torch.cuda.device(matrix.device):
            _complex_sweep[(count,)](
                torch.view_as_real(matrix.resolve_conj().resolve_neg().contiguous()),
                torch.view_as_real(weight.resolve_conj().resolve_neg().contiguous()),
                scale.resolve_neg().expand_as(weight).contiguous(),
                torch.view_as_real(result),
                order,
                triton.next_power_of_2(order),
                num_warps=cofactor_warps(matrix),
            )
    return result
