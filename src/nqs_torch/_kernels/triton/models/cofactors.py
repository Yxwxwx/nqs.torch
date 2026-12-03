"""FP64 scaled cofactors from pivoted elimination of all but the last column."""

from math import prod

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

if hasattr(tl, "gather"):

    @triton.jit
    def _permute(values, ids, i):
        return tl.gather(values, ids, 0)

else:

    @triton.jit
    def _permute(values, ids, i):
        # Triton-MUSA 3.2 has no gather. The indices form a permutation.
        return tl.sum(tl.where(i[:, None] == ids[None, :], values[:, None], 0.0), 0)


@triton.jit
def _cofactors(matrix, weight, scale, result, order: tl.constexpr, block: tl.constexpr):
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
    log_factor = libdevice.log(tl.abs(w)) - s + tl.sum(row_log + col_log, 0)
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
    row_log = _permute(row_log, row_ids, i)
    col_log = _permute(col_log, col_ids, i)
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
    result = torch.empty_like(matrix, memory_format=torch.contiguous_format)
    if count:
        with torch.get_device_module(matrix.device).device(matrix.device):
            _cofactors[(count,)](
                matrix.contiguous(),
                weight.contiguous(),
                scale.expand_as(weight).contiguous(),
                result,
                order,
                triton.next_power_of_2(order),
                num_warps=4,
            )
    return result
