"""Small-alphabet count splitting with native PyTorch binomial draws on the caller's stream."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["n"])
def _ratios(
    logs, counts, prob, complement, trials, n, s0, s1, sc, D: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = row < n
    src = logs + row.to(tl.int64) * s0
    tail = libdevice.exp(tl.load(src + (D - 1) * s1, valid, -float("inf")))
    for j in tl.static_range(1, D):
        i = D - 1 - j
        head = libdevice.exp(tl.load(src + i * s1, valid, -float("inf")))
        total = head + tail
        tl.store(
            prob + i * n + row, tl.minimum(head, tail) / tl.where(total > 0, total, 1.0), valid
        )
        tl.store(complement + i * n + row, head > tail, valid)
        tail = total
    tl.store(trials + row, tl.load(counts + row * sc, valid, 0).to(tl.float64), valid)


@triton.jit(do_not_specialize=["n"])
def _split(
    rare, complement, trials, out, n, col, D: tl.constexpr, LAST: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = row < n
    count = tl.load(trials + row, valid, 0.0).to(tl.int64)
    rare_count = tl.load(rare + row, valid, 0.0).to(tl.int64)
    take = tl.where(tl.load(complement + row, valid, 0), count - rare_count, rare_count)
    tl.store(out + row.to(tl.int64) * D + col, take, valid)
    if LAST:
        tl.store(out + row.to(tl.int64) * D + col + 1, count - take, valid)
    else:
        tl.store(trials + row, (count - take).to(tl.float64), valid)


def multinomial_counts(logs, counts, generator):
    """Draw the rarer tail even when 1-p rounds to one. All trials through 2**53 are exact."""
    rows, dim = logs.shape
    prob = logs.new_empty((dim - 1, rows))
    flip = torch.empty_like(prob, dtype=torch.bool)
    trials = logs.new_empty(rows)
    out = counts.new_empty((rows, dim))
    grid = (triton.cdiv(rows, 128),)
    _ratios[grid](
        logs, counts, prob, flip, trials, rows, *logs.stride(), counts.stride(0), dim, 128
    )
    for i in range(dim - 1):
        rare = torch.binomial(trials, prob[i], generator=generator)
        _split[grid](rare, flip[i], trials, out, rows, i, dim, i == dim - 2, 128)
    return out


@triton.jit(do_not_specialize=["length", "ps"])
def _children(
    prefix,
    count,
    logs,
    logp,
    parents,
    tokens,
    child,
    child_count,
    child_logp,
    length,
    dim,
    ps,
    pt,
    ls,
    lt,
    sp,
    st,
    sl,
    T: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.load(parents + row * sp)
    k = tl.load(tokens + row * st)
    t = tl.arange(0, T)
    x = tl.load(prefix + i * ps + t * pt, t < length, 0)
    tl.store(child + row.to(tl.int64) * (length + 1) + t, tl.where(t == length, k, x), t <= length)
    tl.store(child_count + row, tl.load(count + i * dim + k))
    tl.store(child_logp + row, tl.load(logp + i * sl) + tl.load(logs + i * ls + k * lt))


def children(prefix, counts, logs, logp, parent, token):
    """One warp gathers each surviving prefix and appends the sampled local ID."""
    rows, length = len(parent), prefix.shape[1]
    x = prefix.new_empty((rows, length + 1))
    count, total = parent.new_empty(rows), logp.new_empty(rows)
    _children[(rows,)](
        prefix if length else x,
        counts,
        logs,
        logp,
        parent,
        token,
        x,
        count,
        total,
        length,
        counts.shape[1],
        *prefix.stride(),
        *logs.stride(),
        parent.stride(0),
        token.stride(0),
        logp.stride(0),
        max(32, triton.next_power_of_2(length + 1)),
        num_warps=1,
    )
    return x, count, total


@triton.jit(do_not_specialize=["rows"])
def _chosen(
    count, logs, x, total, rows, sx, ls, lt, D: tl.constexpr, B: tl.constexpr, K: tl.constexpr
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    token = tl.arange(0, K)
    live = (row[:, None] < rows) & (token[None, :] < D)
    picked = tl.load(count + row[:, None] * D + token[None, :], live, 0) != 0
    value = tl.load(logs + row.to(tl.int64)[:, None] * ls + token[None, :] * lt, live, 0.0)
    choice = tl.sum(tl.where(picked, token[None, :], 0), 1)
    prev = tl.load(total + row, row < rows, 0.0)
    tl.store(total + row, prev + tl.sum(tl.where(picked, value, 0.0), 1), row < rows)
    tl.store(x + row.to(tl.int64) * sx, choice, row < rows)


def record_singletons(counts, logs, column, logp):
    """Exactly one occupied child per row. Preserve native binomial RNG ordering."""
    rows, dim = counts.shape
    _chosen[(triton.cdiv(rows, 16),)](
        counts,
        logs,
        column,
        logp,
        rows,
        column.stride(0),
        *logs.stride(),
        dim,
        16,
        triton.next_power_of_2(dim),
        num_warps=1,
    )
