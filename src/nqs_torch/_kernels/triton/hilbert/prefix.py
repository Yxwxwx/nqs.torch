"""Evaluate a bounded charge automaton for a batch of complete or partial rows."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _masks(
    x,
    table,
    out,
    valid,
    batch,
    length,
    sx,
    sy,
    width: tl.constexpr,
    last: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    tok = tl.arange(0, D)
    live = rows < batch
    node = tl.full((B,), 0, tl.int64)
    ok = tl.full((B,), True, tl.int1)
    for site in range(length):
        base = tl.load(table + 2 * site)
        dim = tl.load(table + 2 * site + 1)
        src = base + node * dim
        if not last:
            dst = tl.load(
                table + src[:, None] + tok[None, :], live[:, None] & (tok[None, :] < dim), -1
            )
            pos = (rows.to(tl.int64) * length + site) * width
            tl.store(
                out + pos[:, None] + tok[None, :], dst >= 0, live[:, None] & (tok[None, :] < width)
            )
        value = tl.load(x + rows.to(tl.int64) * sx + site * sy, live, 0)
        nxt = tl.load(table + src + value, live & (value >= 0) & (value < dim), -1)
        ok &= nxt >= 0
        node = tl.maximum(nxt, 0)
    if last:
        base = tl.load(table + 2 * length)
        dst = tl.load(
            table + (base + node * width)[:, None] + tok[None, :],
            live[:, None] & (tok[None, :] < width),
            -1,
        )
        tl.store(
            out + (rows.to(tl.int64) * width)[:, None] + tok[None, :],
            dst >= 0,
            live[:, None] & (tok[None, :] < width),
        )
    tl.store(valid + rows, ok, live)


def prefix_masks(x, table, width, last):
    """One device loop per group of rows, including local-ID and sector validation."""
    b, length = x.shape
    out = torch.empty((b, width) if last else (b, length, width), dtype=torch.bool, device=x.device)
    valid = torch.empty(b, device=x.device, dtype=torch.bool)
    if b:
        tile = 16
        _masks[(triton.cdiv(b, tile),)](
            x,
            table,
            out,
            valid,
            b,
            length,
            *x.stride(),
            width,
            last,
            tile,
            triton.next_power_of_2(width),
            num_warps=1,
        )
        torch._assert_async(
            valid.all(), "illegal local ID or prefix outside the selected charge sector"
        )
    return out


@triton.jit(do_not_specialize=["n", "states"])
def _condition(
    logits,
    nodes,
    table,
    out,
    valid,
    n,
    states,
    s0,
    s1,
    sn,
    width: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    token = tl.arange(0, D)
    live = row < n
    node = tl.load(nodes + row * sn, live, -1)
    cells = live[:, None] & (token[None, :] < width)
    address = node[:, None] * width + token[None, :]
    legal = tl.load(table + address, cells & ((node >= 0) & (node < states))[:, None], -1) >= 0
    value = tl.load(
        logits + row.to(tl.int64)[:, None] * s0 + token[None, :] * s1, cells, -float("inf")
    )
    masked = tl.where(legal, value, -float("inf"))
    maximum = tl.max(masked, 1)
    normal = masked - maximum[:, None]
    log_z = libdevice.log(tl.sum(libdevice.exp(normal), 1))
    tl.store(
        out + row.to(tl.int64)[:, None] * width + token[None, :], normal - log_z[:, None], cells
    )
    invalid = live & (
        (maximum == -float("inf"))
        | tl.max(((value != value) | (value == float("inf"))).to(tl.int32), 1)
    )
    tl.store(valid + tl.program_id(0), tl.max(invalid.to(tl.int32), 0) == 0)


def conditional_logs(logits, nodes, table):
    """Apply the legal-successor table and normalize each small-vocabulary row in FP64."""
    # A custom recurrent cell can return an imaginary view of a conjugate tensor.
    logits = logits.resolve_neg()
    rows, width = logits.shape
    out = torch.empty_like(logits, memory_format=torch.contiguous_format)
    if rows:
        block = 16
        blocks = triton.cdiv(rows, block)
        valid = torch.empty(blocks, device=nodes.device, dtype=torch.bool)
        _condition[(blocks,)](
            logits,
            nodes,
            table,
            out,
            valid,
            rows,
            len(table),
            *logits.stride(),
            nodes.stride(0),
            width,
            block,
            triton.next_power_of_2(width),
            num_warps=1,
        )
        torch._assert_async(
            valid.all() if blocks > 1 else valid[0],
            "invalid logits or no positive-probability legal successor",
        )
    return out
