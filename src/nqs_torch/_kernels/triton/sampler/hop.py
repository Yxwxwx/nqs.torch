"""Select an active hop and count reverse moves without storing a chain-by-edge table."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _hop(
    x,
    edges,
    uniforms,
    out,
    correction,
    chains,
    row_stride: tl.constexpr,
    site_stride: tl.constexpr,
    sites: tl.constexpr,
    n_edges: tl.constexpr,
    bits: tl.constexpr,
    rows: tl.constexpr,
    moves: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    valid = row < chains
    m = tl.arange(0, moves)
    edge = m % n_edges
    spin = m // n_edges
    src = tl.load(edges + 2 * edge).to(tl.int32)
    dst = tl.load(edges + 2 * edge + 1).to(tl.int32)
    base = x + row[:, None] * row_stride
    a = tl.load(base + src[None, :] * site_stride, valid[:, None], 0).to(tl.int32)
    b = tl.load(base + dst[None, :] * site_stride, valid[:, None], 0).to(tl.int32)
    enabled = m[None, :] < n_edges * bits
    active = (((a ^ b) >> spin[None, :]) & 1) * enabled.to(tl.int32)
    size = tl.sum(active, 1) + 1
    u = tl.load(uniforms + row, valid, 0.0)
    rank = (u * size).to(tl.int32)
    selected = (active == 1) & (tl.cumsum(active, 1) == rank[:, None])
    # Encode the empty selection as zero and broadcast the chosen edge.
    choice = tl.sum(tl.where(selected, m[None, :] + 1, 0), 1)
    pos = tl.maximum(choice - 1, 0)
    i = tl.load(edges + 2 * (pos % n_edges)).to(tl.int32)
    j = tl.load(edges + 2 * (pos % n_edges) + 1).to(tl.int32)
    mask = tl.where(choice == 0, 0, 1 << (pos // n_edges))
    # Only the selected spin changes. Edges touching exactly one end toggle.
    ma = (src[None, :] == i[:, None]) | (src[None, :] == j[:, None])
    mb = (dst[None, :] == i[:, None]) | (dst[None, :] == j[:, None])
    toggled = (ma ^ mb) & enabled & ((mask[:, None] >> spin[None, :]) == 1)
    reverse = tl.sum(active ^ toggled.to(tl.int32), 1) + 1
    delta = libdevice.log(size.to(tl.float64) / reverse.to(tl.float64))
    tl.store(correction + row, delta, valid)
    site = tl.arange(0, width)
    keep = valid[:, None] & (site[None, :] < sites)
    before = tl.load(base + site[None, :] * site_stride, keep, 0)
    change = (site[None, :] == i[:, None]) | (site[None, :] == j[:, None])
    tl.store(
        out + row[:, None] * sites + site[None, :],
        before ^ tl.where(change, mask[:, None], 0).to(tl.int64),
        keep,
    )


def hop(x, edges, bits, u):
    moves = triton.next_power_of_2(len(edges) * bits)
    width = triton.next_power_of_2(x.shape[1])
    rows = max(1, min(16, 512 // max(moves, width)))
    out = x.new_empty(x.shape)
    correction = torch.empty_like(u)
    with torch.cuda.device(x.device):
        _hop[(triton.cdiv(len(x), rows),)](
            x,
            edges,
            u,
            out,
            correction,
            len(x),
            *x.stride(),
            x.shape[1],
            len(edges),
            bits,
            rows,
            moves,
            width,
            num_warps=4,
        )
    return out, correction
