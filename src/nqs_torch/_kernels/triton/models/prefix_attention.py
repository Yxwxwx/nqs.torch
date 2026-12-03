"""Single-token attention over FP32 or FP64 KV pages shared by sibling prefixes."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _extend(previous, page, paths, length, row_stride, page_stride, T: tl.constexpr):
    row = tl.program_id(0)
    time = tl.arange(0, T)
    prior = tl.load(previous + row * row_stride + time, time < length, 0)
    # Every address stays backed by its owning PyTorch page for the life of the path.
    addr = (page + row.to(tl.int64) * page_stride).to(tl.int64)
    tl.store(
        paths + row * (length + 1) + time, tl.where(time == length, addr, prior), time <= length
    )


def extend_paths(previous, page):
    rows, length = previous.shape
    paths = previous.new_empty((rows, length + 1))
    if not rows:
        return paths
    _extend[(rows,)](
        previous if length else paths,
        page,
        paths,
        length,
        previous.stride(0),
        page.stride(0),
        triton.next_power_of_2(length + 1),
        num_warps=1,
    )
    return paths


@triton.jit
def _attend(
    qkv,
    paths,
    page,
    output,
    length,
    s_row,
    s_kv,
    s_head,
    s_feature,
    layer_offset,
    page_stride,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    d, t = tl.arange(0, D), tl.arange(0, T)
    width = HEADS * WIDTH
    src = qkv + row.to(tl.int64) * s_row + head * s_head + d * s_feature
    q = tl.load(src, d < WIDTH, 0.0) * (WIDTH**-0.5)
    k = tl.load(src + s_kv, d < WIDTH, 0.0)
    v = tl.load(src + 2 * s_kv, d < WIDTH, 0.0)
    dst = page + row.to(tl.int64) * page_stride + layer_offset + head * WIDTH + d
    tl.store(dst, k, d < WIDTH)
    tl.store(dst + width, v, d < WIDTH)
    addr = tl.load(paths + row * length + t, t < length - 1, 0)
    hist = addr.to(tl.pointer_type(page.dtype.element_ty))[:, None]
    hist = hist + layer_offset + head * WIDTH + d[None, :]
    live = (t[:, None] < length - 1) & (d[None, :] < WIDTH)
    old_k = tl.load(hist, live, 0.0)
    old_v = tl.load(hist + width, live, 0.0)
    keys = tl.where(t[:, None] == length - 1, k[None, :], old_k)
    vals = tl.where(t[:, None] == length - 1, v[None, :], old_v)
    score = tl.where(t < length, tl.sum(q[None, :] * keys, 1), -float("inf"))
    prob = libdevice.exp(score - tl.max(score, 0))
    weight = prob / tl.sum(prob, 0)
    out = tl.sum(weight[:, None] * vals, 0)
    tl.store(output + row.to(tl.int64) * width + head * WIDTH + d, out, d < WIDTH)


def attend(qkv, layer, *, paths, page):
    """Read each ancestor directly and publish this layer's K,V on the current stream."""
    rows, _, _, heads, width = qkv.shape
    length = paths.shape[1]
    t, d = triton.next_power_of_2(length), triton.next_power_of_2(width)
    output = qkv.new_empty((rows, heads, 1, width))
    if not rows:
        return output
    _attend[(rows, heads)](
        qkv,
        paths,
        page,
        output,
        length,
        qkv.stride(0),
        qkv.stride(2),
        qkv.stride(3),
        qkv.stride(4),
        layer * page.stride(1),
        page.stride(0),
        heads,
        width,
        t,
        d,
        num_warps=1 if t * d <= 256 else 4,
    )
    return output
