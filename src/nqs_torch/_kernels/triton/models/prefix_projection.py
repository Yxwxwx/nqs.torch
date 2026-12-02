"""Warp-level layer normalization and linear projection for small FP64 decode batches."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _project(
    x,
    scale,
    shift,
    weight,
    bias,
    out,
    eps: tl.constexpr,
    sx,
    si,
    so,
    sw,
    ss,
    sh,
    sb,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    GELU: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, K)
    o = tile * N + tl.arange(0, N)
    a = tl.load(x + row.to(tl.int64) * sx + i * si, i < INPUTS, 0.0)
    delta = tl.where(i < INPUTS, a - tl.load(x + row.to(tl.int64) * sx), 0.0)
    centered = tl.where(i < INPUTS, delta - tl.sum(delta, 0) / INPUTS, 0.0)
    inv = 1.0 / libdevice.sqrt(tl.sum(centered * centered, 0) / INPUTS + eps)
    z = centered * inv * tl.load(scale + i * ss, i < INPUTS, 0.0) + tl.load(
        shift + i * sh, i < INPUTS, 0.0
    )
    w = tl.load(
        weight + o[:, None] * so + i[None, :] * sw,
        (o[:, None] < OUTPUTS) & (i[None, :] < INPUTS),
        0.0,
    )
    y = tl.sum(z[None, :] * w, 1) + tl.load(bias + o * sb, o < OUTPUTS, 0.0)
    if GELU:
        y = 0.5 * y * (1.0 + libdevice.erf(y * 0.7071067811865475244))
    tl.store(out + row.to(tl.int64) * OUTPUTS + o, y, o < OUTPUTS)


def project(x, norm, linear, *, gelu=False):
    """One warp reuses the normalized token for a tile of output features."""
    rows, _, width = x.shape
    outputs = linear.out_features
    out = x.new_empty((rows, 1, outputs))
    if not rows:
        return out
    tile = min(8, triton.next_power_of_2(outputs))
    _project[(rows, triton.cdiv(outputs, tile))](
        x,
        norm.weight,
        norm.bias,
        linear.weight,
        linear.bias,
        out,
        norm.eps,
        x.stride(0),
        x.stride(2),
        *linear.weight.stride(),
        norm.weight.stride(0),
        norm.bias.stride(0),
        linear.bias.stride(0),
        width,
        outputs,
        triton.next_power_of_2(width),
        tile,
        gelu,
        num_warps=1,
    )
    return out
