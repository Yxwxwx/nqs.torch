"""Warp-level layer normalization and linear projection for small decode batches."""

import torch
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
    residual,
    out,
    eps: tl.constexpr,
    sx,
    si,
    so,
    sw,
    ss,
    sh,
    sb,
    sr,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    GELU: tl.constexpr,
    COMPUTE: tl.constexpr,
    NORMALIZE: tl.constexpr,
    RESIDUAL: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, K)
    o = tile * N + tl.arange(0, N)
    a = tl.load(x + row.to(tl.int64) * sx + i * si, i < INPUTS, 0.0)
    z = a
    if NORMALIZE:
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
    if COMPUTE == 16:
        z = z.to(tl.float16).to(tl.float32)
        w = w.to(tl.float32)
    elif COMPUTE == 32:
        z = z.to(tl.float32)
    y = tl.sum(z[None, :] * w, 1) + tl.load(bias + o * sb, o < OUTPUTS, 0.0)
    if GELU:
        y = 0.5 * y * (1.0 + libdevice.erf(y * 0.7071067811865475244))
    if RESIDUAL:
        skip = tl.load(residual + row.to(tl.int64) * sr + o, o < OUTPUTS, 0.0)
        y = skip + y.to(skip.dtype)
    tl.store(out + row.to(tl.int64) * OUTPUTS + o, y, o < OUTPUTS)


def project(x, norm, linear, *, gelu=False, operands=None, norm_operands=None, residual=None):
    """One warp reuses the normalized token for a tile of output features."""
    rows, _, width = x.shape
    outputs = linear.out_features
    weight, bias = (linear.weight, linear.bias) if operands is None else operands
    scale, shift = (bias, bias)
    if norm is not None:
        scale, shift = (norm.weight, norm.bias) if norm_operands is None else norm_operands
    compute = weight.element_size() * 8
    dtype = weight.dtype if operands is None else torch.float32
    out = x.new_empty((rows, 1, outputs), dtype=dtype if residual is None else residual.dtype)
    if not rows:
        return out
    tile = min(8, triton.next_power_of_2(outputs))
    _project[(rows, triton.cdiv(outputs, tile))](
        x,
        scale,
        shift,
        weight,
        bias,
        bias if residual is None else residual,
        out,
        0.0 if norm is None else norm.eps,
        x.stride(0),
        x.stride(2),
        *weight.stride(),
        scale.stride(0),
        shift.stride(0),
        bias.stride(0),
        0 if residual is None else residual.stride(0),
        width,
        outputs,
        triton.next_power_of_2(width),
        tile,
        gelu,
        compute,
        norm is not None,
        residual is not None,
        num_warps=1,
    )
    return out
