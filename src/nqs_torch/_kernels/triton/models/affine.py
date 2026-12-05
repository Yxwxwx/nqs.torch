"""Fused feature projections and GELU epilogues."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gelu(
    value, bias, out, count, WIDTH: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(value + index, index < count, 0.0)
    if HAS_BIAS:
        z += tl.load(bias + index % WIDTH)
    result = (0.5 * z) * (1.0 + libdevice.erf(z * 0.7071067811865476))
    tl.store(out + index, result, index < count)


def gelu(value, bias, *, dtype):
    """Apply the FP32 epilogue and prepare the next layer's operand in one launch."""
    output = value.new_empty(value.shape, dtype=dtype)
    count = value.numel()
    if count:
        with torch.cuda.device(value.device):
            _gelu[(triton.cdiv(count, 256),)](
                value,
                value if bias is None else bias,
                output,
                count,
                value.shape[-1],
                bias is not None,
                256,
            )
    return output


@triton.jit(do_not_specialize=["M"])
def _fp64_linear_gelu(X, W, Bias, Out, M, K: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, TILE)
    value = tl.zeros((TILE, TILE), tl.float64)
    for part in range(tl.cdiv(K, TILE)):
        k = part * TILE + lane
        left = tl.load(X + row[:, None] * K + k[None, :], (row[:, None] < M) & (k[None, :] < K), 0)
        right = tl.load(W + col[None, :] * K + k[:, None], k[:, None] < K, 0)
        value = tl.dot(left, right, value, input_precision="ieee", out_dtype=tl.float64)
    z = value + tl.load(Bias + col)[None, :]
    out = (0.5 * z) * (1.0 + libdevice.erf(z * 0.7071067811865476))
    tl.store(Out + row[:, None] * 128 + col[None, :], out, row[:, None] < M)


def fp64_linear_gelu(inputs, weight, bias):
    """Compute an FP64 affine map to width 128 followed by exact-erf GELU."""
    rows, width = inputs.shape
    output = inputs.new_empty((rows, 128))
    with torch.cuda.device(inputs.device):
        _fp64_linear_gelu[(triton.cdiv(rows, 16), 8)](
            inputs, weight, bias, output, rows, width, 16, num_warps=4
        )
    return output
