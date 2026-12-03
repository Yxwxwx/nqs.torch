"""Elementwise FP32 bias and GELU epilogue for Tensor Core projections."""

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
