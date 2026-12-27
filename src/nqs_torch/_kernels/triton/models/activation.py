"""FP64 epilogue for a private linear output buffer."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["n"])
def _bias_silu(X, B, n, WIDTH: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(X + i, i < n, 0.0) + tl.load(B + i % WIDTH)
    y = libdevice.div_rn(x, 1.0 + libdevice.exp(-x))
    tl.store(X + i, y, i < n)


def bias_silu_(values, bias):
    with torch.cuda.device(values.device):
        _bias_silu[(triton.cdiv(values.numel(), 128),)](values, bias, values.numel(), len(bias))
    return values
