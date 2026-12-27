"""FP64 spatial SiLU inference."""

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


@triton.jit(do_not_specialize=["rows"])
def _site_silu(X, T, B, Y, rows, SITES: tl.constexpr, WIDTH: tl.constexpr):
    i = tl.program_id(0) * 4 + tl.arange(0, 4)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.full((4, 32), 0.0, tl.float64)
    for site in tl.static_range(SITES):
        c = tl.load(X + i * SITES + site, i < rows, 0).to(tl.int32)
        acc += tl.load(
            T + (site * 3 + c[:, None]) * WIDTH + j[None, :],
            ((c >= 0) & (c < 3))[:, None],
            float("nan"),
        )
    v = acc + tl.load(B + j)[None, :]
    out = libdevice.div_rn(v, 1.0 + libdevice.exp(-v))
    tl.store(Y + i[:, None] * WIDTH + j[None, :], out, i[:, None] < rows)


def site_silu(x, embedding, weight, bias):
    """Distribute the first linear map over sites before reading their occupancies."""
    rows, sites = x.shape
    width = len(bias)
    with torch.cuda.device(x.device):
        table = embedding @ weight.view(width, sites, -1).permute(1, 2, 0)
        result = weight.new_empty((rows, width))
        _site_silu[(triton.cdiv(rows, 4), width // 32)](x, table, bias, result, rows, sites, width)
    return result
