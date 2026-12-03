"""Row-wise FP64 layer normalization with a single device write."""

from struct import pack, unpack

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _normalize(
    inputs,
    weight,
    bias,
    output,
    rows,
    EPS_BITS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    mask = (row[:, None] < rows) & (col[None, :] < WIDTH)
    x = tl.load(inputs + row[:, None] * WIDTH + col[None, :], mask, 0.0)
    anchor = tl.load(inputs + row * WIDTH, row < rows, 0.0)
    delta = tl.where(col[None, :] < WIDTH, x - anchor[:, None], 0.0)
    mean = tl.sum(delta, axis=1) / WIDTH
    centered = tl.where(col[None, :] < WIDTH, delta - mean[:, None], 0.0)
    variance = tl.sum(centered * centered, axis=1) / WIDTH
    eps = tl.full((), EPS_BITS, tl.int64).to(tl.float64, bitcast=True)
    inv = 1.0 / libdevice.sqrt(variance + eps)
    scale = tl.load(weight + col, col < WIDTH, 0.0)
    shift = tl.load(bias + col, col < WIDTH, 0.0)
    result = (centered * inv[:, None]) * scale[None, :] + shift[None, :]
    tl.store(output + row[:, None] * WIDTH + col[None, :], result, mask)


def normalize(inputs, weight, bias, eps, output_dtype):
    """Normalize contiguous FP64 rows and store directly in the next affine dtype."""
    width = inputs.shape[-1]
    rows = inputs.numel() // width
    out = inputs.new_empty(inputs.shape, dtype=output_dtype)
    if rows:
        # Carry the original FP64 epsilon through Triton's scalar launch ABI.
        eps_bits = unpack("<q", pack("<d", eps))[0]
        with torch.cuda.device(inputs.device):
            _normalize[(triton.cdiv(rows, 4),)](
                inputs,
                weight,
                bias,
                out,
                rows,
                eps_bits,
                width,
                triton.next_power_of_2(width),
                4,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out
