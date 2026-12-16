"""CUDA evaluator for FP64 spin-projected radial activations, up to 32 sites."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _encode(X, Codes, n, L):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    k = tl.arange(0, 32)
    x = tl.load(X + i[:, None] * L + k[None, :], (i[:, None] < n) & (k[None, :] < L), 0).to(
        tl.int32
    )
    beta = x == 2
    slot = tl.cumsum(((x == 1) | beta).to(tl.int32), axis=1) - 1
    bit = 1 << k
    occ = tl.sum(tl.where(x != 0, bit[None, :], 0), axis=1)
    pair = tl.sum(tl.where(x == 3, bit[None, :], 0), axis=1)
    spin = tl.sum(tl.where(beta, 1 << tl.maximum(slot, 0), 0), axis=1)
    count = tl.sum(beta.to(tl.int32), axis=1)
    tl.store(Codes + i, occ, i < n)
    tl.store(Codes + i + n, pair, i < n)
    tl.store(Codes + i + 2 * n, spin, i < n)
    tl.store(Codes + i + 3 * n, count, i < n)


@triton.jit
def _activation(
    Codes,
    Centers,
    Template,
    Project,
    Scale,
    Out,
    rows,
    units,
    pitch,
):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    a = tl.load(Codes + i, i < rows, 0)
    b = tl.load(Codes + i + rows, i < rows, 0)
    spin = tl.load(Codes + i + 2 * rows, i < rows, 0)
    n = tl.minimum(tl.load(Codes + i + 3 * rows, i < rows, 0), pitch - 1)
    c = tl.load(Centers + j, j < units, 0)
    d = tl.load(Centers + j + units, j < units, 0)
    diff = libdevice.popc(c[None, :] & ~a[:, None]) + libdevice.popc(d[None, :] & ~b[:, None])
    target = tl.load(Template + n[:, None] * units + j[None, :], j[None, :] < units, 0).to(tl.int32)
    exchange = libdevice.popc(spin[:, None] & ~target)
    x = tl.load(Scale + diff) * tl.load(
        Project + n[:, None] * pitch + tl.minimum(exchange, pitch - 1)
    )
    tl.store(
        Out + i[:, None].to(tl.int64) * units + j[None, :],
        x,
        (i[:, None] < rows) & (j[None, :] < units),
    )


def encode(x):
    n, L = x.shape
    result = torch.empty((4, n), device=x.device, dtype=torch.int32)
    _encode[(triton.cdiv(n, 32),)](x.contiguous(), result, n, L)
    return result


def evaluate(x, packed, template, project, scale):
    n = x.shape[0]
    width = packed.shape[1]
    result = project.new_empty(n, width)
    _activation[(triton.cdiv(n, 32), triton.cdiv(width, 64))](
        encode(x), packed, template, project, scale, result, n, width, project.shape[1]
    )
    return result
