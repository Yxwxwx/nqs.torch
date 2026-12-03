"""Gather occupied rows and combine real determinant factors on the GPU."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _add_gather(
    projected,
    base,
    occupied,
    slater,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    batch = (program // TILES).to(tl.int64)
    out = program % TILES * BLOCK + tl.arange(0, BLOCK)
    valid = out < D * N * N
    row = tl.load(occupied + batch * N + out // N % N, valid, 0)
    address = (out // (N * N) * M + row) * N + out % N
    valid_row = valid & (row < M)
    value = tl.load(projected + batch * (D * M * N) + address, valid_row, float("nan")).to(
        slater.dtype.element_ty
    )
    value += tl.load(base + address, valid_row, 0)
    tl.store(slater + batch * (D * N * N) + out, value, valid)


def add_gather(projected, orbitals, occupied):
    """Read contiguous [B,D,M,N] projections and write [B,D,N,N] Slaters."""
    batch, determinants, modes, electrons = projected.shape
    slater = orbitals.new_empty((batch, determinants, electrons, electrons))
    tiles = triton.cdiv(determinants * electrons**2, 256)
    with torch.cuda.device(projected.device):
        _add_gather[(batch * tiles,)](
            projected, orbitals, occupied, slater, determinants, modes, electrons, tiles, 256
        )
    return slater


@triton.jit
def _signed_logsum(
    signs,
    logs,
    output,
    batch,
    S0: tl.constexpr,
    S1: tl.constexpr,
    L0: tl.constexpr,
    L1: tl.constexpr,
    TERMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = row < batch
    a = tl.load(logs + row * L0, active, -float("inf"))
    sa = tl.load(signs + row * S0, active, 0)
    if TERMS == 2:
        b = tl.load(logs + row * L0 + L1, active, -float("inf"))
        sb = tl.load(signs + row * S0 + S1, active, 0)
        peak = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
    else:
        peak = a
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    total = sa * libdevice.exp(a - peak)
    if TERMS == 2:
        total += sb * libdevice.exp(b - peak)
    tl.store(output + 2 * row, peak + libdevice.log(tl.abs(total)), active)
    tl.store(
        output + 2 * row + 1,
        tl.where(total < 0, tl.full((), 3.141592653589793, tl.float64), 0.0),
        active,
    )


def signed_logsum(signs, logabs):
    """Return [(log magnitude, phase)] for one or two signed Slater terms per row."""
    output = logabs.new_empty((len(logabs), 2))
    if len(logabs):
        with torch.cuda.device(logabs.device):
            _signed_logsum[(triton.cdiv(len(logabs), 128),)](
                signs,
                logabs,
                output,
                len(logabs),
                *signs.stride(),
                *logabs.stride(),
                logabs.shape[1],
                128,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return torch.view_as_complex(output)
