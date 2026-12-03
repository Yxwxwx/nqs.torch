"""Gather occupied rows while adding their base orbitals on the GPU."""

import torch
import triton
import triton.language as tl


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
