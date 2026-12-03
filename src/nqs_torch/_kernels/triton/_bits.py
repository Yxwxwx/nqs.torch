"""Fermionic parity from a signed storage word on the selected Triton target."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def parity(word, native: tl.constexpr):
    if native:
        return libdevice.popc(word) & 1
    # Triton-MUSA 3.2 lacks popc. Fold to a nibble and select its parity bit.
    if word.dtype == tl.int64:
        wide = word.to(tl.uint64)
        x = (wide ^ (wide >> 32)).to(tl.uint32)
    else:
        x = word.to(tl.uint32)
    x ^= x >> 16
    x ^= x >> 8
    x ^= x >> 4
    return ((0x6996 >> (x & 15)) & 1).to(tl.int32)


@triton.jit
def popcount32(word, native: tl.constexpr):
    if native:
        return libdevice.popc(word)
    x = word.to(tl.uint32)
    x -= (x >> 1) & 0x55555555
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24).to(tl.int32)
