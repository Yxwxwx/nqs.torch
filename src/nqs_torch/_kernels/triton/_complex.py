"""Load and store FP64 coefficients and interleaved complex128 parts."""

import triton
import triton.language as tl


@triton.jit
def load_parts(ptr, index, mask, COMPLEX: tl.constexpr, other=0.0):
    if COMPLEX:
        real = tl.load(ptr + 2 * index, mask, other)
        imag = tl.load(ptr + 2 * index + 1, mask, 0.0)
    else:
        real = tl.load(ptr + index, mask, other)
        imag = tl.full((), 0.0, tl.float64)
    return real, imag


@triton.jit
def store_parts(ptr, index, real, imag, mask, COMPLEX: tl.constexpr):
    if COMPLEX:
        tl.store(ptr + 2 * index, real, mask)
        tl.store(ptr + 2 * index + 1, imag, mask)
    else:
        tl.store(ptr + index, real, mask)
