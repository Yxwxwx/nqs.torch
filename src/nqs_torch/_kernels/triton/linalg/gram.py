"""Mix independent state Grams directly in row-major sample and state order."""

import triton
import triton.language as tl


@triton.jit
def _mix(grams, outer, out, n, k: tl.constexpr, scale: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * block + tl.arange(0, block)
    valid = col < n * k
    g = grams + (row // k) * n + col // k
    w = outer + (row % k) * k + col % k
    value = tl.full((block,), 0.0, tl.float64)
    for h in tl.static_range(k):
        value += tl.load(g + h * n * n, valid, 0.0) * tl.load(w + h * k * k)
    tl.store(out + row * (n * k) + col, value * tl.full((), scale, tl.float64), valid)


def mix_gram(grams, outer, scale):
    k, n, _ = grams.shape
    matrix = grams.new_empty((n * k, n * k))
    _mix[(triton.cdiv(n * k, 256), n * k)](grams, outer.contiguous(), matrix, n, k, scale, 256)
    return matrix
