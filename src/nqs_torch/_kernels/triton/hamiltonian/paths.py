"""Evaluate all signed paths or just the selected heat-bath paths in one launch."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _evaluate(
    centers,
    masks,
    coeffs,
    slots,
    keys,
    values,
    size,
    width,
    paths,
    PER_ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < size
    code = tl.load(centers + i // width, valid, 0)
    slot = i % width
    if slots is not None:
        slot = tl.load(slots + (i if PER_ROW else slot), valid, 0).to(tl.int32)
    mask = tl.load(masks + slot, valid, 0).to(code.dtype)
    pattern = tl.load(masks + paths + slot, valid, 0).to(code.dtype)
    flip = tl.load(masks + 2 * paths + slot, valid, 0).to(code.dtype)
    sign = tl.load(masks + 3 * paths + slot, valid, 0).to(code.dtype)
    value = tl.load(coeffs + slot, valid, 0.0)
    odd = (libdevice.popc(code & sign) & 1) != 0
    tl.store(keys + i, code ^ flip, valid)
    tl.store(
        values + i, tl.where((code & mask) == pattern, tl.where(odd, -value, value), 0.0), valid
    )


def evaluate(centers, masks, coeffs, slots):
    width = len(coeffs) if slots is None else slots.shape[-1]
    keys = centers.new_empty((len(centers), width))
    values = coeffs.new_empty(keys.shape)
    if keys.numel():
        _evaluate[(triton.cdiv(keys.numel(), 256),)](
            centers,
            masks,
            coeffs,
            slots,
            keys,
            values,
            keys.numel(),
            width,
            len(coeffs),
            slots is not None and slots.ndim == 2,
            256,
        )
    return keys, values


@triton.jit
def _reverse_sites(keys, out, n, BITS: tl.constexpr, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(keys + i, i < n, 0)
    word = libdevice.brev(key).to(tl.uint32 if key.dtype == tl.int32 else tl.uint64)
    if BITS == 2:
        # Reverse the site order but preserve the two spin labels within a site.
        mask = tl.full((), 0x55555555 if key.dtype == tl.int32 else 0x5555555555555555, word.dtype)
        word = ((word & mask) << 1) | ((word >> 1) & mask)
    tl.store(out + i, word >> SHIFT, i < n)


def reverse_sites(keys, width, bits):
    """Convert low-site-first words to lexicographic keys and back without decoding."""
    out = keys.new_empty(keys.shape)
    if len(keys):
        _reverse_sites[(triton.cdiv(len(keys), 256),)](
            keys, out, len(keys), bits, keys.element_size() * 8 - width, 256
        )
    return out
