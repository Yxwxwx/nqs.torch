"""Draw one binary token per row from supplied FP64 uniforms on the current stream."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _draw(logs, uniform, token, logp, n, s0, s1, step, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    a = tl.load(logs + i.to(tl.int64) * s0, valid, 0.0)
    b = tl.load(logs + i.to(tl.int64) * s0 + s1, valid, 0.0)
    u = tl.load(uniform + i, valid, 0.0)
    rare = u < libdevice.exp(tl.minimum(a, b))
    one = (a < b) ^ rare
    tl.store(token + i.to(tl.int64) * step, one.to(tl.int64), valid)
    prev = tl.load(logp + i, valid, 0.0)
    tl.store(logp + i, prev + tl.where(one, b, a), valid)


def draw_binary(logs, uniform, token, logp):
    """Accept strided or broadcast logits and a column view into the output batch."""
    _draw[(triton.cdiv(len(token), 128),)](
        logs, uniform, token, logp, len(token), *logs.stride(), token.stride(0), BLOCK=128
    )
