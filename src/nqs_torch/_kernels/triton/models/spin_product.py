"""Gather spin orbitals for LU and combine weighted determinant terms."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _spin_product(
    A,
    S,
    F,
    Out,
    sa,
    so,
    si,
    sj,
    sb,
    sn,
    st,
    ss,
    sf,
    D: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0)
    batch = (group // (D * R)).to(tl.int64)
    term = group % R
    orbital = (group // R) % D
    idx = tl.arange(0, BLOCK)
    row, col = idx // N, idx % N
    mask = idx < N * N
    spin = tl.load(S + batch * sb + row * sn, mask, 0).to(tl.int32)
    weight = tl.load(F + term * st + spin * ss + col * sf, mask, 0.0)
    value = tl.load(A + batch * sa + orbital * so + row * si + col * sj, mask, 0.0)
    tl.store(Out + group.to(tl.int64) * (N * N) + idx, weight * value, mask)


def spin_product(orbitals, spins, group):
    b, d, n, _ = orbitals.shape
    r = len(group)
    target = orbitals.new_empty((b, d * r, n, n))
    with torch.cuda.device(orbitals.device):
        _spin_product[(b * d * r,)](
            orbitals,
            spins,
            group,
            target,
            *orbitals.stride(),
            *spins.stride(),
            *group.stride(),
            d,
            r,
            n,
            triton.next_power_of_2(n * n),
            num_warps=2 if n * n > 128 else 1,
        )
    return target


@triton.jit(do_not_specialize=["n"])
def _weighted_sum(
    Signs,
    Logs,
    W,
    Phase,
    Scale,
    Out,
    n,
    sw: tl.constexpr,
    sp: tl.constexpr,
    ss: tl.constexpr,
    TERMS: tl.constexpr,
    WIDTH: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, T)
    offset = i[:, None] * WIDTH + j[None, :]
    valid = (i[:, None] < n) & (j[None, :] < WIDTH)
    w = tl.load(W + (j % TERMS) * sw)
    sign = tl.load(Signs + offset, valid, 0.0)
    logs = tl.load(Logs + offset, valid, -float("inf"))
    a = logs + libdevice.log(tl.abs(w))[None, :]
    peak = tl.max(a, axis=1)
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    weighted = tl.where(w > 0, 1, tl.where(w < 0, -1, 0))
    value = tl.sum(sign * weighted[None, :] * libdevice.exp(a - peak[:, None]), axis=1)
    if Phase is not None:
        value *= tl.load(Phase + i * sp, i < n, 1)
    logabs = peak + libdevice.log(tl.abs(value))
    if Scale is None:
        tl.store(Out + 2 * i, logabs, i < n)
        tl.store(
            Out + 2 * i + 1,
            tl.where(value < 0, tl.full((), 3.141592653589793, tl.float64), 0.0),
            i < n,
        )
    else:
        s = tl.load(Scale + i * ss, i < n, 0.0)
        t = tl.where(value > 0, 1, tl.where(value < 0, -1, 0))
        tl.store(Out + i, t * libdevice.exp(logabs - s), i < n)


def weighted_sum(signs, logs, weights, phase, scale):
    """Evaluate one real FP64 tile, preserving the contiguous PyTorch sum tree."""
    n, width = logs.shape
    # Exactly one term per lane. Vectorizing adjacent columns changes cancellation at nodes.
    tile = triton.next_power_of_2(width)
    bs = 128 // tile
    out = logs.new_empty((n, 2) if scale is None else (n,))
    with torch.cuda.device(logs.device):
        _weighted_sum[(triton.cdiv(n, bs),)](
            signs,
            logs,
            weights,
            phase,
            scale,
            out,
            n,
            weights.stride(0),
            phase.stride(0) if phase is not None else 0,
            scale.stride(0) if scale is not None and scale.ndim else 0,
            len(weights),
            width,
            tile,
            bs,
            num_warps=4,
        )
    return torch.view_as_complex(out) if scale is None else out
