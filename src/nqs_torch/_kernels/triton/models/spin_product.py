"""Expand gathered spin and orbital values directly to the private LU tile."""

import torch
import triton
import triton.language as tl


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
