"""FP64 spatial embeddings and SiLU inference."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["batch"])
def _site_adjoint(x, delta, out, batch, S: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    row = i // D
    empty = tl.full((128,), 0.0, tl.float64)
    single = empty
    double = empty
    for j in tl.static_range(S):
        k = row * S + j
        value = tl.load(delta + k * D + i % D, row < batch, 0.0)
        charge = tl.load(x + k, row < batch, -1)
        empty += tl.where(charge == 0, value, 0.0)
        single += tl.where(charge == 1, value, 0.0)
        double += tl.where(charge == 2, value, 0.0)
    dest = out + i + 2 * row * D
    tl.store(dest, empty, row < batch)
    tl.store(dest + D, single, row < batch)
    tl.store(dest + 2 * D, double, row < batch)


def site_adjoint(x, delta):
    """Sum repeated embedding indices in site order, with one writer per coordinate."""
    rows, sites, width = delta.shape
    table = delta.new_empty((rows, 3, width))
    with torch.cuda.device(x.device):
        _site_adjoint[(triton.cdiv(rows * width, 128),)](x, delta, table, rows, sites, width)
    return table


@triton.jit(do_not_specialize=["n"])
def _bias_silu(X, B, n, WIDTH: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(X + i, i < n, 0.0) + tl.load(B + i % WIDTH)
    y = libdevice.div_rn(x, 1.0 + libdevice.exp(-x))
    tl.store(X + i, y, i < n)


def bias_silu_(values, bias):
    with torch.cuda.device(values.device):
        _bias_silu[(triton.cdiv(values.numel(), 128),)](values, bias, values.numel(), len(bias))
    return values


@triton.jit
def _site_table(E, W, T, S: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    # Read each vector once for the three possible occupations.
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    empty = tl.full((128,), 0.0, tl.float64)
    single = empty
    double = empty
    for j in tl.static_range(D):
        value = tl.load(W + i * D + j, i < S * H, 0.0)
        empty = tl.fma(value, tl.load(E + j), empty)
        single = tl.fma(value, tl.load(E + D + j), single)
        double = tl.fma(value, tl.load(E + 2 * D + j), double)
    slot = T + (i % S) * (3 * H) + i // S
    tl.store(slot, empty, i < S * H)
    tl.store(slot + H, single, i < S * H)
    tl.store(slot + 2 * H, double, i < S * H)


@triton.jit
def _prefix_table(T, P, N: tl.constexpr, WIDTH: tl.constexpr, LENGTH: tl.constexpr):
    # Only prefixes preserve the per-site addition order through cancellation.
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    code = i // WIDTH
    acc = tl.full((128,), 0.0, tl.float64)
    for site in tl.static_range(LENGTH):
        acc += tl.load(T + (site * 3 + code % 3) * WIDTH + i % WIDTH)
        code = code // 3
    tl.store(P + i, acc, i < N * WIDTH)


@triton.jit(do_not_specialize=["rows"])
def _site_silu(X, T, B, Y, P, rows, SITES: tl.constexpr, WIDTH: tl.constexpr, LENGTH: tl.constexpr):
    i = tl.program_id(0) * 4 + tl.arange(0, 4)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.full((4, 32), 0.0, tl.float64)
    if LENGTH:
        key = tl.full((4,), 0, tl.int32)
        active = i < rows
        place = 1
        for site in tl.static_range(LENGTH):
            c = tl.load(X + i * SITES + site, i < rows, 0).to(tl.int32)
            active &= (c >= 0) & (c < 3)
            key += c * place
            place *= 3
        acc = tl.load(P + key[:, None] * WIDTH + j[None, :], active[:, None], float("nan"))
    for site in tl.static_range(LENGTH, SITES):
        c = tl.load(X + i * SITES + site, i < rows, 0).to(tl.int32)
        acc += tl.load(
            T + (site * 3 + c[:, None]) * WIDTH + j[None, :],
            ((c >= 0) & (c < 3))[:, None],
            float("nan"),
        )
    v = acc + tl.load(B + j)[None, :]
    out = libdevice.div_rn(v, 1.0 + libdevice.exp(-v))
    tl.store(Y + i[:, None] * WIDTH + j[None, :], out, i[:, None] < rows)


def site_silu(x, embedding, weight, bias, prefix=0):
    """Distribute the first linear map over sites before reading their occupancies."""
    rows, sites = x.shape
    width = len(bias)
    with torch.cuda.device(x.device):
        table = weight.new_empty((sites, 3, width))
        _site_table[(triton.cdiv(sites * width, 128),)](
            embedding, weight, table, sites, width, embedding.shape[1]
        )
        initial = None
        if prefix:
            initial = weight.new_empty((3**prefix, width))
            _prefix_table[(triton.cdiv(initial.numel(), 128),)](
                table, initial, len(initial), width, prefix
            )
        result = weight.new_empty((rows, width))
        _site_silu[(triton.cdiv(rows, 4), width // 32)](
            x, table, bias, result, initial, rows, sites, width, prefix
        )
    return result
