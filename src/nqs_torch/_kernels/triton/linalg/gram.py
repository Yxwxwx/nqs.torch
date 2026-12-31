"""Combine symmetric factor products and mix independent state Grams."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mirror_lower(a, n, B: tl.constexpr):
    row, col = tl.program_id(0), tl.program_id(1)
    if row < col:
        return
    i = row * B + tl.arange(0, B)
    j = col * B + tl.arange(0, B)
    valid = (i[:, None] < n) & (j[None, :] < i[:, None])
    tile = tl.load(a + i[:, None] * n + j[None, :], valid, 0.0)
    tl.store(a + j[:, None] * n + i[None, :], tl.trans(tile), tl.trans(valid))


def mirror_lower_(matrix):
    """Fill the strict upper triangle in place without a second square buffer."""
    with torch.cuda.device(matrix.device):
        _mirror_lower[(triton.cdiv(len(matrix), 32),) * 2](matrix, len(matrix), 32)


@triton.jit(do_not_specialize=["n"])
def _center(g, proj, mean, root_w, n, C: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(1)
    j = tl.program_id(0) * B + tl.arange(0, B)
    row, col = i // C, j // C
    # For complex derivatives the two components are interleaved by sample.
    ab, ba = (i % C) * C + j % C, (j % C) * C + i % C
    valid = j < n * C
    entry = g + i * n * C + j
    value = tl.load(entry, valid, 0.0)
    left = tl.load(proj + ab * n + row)
    right = tl.load(proj + ba * n + col, valid, 0.0)
    value = value - left - right + tl.load(mean + ab)
    value *= tl.load(root_w + row)
    value *= tl.load(root_w + col, valid, 0.0)
    tl.store(entry, value, valid)


def center_gram_(gram, projection, mean, root_w):
    """Preserve the reduction and rounding order of both centering projections."""
    c, _, n = projection.shape
    with torch.cuda.device(gram.device):
        _center[(triton.cdiv(n * c, 256), n * c)](
            gram,
            projection.contiguous(),
            mean.contiguous(),
            root_w.contiguous(),
            n,
            c,
            256,
            enable_fp_fusion=False,
        )


@triton.jit(do_not_specialize=["m"])
def _principal(a, rows, out, n, m, B: tl.constexpr):
    i = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.program_id(0) * B + tl.arange(0, B)
    left = tl.load(rows + i, i < m, 0).to(tl.int32)
    right = tl.load(rows + j, j < m, 0).to(tl.int32)
    tile = tl.load(a + left[:, None] * n + right[None, :])
    valid = (j[:, None] < m) & (i[None, :] < m)
    tl.store(out + j[:, None] * m + i[None, :], tl.trans(tile), valid)


def principal_submatrix(gram, rows):
    """Gather both axes straight into column-major storage without expanded indices."""
    n, m = len(gram), len(rows)
    out = gram.new_empty((m, m))
    with torch.cuda.device(gram.device):
        _principal[(triton.cdiv(m, 32),) * 2](gram, rows, out, n, m, 32)
    return out.T


@triton.jit(do_not_specialize=["n"])
def _add_product(out, aa, dd, diag, n, bias: tl.constexpr, B: tl.constexpr):
    if tl.program_id(1) < tl.program_id(0):
        return
    i = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.program_id(0) * B + tl.arange(0, B)
    row = tl.maximum(i[:, None], j[None, :])
    col = tl.minimum(i[:, None], j[None, :])
    valid = row < n
    d = tl.load(dd + row * n + col, valid, 0.0)
    a = tl.full((B, B), bias, tl.float64)
    if diag is not None:
        # The second SYRK overwrote only the diagonal of the first triangle.
        a += tl.where(
            row == col,
            tl.load(diag + i, i < n, 0.0)[:, None],
            tl.load(dd + col * n + row, valid, 0.0),
        )
    elif aa is not None:
        a += tl.load(aa + row * n + col, valid, 0.0)
    dst = out + i[:, None] * n + j[None, :]
    tl.store(dst, tl.fma(a, d, tl.load(dst, valid, 0.0)), valid)
    if tl.program_id(1) != tl.program_id(0):
        dst = out + j[None, :] * n + i[:, None]
        tl.store(dst, tl.fma(a, d, tl.load(dst, valid, 0.0)), valid)


def add_factor_gram(syrk, gram, inputs, delta, bias, *, upper=None, panel_bytes=0):
    """Add (A A^T + bias) * (D D^T) from two lower or two opposite triangles."""
    n = len(gram)
    if (
        not n
        or gram.shape != (n, n)
        or not gram.is_contiguous()
        or gram.requires_grad
        or gram.is_neg()
        or gram.dtype != torch.float64
    ):
        return False
    if inputs is not None and inputs.shape[1] == 0:
        inputs = None
    limit = 1024 if panel_bytes else min(n // 2, 1024)
    for rows in (inputs, delta):
        if rows is not None and (
            rows.ndim != 2
            or len(rows) != n
            or not 0 < rows.shape[1] <= limit
            or rows.stride(1) != 1
            or not rows.shape[1] <= rows.stride(0) < 2**31
            or rows.dtype != gram.dtype
            or rows.device != gram.device
            or rows.requires_grad
            or rows.is_neg()
        ):
            return False
    if n < 1536 and all(rows is None or rows.shape[1] < 256 for rows in (inputs, delta)):
        return False

    def lower(out, rows):
        if panel_bytes:
            from .products import lower_product_

            if lower_product_(out, rows, panel_bytes):
                return
        syrk(out, rows)

    dd = torch.empty_like(gram)
    aa = diag = None
    if inputs is not None:
        if upper is not None:
            upper(dd, inputs)
            diag = dd.diagonal().clone()
        else:
            aa = torch.empty_like(gram)
            lower(aa, inputs)
    lower(dd, delta)
    with torch.cuda.device(gram.device):
        _add_product[(triton.cdiv(n, 32),) * 2](gram, aa, dd, diag, n, bias, 32)
    return True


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
    with torch.cuda.device(grams.device):
        _mix[(triton.cdiv(n * k, 256), n * k)](grams, outer.contiguous(), matrix, n, k, scale, 256)
    return matrix


@triton.jit
def _gram_times_q(g, q, out, n, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(2) * n + tl.program_id(1)
    tile = tl.program_id(0)
    j = tile * B + tl.arange(0, B)
    x = tl.load(g + row * n + j)
    for a in tl.static_range(K):
        y = tl.load(q + j * K + a)
        tl.store(out + (row * (n // B) + tile) * K + a, tl.sum(x * y, axis=0))


@triton.jit
def _subtract_symmetric(g, q, r, n, K: tl.constexpr, B: tl.constexpr):
    if tl.program_id(1) < tl.program_id(0):
        return
    i = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.program_id(0) * B + tl.arange(0, B)
    h = tl.program_id(2)
    ptr = g + (h * n + i[:, None]) * n + j[None, :]
    tile = tl.load(ptr)
    for a in tl.static_range(K):
        x = tl.load(q + i * K + a)
        y = tl.load(r + (h * n + j) * K + a)
        z = tl.load(r + (h * n + i) * K + a)
        w = tl.load(q + j * K + a)
        tile = tl.fma(-x[:, None], y[None, :], tile)
        tile = tl.fma(-z[:, None], w[None, :], tile)
    if tl.program_id(1) == tl.program_id(0):
        tile = tl.where(i[:, None] >= j[None, :], tile, tl.trans(tile))
    else:
        tl.store(g + (h * n + j[:, None]) * n + i[None, :], tl.trans(tile))
    tl.store(ptr, tile)


def project_blocks_(grams, q):
    """Compute P G P = G - Q Rᵀ - R Qᵀ for symmetric G and P = I - Q Qᵀ."""
    k, n, _ = grams.shape
    q = q.contiguous()
    with torch.cuda.device(grams.device):
        parts = grams.new_empty(k, n, n // 512, k)
        _gram_times_q[(n // 512, n, k)](grams, q, parts, n, k, 512)
        # R = (I - Q Qᵀ / 2) G Q. Combine all heads in two small products.
        r = parts.sum(2).mT.reshape(k * k, n)
        r.addmm_(r @ q, q.T, alpha=-0.5)
        r = r.view(k, k, n).mT.contiguous()
        _subtract_symmetric[(n // 64, n // 64, k)](grams, q, r, n, k, 64)
