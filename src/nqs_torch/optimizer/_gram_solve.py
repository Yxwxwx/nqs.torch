"""Checked dense, repeated-row and coupled-column MinSR factorizations."""

from math import ceil, log, sqrt

import torch

from .._backend import nvidia_arch
from .._dispatch import (
    cholesky_panel_width,
    native_panel_width,
    use_column_gram,
    use_gram_reductions,
    use_gram_refinement,
    use_panel_cholesky,
)
from .._precision.failure import before_collective, optional_collective
from ..linalg import _symmetric_gram as symmetric_gram
from ._column_cg import solve_columns
from .solver import (
    _solve_factor,
    positive_definite,
    relative_norm,
)


def _factor_workspace(matrix):
    """Reuse a private column-major Gram buffer for the Cholesky factor."""
    info = matrix.new_empty(matrix.shape[:-2], dtype=torch.int32)
    torch.linalg.cholesky_ex(matrix, out=(matrix, info))
    return not (info.any() if info.ndim else info)


def panel_operator(parallel, gram, rhs):
    """Agree on one factorization when workers have different optional wheels."""
    if not rhs.is_cuda or not native_panel_width(len(gram)):
        return None

    def resolve():
        if not use_panel_cholesky(gram, rhs):
            return None
        from .._native import native_operator

        return native_operator(gram.device, "cholesky_panel_")

    return optional_collective(resolve, parallel, gram.device)[0]


def _factor_private(work, rhs, width, diagonal):
    """Factor a private column-major Gram, borrowing one square buffer for updates."""
    n = len(work)
    if diagonal is not None:
        if tile := native_panel_width(n):
            width = tile
        else:
            diagonal = None
    if not width or work.stride(0) != 1 or not use_panel_cholesky(work, rhs):
        return _factor_workspace(work)
    from .._kernels.triton.linalg.products import lower_product_

    status = work.new_empty((n + width - 1) // width, dtype=torch.int32)
    # Shorten the first panel so every trailing update has a multiple of 32 rows.
    trim = -n % 32
    lo = 0
    for step in range(len(status)):
        hi = min(n, (step + 1) * width - trim)
        block = work[lo:, lo:hi]
        diag = block[: hi - lo]
        full = diagonal is not None and hi - lo == width
        if diagonal is None:
            torch.linalg.cholesky_ex(diag, out=(diag, status[step]))
        else:
            diagonal(block if full else diag, status[step])
        if hi < n:
            panel = block[hi - lo :]
            if not full:
                torch.linalg.solve_triangular(diag, panel.T, upper=False, out=panel.T)
            if not lower_product_(work[hi:, hi:], panel, 8 * n * n, subtract=True):
                return False
        lo = hi
    return not status.any()


def _solve_workspace(matrix, rhs, width=None, diagonal=None):
    # Both reduced systems are checked against the original equation by the caller.
    if width is None:
        width = cholesky_panel_width(len(rhs))
    return _solve_factor(matrix, rhs) if _factor_private(matrix, rhs, width, diagonal) else None


def _refine(factor, rhs, apply, limit, max_steps):
    """Use a disposable FP32 factor for corrections to the original FP64 equation."""
    if not _factor_workspace(factor):
        return None
    x = torch.zeros_like(rhs)
    error, previous = rhs, 1.0
    for step in range(1, min(max_steps, 8) + 1):
        # Normalize each correction before casting, including very small forces.
        peak = error.abs().amax()
        scale = torch.where(peak == 0, 1, peak)
        b = (error / scale).float().reshape(-1, 1)
        y = torch.linalg.solve_triangular(factor, b, upper=False)
        delta = torch.linalg.solve_triangular(factor.T, y, upper=True)
        x.add_(delta.reshape_as(x).double() * scale)
        error = rhs - apply(x)
        residual = float(relative_norm(error, rhs))
        if residual <= limit:
            return x, step
        if not residual < previous:
            break
        previous = residual
    return None


@torch.no_grad()
def refine_gram(gram, rhs, tolerance, max_steps):
    if not use_gram_refinement(rhs):
        return None
    factor = gram.new_empty(gram.shape, dtype=torch.float32).T
    factor.copy_(gram)
    return _refine(factor, rhs, gram.mv, min(2e-13, tolerance * 0.01), max_steps)


def _checked_panel_solve(gram, rhs, width, tolerance, diagonal=None):
    if not use_panel_cholesky(gram, rhs):
        return None
    work = gram.T.clone(memory_format=torch.contiguous_format).T
    result = _solve_workspace(work, rhs, width, diagonal)
    if result is not None and relative_norm(gram @ result - rhs, rhs) <= min(
        1e-11, 0.1 * tolerance
    ):
        return result
    return None


def solve_shifted(gram, rhs, parallel, method, tolerance, max_steps):
    """Solve the same shifted matrix on all ranks, retrying in FP64 together."""
    if method == "refine32":
        result, _ = optional_collective(
            refine_gram, parallel, gram.device, gram, rhs, tolerance, max_steps
        )
        if result is not None:
            return result
    elif rhs.is_cuda:
        width = cholesky_panel_width(len(rhs))
        diagonal = panel_operator(parallel, gram, rhs)
        if width or diagonal is not None:
            result, _ = optional_collective(
                _checked_panel_solve, parallel, gram.device, gram, rhs, width, tolerance, diagonal
            )
            if result is not None:
                return result, 1
    return before_collective(positive_definite, gram, rhs), 1


def _refine_columns(blocks, scale, ridge, target, limit, max_steps):
    k, n, _ = blocks.shape
    # Only the preconditioner needs all coupled blocks. Keep the FP64 action factored.
    factor = blocks.new_zeros((k * n, k * n), dtype=torch.float32).T
    grid = factor.view(k, n, k, n)
    grid.diagonal(dim1=0, dim2=2).copy_(blocks.permute(1, 2, 0)).mul_(scale)
    grid.diagonal(dim1=1, dim2=3).add_(ridge.float()[:, :, None])

    def apply(z):
        products = torch.bmm(blocks, z.unsqueeze(-1)).squeeze(-1)
        return products.mul_(scale).addmm_(ridge, z)

    result = _refine(factor, target.T.contiguous(), apply, limit, max_steps)
    return None if result is None else (result[0].T, result[1])


@torch.no_grad()
def solve_repeated_gram(gram, rhs, shift, tolerance):
    """Eliminate identical Gram rows without averaging away their distinct RHS components."""
    diag, order = gram.diagonal().sort(stable=True)
    _, group, counts = torch.unique_consecutive(diag, return_counts=True, return_inverse=True)
    if 10 * len(counts) > 9 * len(gram):
        return None

    # For a Gram matrix, equality of both norms and the inner product implies identical rows.
    anchor = order[(counts.cumsum(0) - counts)[group]]
    match = (gram[order, anchor] == diag) & (gram[anchor, order] == diag)
    key, permutation = torch.where(match, anchor, order).sort(stable=True)
    reps, group, counts = torch.unique_consecutive(key, return_counts=True, return_inverse=True)
    if 10 * len(reps) > 9 * len(gram):
        return None

    order = order[permutation]
    values = rhs[order]
    mean = torch.segment_reduce(values, "mean", lengths=counts, unsafe=True)
    if gram.is_contiguous() and len(gram) <= 8192 and use_gram_reductions(gram.device):
        from .._kernels.triton.linalg.gram import principal_submatrix

        reduced = principal_submatrix(gram, reps)
    else:
        reduced = gram[reps, reps[:, None]].T
    reduced.diagonal().add_(shift / counts.to(gram.dtype))
    total = _solve_workspace(reduced, mean)
    if total is None:
        return None
    result = torch.empty_like(rhs)
    result[order] = (values - mean[group]) / shift + (total / counts)[group]
    residual = relative_norm(gram @ result + shift * result - rhs, rhs)
    return result if residual <= min(1e-10, tolerance * 0.1) else None


def _blocked_potri(factor):
    """Invert a private FP64 Cholesky factor by merging pairs of diagonal blocks."""
    from .._kernels.triton.linalg.products import adjoint_product_

    n = len(factor)

    def diagonal(matrix, d):
        groups = n // d
        return matrix.view(groups, d, groups, d).diagonal(dim1=0, dim2=2).movedim(-1, 0)

    def product(left, right):
        # The final merge can borrow two n-by-n buffers from the larger coupled solve.
        if len(left) == 1:
            out = left.new_empty(left.shape)
            if adjoint_product_(out[0], left[0].T, right[0], 2 * factor.nbytes):
                return out
        return left @ right

    d = n // 32
    blocks = diagonal(factor, d)
    eye = torch.eye(d, device=factor.device, dtype=factor.dtype)
    inv = torch.linalg.solve_triangular(blocks.contiguous(), eye, upper=False)
    factor.tril_()
    blocks.copy_(inv)
    result = torch.empty_like(factor)
    diagonal(result, d).copy_(inv.mT @ inv)
    while d < n:
        # For L = [[A, 0], [B, C]], set Z = B A^-1 and D = (C C.T)^-1.
        # The inverse of L L.T has off-diagonal -D Z and leading update Z.T D Z.
        w = diagonal(factor, 2 * d)
        v = diagonal(result, 2 * d)
        z = product(w[:, d:, :d], w[:, :d, :d])
        off = product(v[:, d:, d:], z).neg_()
        if 2 * d < n:
            w[:, d:, :d].copy_(-(w[:, d:, d:] @ z))
            v[:, :d, :d].baddbmm_(z.mT, off, alpha=-1)
        else:
            v[:, :d, :d].sub_(product(z.mT, off))
        v[:, d:, :d].copy_(off)
        v[:, :d, d:].copy_(off.mT)
        d *= 2
    factor.copy_(result)
    return 0


def pivot_operator(blocks):
    """Resolve the optional inverse before agreeing on a common solve across ranks."""
    if blocks.shape[-1] < 1024 or nvidia_arch(blocks.device) != (8, 9):
        return None
    n = blocks.shape[-1]
    if n % 32 == 0 and use_column_gram(blocks, n, len(blocks)):
        return _blocked_potri
    from .._native import native_operator

    return native_operator(blocks.device, "potri_lower_")


def _inverse_pivot(factor, potri):
    n = len(factor)
    if potri is not None:
        info = potri(factor) if factor.stride() == (1, n) else None
        if info is None or info != 0:
            return None
        lower = factor.tril()
        return lower.add_(lower.tril(-1).T)
    inverse = torch.linalg.solve_triangular(
        factor, torch.eye(n, device=factor.device, dtype=factor.dtype), upper=False
    )
    return symmetric_gram(inverse.T)


def _eliminate_column(blocks, scale, ridge, target, potri, diagonal):
    k, n, _ = blocks.shape
    factor = blocks.new_empty(n, n).T
    torch.mul(blocks[0], scale, out=factor)
    factor.diagonal().add_(ridge[0, 0])
    if not _factor_private(factor, target[:, 0], 0, diagonal):
        return None
    pivot = _inverse_pivot(factor, potri)
    del factor
    if pivot is None:
        return None
    a = ridge[1:, 0]
    schur = -torch.outer(a, a)[:, None, :, None] * pivot[None, :, None, :]
    schur = schur.permute(2, 3, 0, 1)
    schur.diagonal(dim1=0, dim2=2).add_(blocks[1:].permute(1, 2, 0), alpha=scale)
    schur.diagonal(dim1=1, dim2=3).add_(ridge[1:, 1:, None])
    b = target[:, 1:] - (pivot @ target[:, 0])[:, None] * a
    solution = _solve_workspace(schur.view((k - 1) * n, -1), b.T.flatten(), diagonal=diagonal)
    if solution is None:
        return None
    del schur
    tail = solution.view(k - 1, n).T
    head = pivot @ (target[:, 0] - tail @ a)
    return torch.cat((head[:, None], tail), dim=1), 1


def _correct_columns(blocks, scale, ridge, target, max_steps):
    """Chebyshev semi-iteration with the exact diagonal blocks as preconditioner."""
    diagonal = ridge.diagonal().clone()
    coupling = ridge.fill_diagonal_(0)
    # Each positive diagonal block dominates its scalar shift times the identity.
    inv = diagonal.rsqrt()
    rho = float((coupling.abs() * inv[:, None] * inv).sum(1).amax())
    if not rho <= 0.2:
        return None
    rate = rho / (1 + sqrt(1 - rho**2))
    steps = ceil(log(1e-15) / log(max(rate, 1e-30)))
    if steps > max_steps:
        return None
    f = blocks.new_empty(blocks.shape).mT
    torch.mul(blocks, scale, out=f)
    f.diagonal(dim1=1, dim2=2).add_(diagonal[:, None])
    if not _factor_workspace(f):
        return None

    def solve(b):
        y = torch.linalg.solve_triangular(f, b.T.unsqueeze(-1), upper=False)
        return torch.linalg.solve_triangular(f.mT, y, upper=True).squeeze(-1).T

    prev = x = solve(target)
    omega = 1.0
    for i in range(1, steps):
        omega = 1 / (1 - rho**2 * omega * (0.5 if i == 1 else 0.25))
        prev, x = x, torch.lerp(prev, solve(target - x @ coupling), omega)
    return x, steps


@torch.no_grad()
def solve_column_gram(
    gram, rhs, shift, tolerance, potri=None, diagonal=None, *, max_steps=0, refine=False, cg=None
):
    """Solve in independent columns and verify the original regularized system."""
    blocks, w, scale = gram.blocks, gram.mixing, gram.scale
    k, n, _ = blocks.shape
    # With Z = X W.T the transformed ridge couples columns only by scalar multiples of I.
    u, info = torch.linalg.inv_ex(w)
    if not ((info == 0) & (w.norm() * u.norm() <= 8 * k)):
        return None
    ridge = (u.T @ u) * shift
    target = rhs.view(n, k) @ u
    limit = min(1e-10, 0.1 * tolerance)
    if refine:
        if not use_gram_refinement(rhs):
            return None
        # Check both coordinate systems tightly before lifting into adaptive moments.
        limit = min(2e-14, 0.01 * tolerance)
        result = _refine_columns(blocks, scale, ridge, target, limit, max_steps)
    elif cg is not None:
        limit = min(limit, 1e-12)
        result = solve_columns(cg, blocks, scale, ridge, target, max_steps)
    elif max_steps:
        result = _correct_columns(blocks, scale, ridge, target, max_steps)
    else:
        result = _eliminate_column(blocks, scale, ridge, target, potri, diagonal)
    if result is None:
        return None
    z, steps = result
    x = (z @ u.T).flatten()

    def apply(vector):
        z = vector.view(n, k) @ w.T
        y = torch.bmm(blocks, z.T.unsqueeze(-1)).squeeze(-1).T
        return (y @ w).flatten().mul_(scale)

    error = apply(x).add_(x, alpha=shift).sub_(rhs)
    if not (relative_norm(error, rhs) <= limit):
        return None
    return gram.diagonal().amax(), x, error.dot(apply(error)), steps
