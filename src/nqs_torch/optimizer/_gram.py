"""Sample-space Gram ownership and solves for realified MinSR systems."""

from dataclasses import dataclass
from itertools import accumulate, pairwise
from math import ceil, log, sqrt

import torch
import torch.distributed as dist

from .._backend import nvidia_arch
from .._dispatch import (
    cholesky_panel_width,
    use_column_gram,
    use_gram_overlap,
    use_gram_reductions,
    use_gram_refinement,
    use_panel_cholesky,
)
from .._precision.failure import NumericalSolverError, before_collective, optional_collective
from ..distributed import SampleParallel
from .solver import (
    _extreme_square,
    _solve_factor,
    conjugate_gradient,
    positive_definite,
    relative_norm,
    relative_residual,
)

_TILE_CANDIDATES = (128, 256, 512, 1024, 2048)
_reduce_scatter = getattr(dist, "reduce_scatter_single", None) or dist.reduce_scatter_tensor


def select_gram_tile(
    max_local,
    total_cols,
    world_size,
    components,
    available_bytes,
    *,
    use_scatter=False,
    max_tile=2048,
):
    """Choose a Gram tile height from measured bandwidth/overlap thresholds within budget."""
    if max_local <= 0:
        return 1
    item = torch.float64.itemsize
    # Each row of the tile spans total_cols * components doubles per component row.
    row_bytes = max(item * total_cols * (components**2), 1)
    if use_scatter:
        # Double-buffered send (world_size * tile) + recv (tile) + scratch (tile + activation).
        per_row = (2 * (world_size + 1) + 1) * row_bytes + item * total_cols
    else:
        per_row = 3 * row_bytes + item * total_cols
    budget_cap = max(available_bytes // max(per_row, 1), 1)
    upper = min(max_local, max_tile, budget_cap)
    if upper <= 128:
        return upper
    # Aim for >= 2 waves per rank for overlap and ~16-48 MiB per NCCL collective.
    target_bytes = 32 << 20
    wave_factor = world_size if use_scatter else 1
    desired = max(128, target_bytes // max(wave_factor * row_bytes, 1))
    if max_local >= 256:
        desired = min(desired, max(128, max_local // 2))
    chosen = 128
    for candidate in _TILE_CANDIDATES:
        if candidate <= upper and candidate <= desired:
            chosen = candidate
    return min(chosen, upper)


def _mirror_cpu_diagonal(tile):
    # CPU BLAS can round the two halves of a diagonal block differently.
    if tile.device.type == "cpu":
        for i in range(1, len(tile)):
            tile[:i, i].copy_(tile[i, :i])
    return tile


def symmetric_gram(matrix, *, block=None, out=None, accumulate=False):
    """Compute symmetric matrix @ matrix.T exploiting lower-triangular symmetry for large GEMMs."""
    m, p = matrix.shape
    if accumulate and out is None:
        raise ValueError("accumulating a Gram needs an output tensor")
    if block is None:
        if m < 1024 or p < 512:
            if accumulate:
                assert out is not None
                return _mirror_cpu_diagonal(out.addmm_(matrix, matrix.T))
            return _mirror_cpu_diagonal(torch.mm(matrix, matrix.T, out=out))
        # Target 6-8 blocks along each axis (~56-58% of full GEMM FLOPs) with >=512 block size.
        block = max(512, min(2048, ((m + 7) // 8 + 63) & ~63))
    if out is None:
        out = matrix.new_empty((m, m))
    for i in range(0, m, block):
        i_end = min(i + block, m)
        row_i = matrix[i:i_end]
        for j in range(0, i + 1, block):
            j_end = min(j + block, m)
            tile = out[i:i_end, j:j_end]
            if accumulate:
                tile.addmm_(row_i, matrix[j:j_end].T)
            else:
                torch.mm(row_i, matrix[j:j_end].T, out=tile)
            if j < i:
                out[j:j_end, i:i_end].copy_(tile.T)
            else:
                _mirror_cpu_diagonal(tile)
    return out


def _factor_workspace(matrix):
    """Reuse a private column-major Gram buffer for the Cholesky factor."""
    info = matrix.new_empty(matrix.shape[:-2], dtype=torch.int32)
    torch.linalg.cholesky_ex(matrix, out=(matrix, info))
    return not (info.any() if info.ndim else info)


def _panel_solve(work, rhs, width):
    """Factor a private column-major matrix, using the third Gram buffer for updates."""
    from .._kernels.triton.linalg.products import lower_product_

    n = len(work)
    status = rhs.new_empty((n + width - 1) // width, dtype=torch.int32)
    # Shorten the first panel so every trailing update has a multiple of 32 rows.
    trim = -n % 32
    lo = 0
    for step in range(len(status)):
        hi = min(n, (step + 1) * width - trim)
        diag = work[lo:hi, lo:hi]
        torch.linalg.cholesky_ex(diag, out=(diag, status[step]))
        if hi < n:
            panel = work[hi:, lo:hi]
            torch.linalg.solve_triangular(diag, panel.T, upper=False, out=panel.T)
            if not lower_product_(work[hi:, hi:], panel, 8 * n * n, subtract=True):
                return None
        lo = hi
    return None if status.any() else _solve_factor(work, rhs)


def _solve_workspace(matrix, rhs):
    width = cholesky_panel_width(len(rhs))
    if width and matrix.stride(0) == 1 and use_panel_cholesky(matrix, rhs):
        # Both reduced systems are checked against the original equation by the caller.
        return _panel_solve(matrix, rhs, width)
    return _solve_factor(matrix, rhs) if _factor_workspace(matrix) else None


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


def _checked_panel_solve(gram, rhs, width, tolerance):
    if not use_panel_cholesky(gram, rhs):
        return None
    work = gram.T.clone(memory_format=torch.contiguous_format).T
    result = _panel_solve(work, rhs, width)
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
    elif rhs.is_cuda and (width := cholesky_panel_width(len(rhs))):
        result, _ = optional_collective(
            _checked_panel_solve, parallel, gram.device, gram, rhs, width, tolerance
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


def _eliminate_column(blocks, scale, ridge, target, potri):
    k, n, _ = blocks.shape
    first = blocks[0] * scale
    first.diagonal().add_(ridge[0, 0])
    factor, info = torch.linalg.cholesky_ex(first)
    del first
    if info != 0:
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
    solution = _solve_workspace(schur.view((k - 1) * n, -1), b.T.flatten())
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
def solve_column_gram(gram, rhs, shift, tolerance, potri=None, *, max_steps=0, refine=False):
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
    elif max_steps:
        result = _correct_columns(blocks, scale, ridge, target, max_steps)
    else:
        result = _eliminate_column(blocks, scale, ridge, target, potri)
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


def _reuse_cg_workspace(matrix, sharded, group):
    if matrix.dtype != torch.float64:
        return False
    if not sharded:
        return matrix.device.type == "cuda"
    return (
        nvidia_arch(matrix.device) in ((7, 0), (8, 9))
        and group is not None
        and dist.get_backend(group) == "nccl"
    )


def _reused_matvec(matrix, counts, parallel, sharded):
    """Reuse one padded all-gather input and its output for a single CG solve."""
    rows = len(matrix)
    width = max(counts) if sharded else rows
    padded = matrix.new_zeros(width)
    local = padded[:rows]
    if not sharded:

        def apply_local(vector):
            with torch.profiler.record_function("vmc::cg_local_matvec"):
                return torch.mv(matrix, vector, out=local)

        return apply_local
    gathered = matrix.new_empty(len(counts) * width)
    sources = [part[:count] for part, count in zip(gathered.split(width), counts, strict=True)]
    ragged = not all(count == width for count in counts)
    result = matrix.new_empty(sum(counts)) if ragged else gathered
    copies = tuple(zip(result.split(counts), sources, strict=True)) if ragged else ()
    group = parallel.group
    assert group is not None
    nccl = dist.get_backend(group) == "nccl"
    outputs = list(gathered.split(width))
    gather_tensor = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor

    def apply(vector):
        with torch.profiler.record_function("vmc::cg_local_matvec"):
            torch.mv(matrix, vector, out=local)
        with torch.profiler.record_function("vmc::cg_gather"):
            if nccl:
                gather_tensor(gathered, padded, group=group)
            else:
                dist.all_gather(outputs, padded, group=group)
            for target, source in copies:
                target.copy_(source)
        return result

    return apply


def _nystrom_preconditioner(matrix, counts, offset, shift, parallel, sharded, *, rank_k=64):
    """Build a strictly SPD randomized Nystrom preconditioner for (K + shift * I)."""
    device, dtype = matrix.device, matrix.dtype
    m_local, m_global = matrix.shape
    k = min(rank_k, m_global // 4)
    if k < 4 or shift <= 0.0:
        return None
    gen = torch.Generator(device=device).manual_seed(12345)
    omega = torch.randn((m_global, k), generator=gen, device=device, dtype=dtype)
    y_local = torch.mm(matrix, omega)
    y_local.sub_(omega[offset : offset + m_local], alpha=shift)
    if sharded:
        y_flat = parallel.gather_vector(
            y_local.contiguous().reshape(-1), tuple(c * k for c in counts)
        )
        y_mat = y_flat.view(m_global, k)
    else:
        y_mat = y_local
    b_mat = omega.T @ y_mat
    b_mat = 0.5 * (b_mat + b_mat.T)
    nu = max(
        float(torch.finfo(dtype).eps) * float(b_mat.diagonal().sum().clamp_min(1.0).item()),
        1e-14,
    )
    b_mat.diagonal().add_(nu)
    chol, info = torch.linalg.cholesky_ex(b_mat)
    if int(info.item()) != 0:
        return None
    c_mat = torch.linalg.solve_triangular(chol, y_mat.T, upper=False).T
    # Fast k x k eigendecomposition avoids slow (M, k) GPU SVD: C^T C = V diag(eig) V^T.
    gram_k = c_mat.T @ c_mat
    gram_k = 0.5 * (gram_k + gram_k.T)
    eig, v_mat = torch.linalg.eigh(gram_k)
    keep = eig > (float(torch.finfo(dtype).eps) * float(eig[-1].clamp_min(1.0).item()))
    if not bool(keep.any()):
        return None
    eig = eig[keep]
    v_mat = v_mat[:, keep]
    u_mat = c_mat @ (v_mat * eig.rsqrt()[None, :])
    inv_shift = 1.0 / shift
    coeff = eig / (shift * (eig + shift))
    u_t = u_mat.T.contiguous()
    tmp_k = torch.empty(len(eig), device=device, dtype=dtype)

    def apply_out(r_vec, out_vec):
        torch.mv(u_t, r_vec, out=tmp_k)
        tmp_k.mul_(coeff)
        torch.mv(u_mat, tmp_k, out=out_vec)
        out_vec.mul_(-1.0).add_(r_vec, alpha=inv_shift)
        return out_vec

    return apply_out


def _add_owner_rows(matrix, update, offset):
    with torch.profiler.record_function("vmc::owner_accumulate"):
        matrix[offset : offset + len(update)].add_(update)


class _GramOverlap:
    """Two borrowed payload slots on the caller stream and one owner-write stream."""

    def __init__(self, gram, parallel):
        self.parallel = parallel
        self.compute = torch.cuda.current_stream(gram.device)
        self.comm = torch.cuda.Stream(device=gram.device)
        self.ready = (torch.cuda.Event(), torch.cuda.Event())
        self.consumed = (torch.cuda.Event(), torch.cuda.Event())
        self.work: list[dist.Work | None] = [None, None]
        self.pending_error = None
        self.comm.wait_stream(self.compute)
        gram.record_stream(self.comm)

    def acquire(self, slot):
        self.raise_pending()
        if self.work[slot] is not None:
            self.compute.wait_event(self.consumed[slot])

    def submit(self, slot, gram, payload, owner, offset):
        group = self.parallel.group
        assert group is not None
        self.ready[slot].record(self.compute)
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(self.ready[slot])
            payload.record_stream(self.comm)
            root = dist.get_global_rank(group, owner)
            with torch.profiler.record_function("vmc::gram_payload"):
                work = dist.reduce(payload, dst=root, group=group, async_op=True)
                assert work is not None
                self.work[slot] = work
                work.wait()
            if self.parallel.rank == owner:
                try:
                    _add_owner_rows(gram, payload, offset)
                except (MemoryError, torch.OutOfMemoryError, ValueError) as error:
                    self.pending_error = error
            # This includes the NCCL input dependency on ranks that don't own the output.
            self.consumed[slot].record(self.comm)

    def submit_scatter(self, slot, gram, send_buf, recv_buf, offset, owned_rows):
        group = self.parallel.group
        assert group is not None
        self.ready[slot].record(self.compute)
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(self.ready[slot])
            send_buf.record_stream(self.comm)
            recv_buf.record_stream(self.comm)
            with torch.profiler.record_function("vmc::gram_payload"):
                work = _reduce_scatter(recv_buf, send_buf.view(-1), group=group, async_op=True)
                assert work is not None
                self.work[slot] = work
                work.wait()
            if owned_rows > 0:
                try:
                    _add_owner_rows(gram, recv_buf[:owned_rows], offset)
                except (MemoryError, torch.OutOfMemoryError, ValueError) as error:
                    self.pending_error = error
            self.consumed[slot].record(self.comm)

    def submit_symmetric_offdiag(self, slot, gram, payload, rank_a, rank_b, col_a, col_b, row_off):
        """Reduce one off-diagonal tile K[a, b] once and place it on rank_a and transposed on rank_b."""
        group = self.parallel.group
        assert group is not None
        self.ready[slot].record(self.compute)
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(self.ready[slot])
            payload.record_stream(self.comm)
            with torch.profiler.record_function("vmc::gram_payload"):
                work = dist.all_reduce(payload, group=group, async_op=True)
                assert work is not None
                self.work[slot] = work
                work.wait()
            try:
                if self.parallel.rank == rank_a:
                    _add_owner_rows(gram[:, col_b[0] : col_b[1]], payload, row_off)
                elif self.parallel.rank == rank_b:
                    gram[:, col_a[0] + row_off : col_a[0] + row_off + len(payload)].add_(payload.T)
            except (MemoryError, torch.OutOfMemoryError, ValueError) as error:
                self.pending_error = error
            self.consumed[slot].record(self.comm)

    def raise_pending(self):
        if self.pending_error is not None:
            raise self.pending_error

    def drain(self):
        self.compute.wait_stream(self.comm)
        # Work.wait has already enqueued each dependency on self.comm.
        self.comm.synchronize()
        self.work[:] = (None, None)


def sharded_dense_gram(gram, layout, column_shard, tile, *, n_parameters, available_bytes):
    """Assemble sharded dense Gram X_r X_r^T with async overlap and symmetry when eligible."""
    parallel = layout.parallel
    group = parallel.group
    device = gram.device
    global_rows = sum(layout.counts)
    use_async = (
        group is not None
        and device.type == "cuda"
        and dist.get_backend(group) == "nccl"
        and use_gram_overlap(device)
        and global_rows >= 256
    )
    if not use_async:
        for owner, offset, first, stop in layout.tiles(tile):
            update = before_collective(torch.mm, column_shard[first:stop], column_shard.T)
            layout.add(gram, update, owner, offset)
        return

    item = gram.element_size()
    world = parallel.size
    max_local = max(layout.counts)
    # On 2-rank GEMM-dominated problems (large P_local), exploit Gram symmetry across
    # K_00, K_11 (triangular tiles) and K_01 (computed once + overlapped all_reduce).
    c0, c1 = layout.counts[0], layout.counts[1] if world == 2 else 0
    slot_cap = max(c0, c1) ** 2
    if (
        world == 2
        and n_parameters // world >= 2048
        and global_rows >= 1024
        and c0 > 0
        and c1 > 0
        and 2 * item * slot_cap <= available_bytes
    ):
        offsets = (0, c0, global_rows)
        off_tile_rows = min(c0, max(256, min(tile, c0 // 2 or c0)))

        def _alloc_sym():
            slots = tuple(gram.new_empty(slot_cap) for _ in range(2))
            return slots, _GramOverlap(gram, parallel)

        slots, pipeline = before_collective(_alloc_sym)
        seq = 0
        try:
            # 1. Off-diagonal block K[0:c0, c0:M] computed ONCE in overlapped strips.
            for row_off in range(0, c0, off_tile_rows):
                row_end = min(row_off + off_tile_rows, c0)
                h = row_end - row_off
                slot = seq % 2
                buf = slots[slot][: h * c1].view(h, c1)

                def _prod_off(r0=row_off, r1=row_end, out=buf, s=slot):
                    pipeline.acquire(s)
                    return torch.mm(column_shard[r0:r1], column_shard[c0:global_rows].T, out=out)

                with torch.profiler.record_function("vmc::gram_tile_compute"):
                    payload = before_collective(_prod_off)
                pipeline.submit_symmetric_offdiag(
                    slot, gram, payload, 0, 1, (0, c0), (c0, global_rows), row_off
                )
                seq += 1
            # 2. Diagonal blocks K_00 and K_11 computed via lower-triangular symmetric GEMM.
            for owner in (0, 1):
                lo, hi = offsets[owner], offsets[owner + 1]
                m_own = hi - lo
                slot = seq % 2
                buf = slots[slot][: m_own * m_own].view(m_own, m_own)

                def _prod_diag(a=lo, b=hi, out=buf, s=slot):
                    pipeline.acquire(s)
                    m = b - a
                    block = max(512, min(2048, ((m + 5) // 6 + 63) & ~63)) if m >= 1024 else None
                    return symmetric_gram(column_shard[a:b], block=block, out=out)

                with torch.profiler.record_function("vmc::gram_tile_compute"):
                    payload = before_collective(_prod_diag)
                pipeline.submit(slot, gram[:, lo:hi], payload, owner, 0)
                seq += 1
            before_collective(pipeline.raise_pending)
        finally:
            pipeline.drain()
        return

    # General N-rank path: double-buffered async reduce_scatter_tensor when it fits budget,
    # otherwise double-buffered async owner-based dist.reduce.
    scatter_tile = select_gram_tile(
        max_local, global_rows, world, 1, available_bytes, use_scatter=True
    )
    scatter_bytes = 2 * (world + 1) * scatter_tile * global_rows * item
    if world >= 2 and max_local >= 128 and scatter_bytes <= available_bytes:
        starts = tuple(accumulate(layout.counts, initial=0))

        def _alloc_scatter():
            sends = tuple(gram.new_empty(world * scatter_tile * global_rows) for _ in range(2))
            recvs = tuple(gram.new_empty((scatter_tile, global_rows)) for _ in range(2))
            return sends, recvs, _GramOverlap(gram, parallel)

        sends, recvs, pipeline = before_collective(_alloc_scatter)
        local_rows = layout.counts[parallel.rank]
        seq = 0
        try:
            for offset in range(0, max_local, scatter_tile):
                chunk = min(scatter_tile, max_local - offset)
                slot = seq % 2
                # Compact the rank blocks in place, including the last short wave.
                send_buf = sends[slot][: world * chunk * global_rows].view(
                    world, chunk, global_rows
                )
                recv_buf = recvs[slot][:chunk, :]

                def _prod_wave(off=offset, ch=chunk, out=send_buf, s=slot):
                    pipeline.acquire(s)
                    for owner in range(world):
                        own_cnt = layout.counts[owner]
                        valid = max(0, min(ch, own_cnt - off))
                        if valid > 0:
                            g_start = starts[owner] + off
                            torch.mm(
                                column_shard[g_start : g_start + valid],
                                column_shard.T,
                                out=out[owner, :valid],
                            )
                        if valid < ch:
                            out[owner, valid:ch].zero_()
                    return out

                with torch.profiler.record_function("vmc::gram_tile_compute"):
                    payload = before_collective(_prod_wave)
                owned = max(0, min(chunk, local_rows - offset))
                pipeline.submit_scatter(slot, gram, payload, recv_buf, offset, owned)
                seq += 1
            before_collective(pipeline.raise_pending)
        finally:
            pipeline.drain()
        return

    # Double-buffered owner-based async dist.reduce fallback (minimal memory footprint).
    red_tile = min(
        tile,
        select_gram_tile(max_local, global_rows, world, 1, available_bytes, use_scatter=False),
    )
    if 2 * red_tile * global_rows * item <= available_bytes:

        def _alloc_red():
            payloads = tuple(gram.new_empty((red_tile, global_rows)) for _ in range(2))
            return payloads, _GramOverlap(gram, parallel)

        payloads, pipeline = before_collective(_alloc_red)
        seq = 0
        try:
            for owner, offset, first, stop in layout.tiles(red_tile):
                slot = seq % 2
                buf = payloads[slot][: stop - first]

                def _prod_tile(a=first, b=stop, out=buf, s=slot):
                    pipeline.acquire(s)
                    return torch.mm(column_shard[a:b], column_shard.T, out=out)

                with torch.profiler.record_function("vmc::gram_tile_compute"):
                    update = before_collective(_prod_tile)
                assert owner is not None
                pipeline.submit(slot, gram, update, owner, offset)
                seq += 1
            before_collective(pipeline.raise_pending)
        finally:
            pipeline.drain()
        return

    for owner, offset, first, stop in layout.tiles(tile):
        update = before_collective(torch.mm, column_shard[first:stop], column_shard.T)
        layout.add(gram, update, owner, offset)


def implicit_dual_solve(
    whitened,
    local_rhs,
    shift,
    parallel,
    *,
    tolerance,
    max_steps,
    accept_local_residual=None,
):
    """Solve (shift*I + Y Y^T) u = q on row-sharded Y without materializing M x M Gram.

    Vectors u, r, p stay row-sharded [M_r] across ranks; each matvec computes
    v = all_reduce(Y_r^T p_r) and y_r = shift * p_r + Y_r v, using O(M_r P + P) memory.
    """
    device, dtype = whitened.device, whitened.dtype
    zero_scalar = torch.zeros((), dtype=dtype, device=device)

    def _sum_scalar(val):
        return parallel.sum_(val.clone()) if parallel.group is not None else val

    def apply(vec_local):
        with torch.profiler.record_function("vmc::implicit_dual_matvec"):
            v_local = (
                whitened.T @ vec_local
                if len(vec_local)
                else torch.zeros(whitened.shape[1], dtype=dtype, device=device)
            )
            v_global = parallel.sum_(v_local)
            if len(vec_local):
                out = whitened @ v_global
                out.add_(vec_local, alpha=shift)
                return out
            return vec_local.clone()

    rhs_sq = _sum_scalar(local_rhs.dot(local_rhs) if len(local_rhs) else zero_scalar)
    rhs_sq_val = float(rhs_sq.item())
    if _extreme_square(rhs_sq_val, dtype):
        peak = parallel.max_(local_rhs.abs().amax() if len(local_rhs) else zero_scalar.clone())
        if not peak.isfinite():
            raise NumericalSolverError("implicit dual RHS must be finite")
        if peak == 0:
            return torch.zeros_like(local_rhs), 0, 0.0
        normalized = local_rhs / peak
        direction, steps, _ = implicit_dual_solve(
            whitened,
            normalized,
            shift,
            parallel,
            tolerance=tolerance,
            max_steps=max_steps,
            accept_local_residual=None
            if accept_local_residual is None
            else lambda r: accept_local_residual(r * peak),
        )
        direction.mul_(peak)
        error = local_rhs - apply(direction)
        scaled = error / peak
        true = float(
            (_sum_scalar(scaled.dot(scaled)) / _sum_scalar(normalized.dot(normalized))).sqrt()
        )
        if not true <= tolerance or (
            accept_local_residual is not None and not accept_local_residual(error)
        ):
            raise NumericalSolverError(
                f"implicit dual CG failed after rescaling (residual {true:.3e})"
            )
        return direction, steps, true
    norm = rhs_sq.sqrt()
    limit_val = rhs_sq_val * (tolerance * tolerance)

    # Diagonal of (shift*I + Y Y^T) is simply shift + ||row_i(Y)||^2 (purely local!).
    inv_diag = (
        torch.linalg.vector_norm(whitened, dim=1).square_().add_(shift).reciprocal_()
        if len(local_rhs)
        else torch.empty_like(local_rhs)
    )
    x = torch.zeros_like(local_rhs)
    r = local_rhs.clone()
    z = r * inv_diag
    p = z.clone()
    rz = _sum_scalar(r.dot(z) if len(r) else zero_scalar)

    for i in range(1, max_steps + 1):
        ap = apply(p)
        curv = _sum_scalar(p.dot(ap) if len(p) else zero_scalar)
        cv = float(curv.item())
        if not (cv > 0.0) or cv != cv or cv == float("inf"):
            raise NumericalSolverError("implicit dual operator is non-finite or not SPD")
        alpha = rz / curv
        x.addcmul_(p, alpha)
        r.addcmul_(ap, -alpha)
        torch.mul(r, inv_diag, out=z)
        # Pack (r.r, r.z) into ONE scalar all_reduce per iteration.
        local_pair = torch.stack(
            (
                r.dot(r) if len(r) else zero_scalar,
                r.dot(z) if len(r) else zero_scalar,
            )
        )
        pair = parallel.sum_(local_pair) if parallel.group is not None else local_pair
        rr_val = float(pair[0].item())
        rz_next = pair[1]
        if rr_val <= limit_val:
            actual = local_rhs - apply(x)
            actual_sq = _sum_scalar(actual.dot(actual) if len(actual) else zero_scalar)
            true = float((actual_sq.sqrt() / norm).item())
            if true <= tolerance:
                if accept_local_residual is None or accept_local_residual(actual):
                    return x, i, true
            else:
                r.copy_(actual)
                torch.mul(r, inv_diag, out=z)
                p.copy_(z)
                rz = _sum_scalar(r.dot(z) if len(r) else zero_scalar)
                continue
        p.mul_(rz_next / rz).add_(z)
        rz = rz_next

    actual = local_rhs - apply(x)
    actual_sq = _sum_scalar(actual.dot(actual) if len(actual) else zero_scalar)
    true = float((actual_sq.sqrt() / norm).item())
    if true <= tolerance and (accept_local_residual is None or accept_local_residual(actual)):
        return x, max_steps, true
    raise NumericalSolverError(
        f"implicit dual CG did not converge after {max_steps} iterations (residual {true:.3e})"
    )


@dataclass(frozen=True)
class GramLayout:
    """Rank-ordered sample/derivative rows, with no padding in the matrix."""

    counts: tuple[int, ...]
    parallel: SampleParallel
    sharded: bool

    @property
    def shape(self):
        n = sum(self.counts)
        return (self.counts[self.parallel.rank] if self.sharded else n, n)

    @property
    def offset(self):
        return sum(self.counts[: self.parallel.rank]) if self.sharded else 0

    def tiles(self, tile):
        counts = self.counts if self.sharded else (sum(self.counts),)
        for rank, (start, stop) in enumerate(pairwise(accumulate(counts, initial=0))):
            for lo in range(start, stop, tile):
                yield rank if self.sharded else None, lo - start, lo, min(lo + tile, stop)

    def add(self, matrix, update, owner, offset):
        if owner is not None:
            group = self.parallel.group
            assert group is not None
            root = dist.get_global_rank(group, owner)
            with torch.profiler.record_function("vmc::gram_payload"):
                dist.reduce(update, dst=root, group=group)
        if owner is None or owner == self.parallel.rank:
            _add_owner_rows(matrix, update, offset)

    def solve(
        self,
        matrix,
        rhs,
        shift,
        method,
        *,
        tolerance,
        max_steps,
        accept_residual,
        preconditioner="auto",
        preconditioner_budget=None,
    ):
        """Apply the diagonal shift once and solve without gathering Gram rows."""
        offset = self.offset
        diagonal = matrix[:, offset : offset + len(matrix)].diagonal().add_(shift)
        with torch.profiler.record_function("vmc::sample_space_solve"):
            if method in ("cholesky", "refine32"):
                direction, iterations = solve_shifted(
                    matrix, rhs, self.parallel, method, tolerance, max_steps
                )
                dual = relative_residual(matrix.mv, direction, rhs)
                if not dual <= tolerance:
                    raise NumericalSolverError(f"MinSR Cholesky dual residual {dual:.3e}")
                return direction, iterations, dual

            def apply(vector):
                with torch.profiler.record_function("vmc::cg_local_matvec"):
                    local = torch.mv(matrix, vector)
                if self.sharded:
                    with torch.profiler.record_function("vmc::cg_gather"):
                        return self.parallel.gather_vector(local, self.counts)
                return local

            reuse = _reuse_cg_workspace(matrix, self.sharded, self.parallel.group)
            if reuse:
                apply = before_collective(
                    _reused_matvec, matrix, self.counts, self.parallel, self.sharded
                )

            selected = preconditioner
            m_global = matrix.shape[1]
            if selected == "auto":
                # Coalesced MC sample weights create wide diagonal variation in K = Y Y^T,
                # so zero-allocation diagonal Jacobi is the fastest general default.
                # Opt-in preconditioner="nystrom" / "none" remain available explicitly.
                selected = "jacobi"

            precond_out = None
            if selected == "jacobi":
                inverse = before_collective(torch.reciprocal, diagonal)
                if self.sharded:
                    inverse = self.parallel.gather_vector(inverse, self.counts)

                def _jacobi_out(residual, out, inv=inverse):
                    return torch.mul(residual, inv, out=out)

                precond_out = _jacobi_out
            elif selected == "nystrom":
                rank_k = 128 if m_global >= 8192 else 64
                if preconditioner_budget is not None:
                    max_k = preconditioner_budget // max(1, 6 * m_global * matrix.element_size())
                    rank_k = min(rank_k, max_k)
                if rank_k >= 8:
                    with torch.profiler.record_function("vmc::cg_preconditioner"):
                        precond_out = before_collective(
                            _nystrom_preconditioner,
                            matrix,
                            self.counts,
                            offset,
                            shift,
                            self.parallel,
                            self.sharded,
                            rank_k=rank_k,
                        )

            check_every = (
                4 if matrix.device.type == "cuda" and max_steps >= 4 and m_global >= 256 else 1
            )
            result = conjugate_gradient(
                apply,
                rhs,
                tolerance=tolerance,
                max_steps=max_steps,
                precondition_out=precond_out,
                accept_residual=accept_residual,
                reuse_workspace=reuse,
                check_every=check_every,
            )
            return result.direction, result.iterations, result.residual
