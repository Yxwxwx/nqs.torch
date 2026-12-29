"""Linear algebra for user-defined PyTorch wavefunctions."""

from typing import TYPE_CHECKING

import torch

from ._backend import has_triton
from ._dispatch import (
    use_cublas_slogdet,
    use_panel_slogdet,
    use_warp_slogdet,
    use_wide_gram,
    wide_syrk_rows,
)

# PyTorch stubs name the two-field result after the alias torch.slogdet.
if TYPE_CHECKING:
    from torch.return_types import slogdet as _Slogdet
else:
    from torch.return_types import linalg_slogdet as _Slogdet


def _mirror_cpu_diagonal(tile):
    # CPU BLAS can round the two halves of a diagonal block differently.
    if tile.device.type == "cpu":
        for i in range(1, len(tile)):
            tile[:i, i].copy_(tile[i, :i])
    return tile


def _symmetric_gram(matrix, *, block=None, out=None, accumulate=False, workspace=0):
    """Compute symmetric matrix @ matrix.T exploiting lower-triangular symmetry for large GEMMs."""
    m, p = matrix.shape
    if accumulate and out is None:
        raise ValueError("accumulating a Gram needs an output tensor")
    if block is None:
        wide = use_wide_gram(matrix)
        if wide and out is None and workspace and has_triton():
            from ._kernels.triton.linalg.products import wide_gram

            panel_gram = wide_gram(matrix, workspace)
            if panel_gram is not None:
                return panel_gram
        rows = wide_syrk_rows(matrix) if wide and out is None else m
        if wide and out is None and (m >= 1024 or rows < m) and has_triton():
            from ._native import native_operator

            syrk = native_operator(matrix.device, "syrk_lower_")
            if syrk is not None:
                from ._kernels.triton.linalg.gram import mirror_lower_

                gram = matrix.new_empty((m, m))
                if rows == m:
                    syrk(gram, matrix)
                else:
                    # The compressed basis budget includes a second square workspace.
                    core = matrix.new_empty((rows, rows))
                    syrk(core, matrix[:rows])
                    gram[:rows, :rows].copy_(core)
                    torch.mm(matrix[rows:], matrix.T, out=gram[rows:])
                mirror_lower_(gram)
                return gram
        # Short, wide products underfill one SYRK grid. Use smaller diagonal
        # tiles, also for accumulation into an existing per-head Gram.
        if wide and m < 1024:
            block = 256
        elif m < 1024 or p < 512:
            if accumulate:
                assert out is not None
                return _mirror_cpu_diagonal(out.addmm_(matrix, matrix.T))
            return _mirror_cpu_diagonal(torch.mm(matrix, matrix.T, out=out))
        else:
            # Keep about eight tiles per side for large dense products.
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


def repeated_rows(matrix: torch.Tensor, *, signed: bool = False) -> torch.Tensor:
    """Mark exactly equal rows, optionally treating an overall sign as equivalent."""
    n_rows = matrix.shape[-2]
    if n_rows < 2:
        return torch.zeros(matrix.shape[:-2], device=matrix.device, dtype=torch.bool)
    i, j = torch.tril_indices(n_rows, n_rows, offset=-1, device=matrix.device)
    left, right = matrix[..., i, :], matrix[..., j, :]
    same = (left == right).all(dim=-1)
    if signed:
        same = same | (left == -right).all(dim=-1)
    return same.any(dim=-1)


def slogdet(matrix: torch.Tensor) -> _Slogdet:
    """Return (sign or unit phase, logabsdet) for batches of square matrices.

    A loaded native extension can accelerate supported inference batches.
    PyTorch supplies differentiation and compiled execution.
    """
    if (
        matrix.device.type == "cuda"
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    ):
        from ._native import native_operator

        determinant = None
        if use_panel_slogdet(matrix):
            determinant = native_operator(matrix.device, "panel_slogdet")
        if determinant is None and (
            use_cublas_slogdet(matrix)
            and (lu := native_operator(matrix.device, "cublas_lu")) is not None
        ):
            from ._kernels.triton.linalg.slogdet import slogdet as reduce_lu

            source = matrix.mT if matrix.mT.is_contiguous() else matrix.contiguous()
            return reduce_lu(source, *lu(source))
        if determinant is None and (
            (matrix.dtype != torch.float64 or (matrix.ndim >= 2 and matrix.shape[-1] > 16))
            and use_warp_slogdet(matrix)
        ):
            determinant = native_operator(matrix.device, "warp_slogdet")
        if determinant is not None:
            # For contiguous row-major input, factor its transpose without a copy.
            column_major = matrix if matrix.mT.is_contiguous() else matrix.contiguous().mT
            logabsdet, sign = determinant(column_major).unbind(-1)
            return _Slogdet((sign, logabsdet.real))
    return torch.linalg.slogdet(matrix)


def _ordered_eigensystem(matrix, *, hermitian=False, scale=None):
    """Sort physical roots and evaluate the residual without squaring large entries."""
    if hermitian:
        vals, vecs = torch.linalg.eigh((matrix + matrix.mH) * 0.5)
    else:
        vals, vecs = torch.linalg.eig(matrix)
        order = vals.real.argsort(stable=True)
        vals, vecs = vals[order], vecs[:, order]
    mean = matrix.to(vecs.dtype)
    if not mean.is_complex():
        residual = (mean @ vecs - vecs * vals).norm() / mean.norm().clamp_min(1)
        return vals, vecs, torch.linalg.cond(vecs), residual
    peak = torch.view_as_real(mean).abs().amax().clamp_min(1.0)
    scaled_mean = torch.view_as_complex(torch.view_as_real(mean) / peak)
    scaled_vals = torch.view_as_complex(torch.view_as_real(vals.to(mean.dtype)) / peak)
    floor = peak.reciprocal() if scale is None else peak.reciprocal() / scale
    residual = (scaled_mean @ vecs - vecs * scaled_vals).norm()
    residual = residual / scaled_mean.norm().clamp_min(floor)

    return vals, vecs, torch.linalg.cond(vecs), residual
