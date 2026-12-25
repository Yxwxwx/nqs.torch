"""Linear algebra for user-defined PyTorch wavefunctions."""

import torch

from ._dispatch import use_cublas_slogdet, use_panel_slogdet, use_warp_slogdet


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


def slogdet(matrix):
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
            # PyTorch generates this named return type at runtime.
            return torch.return_types.linalg_slogdet((sign, logabsdet.real))  # pyright: ignore[reportAttributeAccessIssue]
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
