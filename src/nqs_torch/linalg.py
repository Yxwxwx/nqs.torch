"""Linear algebra for user-defined PyTorch wavefunctions."""

import torch

from ._dispatch import use_cublas_slogdet, use_warp_slogdet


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

        if (
            use_cublas_slogdet(matrix)
            and (lu := native_operator(matrix.device, "cublas_lu")) is not None
        ):
            from ._kernels.triton.linalg.slogdet import slogdet as reduce_lu

            source = matrix.mT if matrix.mT.is_contiguous() else matrix.contiguous()
            return reduce_lu(source, *lu(source))
        if (
            (matrix.dtype != torch.float64 or (matrix.ndim >= 2 and matrix.shape[-1] > 16))
            and use_warp_slogdet(matrix)
            and (warp := native_operator(matrix.device, "warp_slogdet")) is not None
        ):
            # For contiguous row-major input, factor its transpose without a copy.
            column_major = matrix if matrix.mT.is_contiguous() else matrix.contiguous().mT
            logabsdet, sign = warp(column_major).unbind(-1)
            # PyTorch generates this named return type at runtime.
            return torch.return_types.linalg_slogdet((sign, logabsdet.real))  # pyright: ignore[reportAttributeAccessIssue]
    return torch.linalg.slogdet(matrix)
