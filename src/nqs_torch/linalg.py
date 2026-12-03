"""Linear algebra for user-defined PyTorch wavefunctions."""

import torch

from ._backend import device_scope, has_mp22_triton
from ._dispatch import use_cublas_slogdet, use_warp_slogdet


def slogdet(matrix):
    """Return (sign or unit phase, logabsdet) for batches of square matrices.

    A loaded native extension can accelerate supported inference batches.
    PyTorch supplies differentiation and compiled execution.
    """
    if (
        matrix.device.type == "musa"
        and torch.compiler.is_compiling()
        and matrix.real.element_size() == 8
    ):
        from ._kernels.torch._musa_slogdet import compiled_slogdet

        return torch.return_types.linalg_slogdet(compiled_slogdet(matrix))
    if (
        matrix.device.type == "cuda"
        and not torch.compiler.is_compiling()
        # Small real batches already use PyTorch; avoid two dispatcher probes
        # for each projection, tail and sampling call in NNBF.
        and (matrix.dtype != torch.float64 or (matrix.ndim >= 2 and matrix.shape[-1] > 16))
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    ):
        if (
            use_cublas_slogdet(matrix)
            and (lu := getattr(torch.ops.nqs_torch_simt, "cublas_lu", None)) is not None
        ):
            from ._kernels.triton.linalg.slogdet import slogdet as reduce_lu

            source = matrix.mT if matrix.mT.is_contiguous() else matrix.contiguous()
            return reduce_lu(source, *lu(source))
        if (
            use_warp_slogdet(matrix)
            and (warp := getattr(torch.ops.nqs_torch_simt, "warp_slogdet", None)) is not None
        ):
            # For contiguous row-major input, factor its transpose without a copy.
            column_major = matrix if matrix.mT.is_contiguous() else matrix.contiguous().mT
            logabsdet, sign = warp(column_major).unbind(-1)
            return torch.return_types.linalg_slogdet((sign, logabsdet.real))
    with device_scope(matrix.device):
        if (
            matrix.device.type == "musa"
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
            and has_mp22_triton(matrix.device)
        ):
            from ._kernels.native.musa.linalg import try_slogdet

            result = try_slogdet(matrix)
            if result is not None:
                return result
        return torch.linalg.slogdet(matrix)
