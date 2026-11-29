"""Linear algebra for user-defined PyTorch wavefunctions."""

import torch

from ._dispatch import use_warp_slogdet


def slogdet(matrix):
    """Return (sign or unit phase, logabsdet) for batches of square matrices.

    A loaded native extension can accelerate supported inference batches.
    Gradients, compilation and other layouts or devices use PyTorch.
    """
    if not torch.compiler.is_compiling():
        warp = getattr(torch.ops.nqs_torch_simt, "warp_slogdet", None)
        if warp is not None and use_warp_slogdet(matrix):
            # For contiguous row-major input, factor its transpose without a copy.
            column_major = matrix.mT if matrix.is_contiguous() else matrix
            logabsdet, sign = warp(column_major).unbind(-1)
            return torch.return_types.linalg_slogdet((sign, logabsdet.real))
    return torch.linalg.slogdet(matrix)
