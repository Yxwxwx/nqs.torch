"""Inference-only muBLAS factorization and scaled determinant reduction on MP22."""

import torch


def try_slogdet(matrix):
    """The original values remain available for singular and extreme-pivot repair."""
    if (
        matrix.dtype not in (torch.float64, torch.complex128)
        or matrix.ndim < 2
        or not 1 <= matrix.shape[-2] == matrix.shape[-1] <= 32
        or not matrix.numel()
        or matrix.layout != torch.strided
        or matrix.requires_grad
    ):
        return None
    lu = getattr(torch.ops.nqs_torch_musa, "batched_lu", None)
    if lu is None:
        return None
    from ...triton.linalg.slogdet import slogdet

    source = matrix.resolve_conj().resolve_neg().contiguous()
    return slogdet(source, *lu(source))
