"""Select operator implementations without importing or initializing accelerators."""

import torch

from ._backend import has_triton, is_nvidia

TRITON_COMPACT_MAX_SLOTS = 4096
TRITON_PADDED_LATTICE_MIN_SITES = 10
TRITON_DIRECT_LATTICE_MAX_BATCH = 128


def validate_execution(execution):
    if execution not in ("auto", "torch"):
        raise ValueError("execution must be 'auto' or 'torch'")


def use_nvidia_triton(device, execution="auto"):
    """The existing Triton launchers have been validated on NVIDIA only."""
    validate_execution(execution)
    return execution == "auto" and is_nvidia(device) and has_triton()


def use_nvidia_csr(device, execution):
    """Enable the tuned NVIDIA PyTorch sparse path independently of Triton."""
    return execution == "auto" and is_nvidia(device)


def use_column_spmv(tuned, dtype, dimension, width):
    """Choose column-wise vendor SpMV for sufficiently large, skinny FP64 CSR."""
    return tuned and dtype == torch.float64 and dimension >= 65536 and 1 <= width <= 6


def use_triton_reduction(triton, dtype, capacity, packed_molecule):
    """Use tiled reduction for bounded packed molecular rows."""
    return (
        triton
        and (dtype == torch.float64 or (packed_molecule and dtype == torch.complex128))
        and capacity > 0
        and (packed_molecule or capacity <= 4096)
    )


def use_triton_validation(device, execution, sites, charges):
    """Dispatch the fused bounds and conserved-charge check for bounded metadata."""
    return sites <= 128 and charges <= 8 and use_nvidia_triton(device, execution)


def use_warp_slogdet(matrix):
    """Dispatch contiguous FP64 and complex128 inference batches on Volta."""
    if (
        matrix.dtype not in (torch.float64, torch.complex128)
        or matrix.ndim < 2
        or matrix.requires_grad
        or matrix.is_neg()
        or matrix.is_conj()
        or not is_nvidia(matrix.device)
    ):
        return False
    width = matrix.shape[-1]
    if width == 0 or matrix.shape[-2] != width:
        return False
    count = matrix.numel() // (width * width)
    if matrix.dtype == torch.complex128:
        suitable = 1 <= width <= 64 and 256 <= count <= 2048
    else:
        suitable = 33 <= width <= 64 and count >= 256
    return (
        suitable
        and (matrix.is_contiguous() or matrix.mT.is_contiguous())
        and torch.cuda.get_device_capability(matrix.device) == (7, 0)
    )
