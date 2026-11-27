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
    """The multi-tile path admits longer rows for packed molecular workloads."""
    return (
        triton
        and dtype == torch.float64
        and (0 < capacity <= 4096 or packed_molecule and 0 < capacity <= 16384)
    )


def use_triton_validation(device, execution, sites, charges):
    """Dispatch the fused bounds and conserved-charge check for bounded metadata."""
    return sites <= 128 and charges <= 8 and use_nvidia_triton(device, execution)
