"""Select operator implementations without importing or initializing accelerators."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from ._backend import has_triton, is_nvidia, is_volta, nvidia_arch

TRITON_COMPACT_MAX_SLOTS = 4096
TRITON_COMPACT_MAX_EDGES_WITHOUT_CAPACITY = 512
TRITON_PADDED_LATTICE_MIN_SITES = 10
TRITON_DIRECT_LATTICE_MAX_BATCH = 128
_GRAPH_KERNELS = ContextVar("nqs_torch_graph_kernels", default=False)


@contextmanager
def graph_kernels():
    """Use the same capture-friendly implementations during warmup and capture."""
    token = _GRAPH_KERNELS.set(True)
    try:
        yield
    finally:
        _GRAPH_KERNELS.reset(token)


def validate_execution(execution):
    if execution not in ("auto", "torch"):
        raise ValueError("execution must be 'auto' or 'torch'")


def use_nvidia_triton(device, execution="auto"):
    """The existing Triton launchers have been validated on NVIDIA only."""
    validate_execution(execution)
    if execution == "auto" and is_nvidia(device) and has_triton():
        return nvidia_arch(device) != (8, 0)
    return False


def use_native_unique(device):
    """Use the native hash on devices with numerical and timing evidence."""
    return nvidia_arch(device) in {(7, 0), (8, 9)}


def use_wavefunction_compute(device, dtype):
    """Admit CPU FP32 and mixed dense execution on A100 and RTX 4090 D."""
    return (
        dtype == "reference"
        or (device.type == "cpu" and dtype == torch.float32)
        or nvidia_arch(device) in {(8, 0), (8, 9)}
    )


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


def use_root_gram(gram, group):
    """Reduce to one solver rank within the measured NVIDIA NCCL range."""
    return (
        2048 <= gram.shape[0] < 4096
        and group is not None
        and is_nvidia(gram.device)
        and torch.distributed.get_world_size(group) > 1
        and torch.distributed.get_backend(group) == "nccl"
    )


def use_triton_validation(device, execution, sites, charges):
    """Dispatch the fused bounds and conserved-charge check for bounded metadata."""
    return use_nvidia_triton(device, execution) and sites <= 128 and charges <= 8


def use_triton_fermion_moves(x, bits, ms2):
    """Use device-local rank selection for the canonical SZ and SGF layouts."""
    return (
        0 < len(x)
        and x.dtype == torch.int64
        and x.shape[1] <= 128
        and (bits == 1 or ms2 is not None)
        and use_nvidia_triton(x.device)
    )


def use_triton_metropolis(x):
    """Fuse the rank-local acceptance update for narrow configuration batches."""
    return 0 < x.shape[1] <= 128 and nvidia_arch(x.device) in {(7, 0), (8, 9)} and has_triton()


def use_trajectory_graph(device):
    """Only capture on the device and runtime qualified for generator replay."""
    return nvidia_arch(device) == (8, 9) and "2.14" <= torch.__version__ < "2.15"


def use_triton_slater_gather(projected, orbitals):
    """Use the measured Volta range for large FP64 inference projections."""
    return (
        orbitals.dtype == torch.float64
        and (
            (projected.dtype == torch.float32 and projected.shape[0] >= 128)
            or (
                projected.dtype == torch.float64
                and projected.shape[0] >= 512
                and projected.shape[-1] >= 28
                and projected.numel() >= 5 << 19
            )
        )
        and projected.is_contiguous()
        and orbitals.is_contiguous()
        and use_nvidia_triton(projected.device)
        and is_volta(projected.device)
    )


def use_triton_slater_logs(signs, logabs):
    """Fuse the final signed pair reduction for real FP64 determinant factors."""
    return (
        signs.dtype == logabs.dtype == torch.float64
        and signs.shape[1] in (1, 2)
        and not signs.is_neg()
        and not logabs.is_neg()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and is_volta(logabs.device)
        and use_nvidia_triton(logabs.device)
    )


def use_triton_nnbf_occupations(x, width):
    """Use warp scans for narrow ordered occupations in eager Volta code."""
    return (
        x.dtype == torch.int64
        and 0 < width <= 128
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and use_nvidia_triton(x.device)
        and is_volta(x.device)
    )


def use_triton_cofactors(spatial, factors, execution):
    """Select the real FP64 determinant path measured on Volta."""
    return (
        not torch.compiler.is_compiling()
        and 8 <= spatial.shape[-1] <= 64
        and spatial.dtype == factors.dtype == torch.float64
        and use_nvidia_triton(spatial.device, execution)
        and is_volta(spatial.device)
    )


def use_slater_differentials(device):
    """Reuse LU and solve for the qualified standalone Volta derivative path."""
    return is_volta(device)


def use_sharded_ntk(device):
    """Use the Volta-tuned NCCL packing for parameter-blockized kernel products."""
    return is_volta(device)


def use_triton_transformer_norm(device, execution):
    """Fuse FP64 normalization in the qualified Volta range."""
    return is_volta(device) and use_nvidia_triton(device, execution)


def slater_adjoint_chunk(device, rows, max_rows):
    """Amortize Volta launches when the exact adjoint can fit a larger batch."""
    if rows > 256 and min(rows, 1024) <= max_rows and is_volta(device):
        return 1024
    return 256


def _small_complex_warp(width, count):
    return width <= 24 or (width <= 32 and count <= 128)


def use_warp_slogdet_shape(device, dtype, width, count):
    """Select measured Volta factorization shapes before allocating a matrix tile."""
    if dtype == torch.complex128:
        suitable = (
            width >= 1 and 1 <= count <= (2**31 - 1) // 2 and _small_complex_warp(width, count)
        ) or (1 <= width <= 64 and 256 <= count <= 2048)
    else:
        suitable = dtype == torch.float64 and 33 <= width <= 64 and 1 <= count <= (2**31 - 1) // 2
    return suitable and is_volta(device)


def use_warp_slogdet(matrix):
    """Dispatch contiguous FP64 and complex128 inference batches on Volta."""
    if matrix.ndim < 2 or matrix.requires_grad or matrix.is_neg() or matrix.is_conj():
        return False
    width = matrix.shape[-1]
    if width == 0 or matrix.shape[-2] != width:
        return False
    count = matrix.numel() // (width * width)
    compact_copy = matrix.dtype == torch.complex128 and _small_complex_warp(width, count)
    return (
        matrix.layout == torch.strided
        and (compact_copy or matrix.is_contiguous() or matrix.mT.is_contiguous())
        and use_warp_slogdet_shape(matrix.device, matrix.dtype, width, count)
    )


def use_cublas_slogdet(matrix):
    """Select the private batched LU and device reduction within measured ranges."""
    if matrix.ndim < 2 or matrix.shape[-2] != matrix.shape[-1] or matrix.layout != torch.strided:
        return False
    n = matrix.shape[-1]
    if not 1 <= n <= 128:
        return False
    count = matrix.numel() // (n * n)
    # Small real matrices amortize the private launchers over graph replays.
    captured_small = (
        _GRAPH_KERNELS.get()
        and 2 <= n <= 16
        and 128 <= count <= 4096
        and matrix.dtype == torch.float64
    )
    suitable = (matrix.dtype == torch.complex128 and not _small_complex_warp(n, count)) or (
        matrix.dtype == torch.float64 and (16 < n <= 32 or n > 64 or captured_small)
    )
    if matrix.requires_grad or matrix.is_conj() or matrix.is_neg():
        return False
    arch = nvidia_arch(matrix.device)
    if arch == (8, 9):
        return (
            matrix.dtype == torch.float64
            and 8 <= n <= 32
            and 128 <= count <= 4096
            and (matrix.is_contiguous() or matrix.mT.is_contiguous())
            and has_triton()
        )
    return arch == (7, 0) and suitable and 1 <= count <= 2**31 - 1 and has_triton()


def use_triton_prefix_attention(device, execution, head_width, length):
    """A single FP64 attention tile per prefix and head on Volta."""
    return (
        head_width <= 32
        and length <= 128
        and use_nvidia_triton(device, execution)
        and is_volta(device)
    )


def use_triton_count_tree(device, execution, dims):
    """Use the measured small-alphabet FP64 tree kernels on Volta."""
    return (
        min(dims) >= 2
        and max(dims) <= 8
        and len(dims) <= 256
        and use_nvidia_triton(device, execution)
        and is_volta(device)
    )


def prefix_projection_rows(width, hidden):
    """Batch limit for warp GEMV. Larger projections use the PyTorch library path."""
    if width > 128 or hidden > 256:
        return 0
    return 512 if width <= 32 else 128
