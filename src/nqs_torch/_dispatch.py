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
_INITIAL_MOMENTS = ContextVar("nqs_torch_initial_moments", default=False)


@contextmanager
def initial_moment_scope(initial: bool):
    """Keep the original reduction order while seeding adaptive moments."""
    token = _INITIAL_MOMENTS.set(initial)
    try:
        yield
    finally:
        _INITIAL_MOMENTS.reset(token)


def spatial_tile_rows(device, capacity=0, *, ordered=False):
    """Return the measured spatial tile size, or None for a portable value pass."""
    arch = nvidia_arch(device)
    # Ada's split-K GEMMs and indexed LU round differently. At zero second
    # moment Adam amplifies this difference by up to lr/eps for small gradient components.
    if arch == (8, 9):
        if _INITIAL_MOMENTS.get() and not _GRAPH_KERNELS.get():
            return None
        # A bounded, sequential forward leaves room for the shared sort at 192 Ki rows.
        return 32768 * max(1, min(6 if ordered else 3, capacity // 32768))
    return 24576 if arch == (7, 0) else None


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


def _nvidia_triton_available(device, execution):
    validate_execution(execution)
    return execution == "auto" and is_nvidia(device) and has_triton()


def use_nvidia_triton(device, execution="auto"):
    """Select the existing NVIDIA Triton paths outside dedicated dispatch rules."""
    return _nvidia_triton_available(device, execution) and nvidia_arch(device) != (8, 0)


def use_triton_molecular_direct(device, execution):
    """Select Triton for the built-in packed molecular direct pipeline."""
    return _nvidia_triton_available(device, execution)


def packed_direct_value_budget(device):
    """Limit dense candidate tiles while keeping grouped neighbor evaluation."""
    return 1 << (22 if nvidia_arch(device) in {(8, 0), (8, 9)} else 24)


def use_native_unique(device):
    """Use the native hash on devices with numerical and timing evidence."""
    return nvidia_arch(device) in {(7, 0), (8, 9)}


def use_wavefunction_compute(device, dtype):
    """Admit explicit FP32 on CPU and Volta, plus mixed dense execution on A100 and Ada."""
    return (
        dtype == "reference"
        or (dtype == torch.float32 and (device.type == "cpu" or nvidia_arch(device) == (7, 0)))
        or nvidia_arch(device) in {(8, 0), (8, 9)}
    )


def use_certified_projection_runtime(device):
    """Admit the Ada runtime used to qualify the bounded projection kernels."""
    return (
        nvidia_arch(device) == (8, 9)
        and torch.__version__.startswith(("2.12.", "2.14."))
        and torch.version.cuda == "12.6"
        and has_triton()
    )


def certified_projection_layout(weight, bias, orbitals):
    """Qualify real dense heads for the bounded large-Slater route."""
    determinants, modes, order = orbitals.shape
    return (
        bias is not None
        and 48 <= order <= 64
        and 3 * order <= 2 * modes <= 256
        and 1 <= determinants <= 2
        and 128 <= weight.shape[1] <= 256
        and weight.shape[0] == orbitals.numel()
        and bias.shape == weight.shape[:1]
        and all(
            t.device == orbitals.device
            and t.dtype == torch.float64
            and t.is_contiguous()
            and not t.is_neg()
            for t in (weight, bias, orbitals)
        )
    )


def use_nvidia_csr(device, execution):
    """Enable the tuned NVIDIA PyTorch sparse path independently of Triton."""
    return execution == "auto" and is_nvidia(device)


def prefer_binary_matvec(device, execution, dtype, dimension, roots):
    """Large full binary sectors with skinny FP64 blocks benefit from direct addressing."""
    return (
        dimension >= 1 << 18
        and roots <= 4
        and dtype == torch.float64
        and use_nvidia_triton(device, execution)
        and nvidia_arch(device) == (8, 9)
    )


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


def use_triton_draw_counts(levels, width):
    """Count repeated weak draws in registers for narrow CDFs on Ada."""
    return (
        width <= 128
        and 128 <= levels.shape[1] <= 4096
        and levels.numel() >= 65536
        and nvidia_arch(levels.device) == (8, 9)
        and use_nvidia_triton(levels.device)
        and not torch.are_deterministic_algorithms_enabled()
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
        and 0 < x.shape[1] <= 128
        and not x.is_neg()
        and (bits == 1 or ms2 is not None)
        and _nvidia_triton_available(x.device, "auto")
    )


def use_triton_born_step(x):
    """A single block covers the selected row and the entire small tuple matrix."""
    _, k, sites = x.shape
    return (
        0 < k <= 8
        and 0 < sites <= 128
        and nvidia_arch(x.device) in {(7, 0), (8, 9)}
        and has_triton()
    )


def use_triton_metropolis(x):
    """Fuse the rank-local acceptance update for narrow configuration batches."""
    return (
        0 < x.shape[1] <= 128 and nvidia_arch(x.device) in {(7, 0), (8, 0), (8, 9)} and has_triton()
    )


def supports_graph_replay():
    """Runtime with automatic registration of CUDA Graph generators."""
    return torch.__version__.startswith("2.14.")


def use_trajectory_graph(device):
    """Only capture on the device and runtime qualified for generator replay."""
    return nvidia_arch(device) == (8, 9) and supports_graph_replay()


def use_row_amplitude_graph(device, chains):
    """Capture only the row evaluation for short proposal batches."""
    return (
        64 <= chains <= 2048
        and nvidia_arch(device) in {(7, 0), (8, 9)}
        and not torch.are_deterministic_algorithms_enabled()
    )


def use_fp64_sampler_graph(device):
    """Capture FP64 short-block Metropolis replays with explicit generator registration."""
    return (
        nvidia_arch(device) == (8, 9)
        and torch.__version__.startswith(("2.12.", "2.13.", "2.14."))
        and has_triton()
        and hasattr(torch.cuda.CUDAGraph, "register_generator_state")
    )


def use_fullsum_rhs_graph(device):
    """Capture pure-tensor FullSum TDVP stages on qualified Ada CUDA runtimes."""
    return nvidia_arch(device) == (8, 9) and torch.__version__.startswith(
        ("2.12.", "2.13.", "2.14.")
    )


def use_modern_inference_graph(device):
    """Capture qualified wavefunction evaluation on SM80 and SM89."""
    return nvidia_arch(device) in {(8, 0), (8, 9)} and supports_graph_replay()


def modern_fp64_lu_shape(order, count):
    """Check the qualified modern NVIDIA FP64 batched LU size range."""
    return 8 <= order <= 32 and 128 <= count <= 4096


def use_spatial_inference(x, execution, *, projection_features=0):
    """Select fused inference for large tiles, captured runs and wide Ada projections."""
    return (
        (
            len(x) >= 1024
            or (len(x) >= 64 and _GRAPH_KERNELS.get())
            or (
                len(x) >= 256
                and 256 <= projection_features <= 512
                and nvidia_arch(x.device) == (8, 9)
            )
        )
        and execution == "auto"
        and spatial_tile_rows(x.device) is not None
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.are_deterministic_algorithms_enabled()
        and has_triton()
    )


def use_spatial_products(hidden, sites):
    """Select an integer expansion only inside an eligible FP64 spatial value pass."""
    captured = _GRAPH_KERNELS.get()
    return (
        nvidia_arch(hidden.device) == (8, 9)
        and len(hidden) >= (256 if captured else 1024)
        and 12 <= sites <= 32
        and 128 <= hidden.shape[1] <= 512
        and hidden.shape[1] % 64 == 0
        and (captured or not _INITIAL_MOMENTS.get())
    )


def use_spin_support_filter(x, order, two_s, two_sz):
    """Only compact large Ada tiles when forbidden charges are likely to be frequent."""
    # Uniform configurations average n - (n² - (2M)²)/(2L) single occupations.
    if (
        len(x) < 16384
        or order < 8
        or 2 * x.shape[1] * (order - two_s) > order**2 - two_sz**2
        or nvidia_arch(x.device) != (8, 9)
        or torch.are_deterministic_algorithms_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or _INITIAL_MOMENTS.get()
    ):
        return False
    with torch.cuda.device(x.device):
        return not torch.cuda.is_current_stream_capturing()


def use_balanced_spatial_split(codes):
    """Count charge runs for large paired Ada tiles within the int32 prefix range."""
    return (
        65536 <= len(codes) < 1 << 30
        and nvidia_arch(codes.device) == (8, 9)
        and not torch.are_deterministic_algorithms_enabled()
    )


def use_compact_spin_keys(codes, sites):
    """Pack two charge bits and one spin bit per site in a nonnegative int64."""
    return (
        sites is not None
        and 0 < 3 * sites <= 63
        and 2 * sites < 8 * codes.element_size()
        and len(codes) >= 65536
        and len(codes) < 2**31
        and codes.is_contiguous()
        and not codes.is_neg()
        and use_spatial_inference(codes, "auto")
    )


def use_triton_fp64_features(hidden):
    """Select the Ada FP64 feature tile for measured inference shapes."""
    return (
        hidden.ndim == 2
        and 128 <= hidden.shape[0] <= 1024
        and 64 <= hidden.shape[1] <= 128
        and hidden.dtype == torch.float64
        and hidden.is_contiguous()
        and not hidden.is_neg()
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and nvidia_arch(hidden.device) == (8, 9)
        and has_triton()
    )


def occupied_slater_batch_limit(features, determinants, modes, order):
    """The largest eligible batch for the existing Ada FP64 projection shapes."""
    if not (64 <= features <= 256 and 3 * order <= 2 * modes <= 256 and 1 <= determinants <= 2):
        return 0
    if 16 <= order <= 32:
        return 2048
    return 512 if 40 <= order <= 64 and determinants == 2 else 0


def use_triton_occupied_slater(hidden, weight, bias, orbitals):
    """Use the FP64 occupied-row projection for large, sparsely occupied Ada heads."""
    if hidden.ndim != 2:
        return False
    batch, features = hidden.shape
    determinants, modes, order = orbitals.shape
    return (
        128 <= batch <= occupied_slater_batch_limit(features, determinants, modes, order)
        and orbitals.numel() >= 2048
        and weight.shape == (orbitals.numel(), features)
        and bias is not None
        and bias.shape == weight.shape[:1]
        and nvidia_arch(hidden.device) == (8, 9)
        and all(
            t.device == hidden.device
            and t.dtype == torch.float64
            and t.is_contiguous()
            and not t.is_neg()
            for t in (hidden, weight, bias, orbitals)
        )
        and not torch.is_autocast_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and has_triton()
    )


def use_triton_slater_gather(projected, orbitals):
    """Gather occupied rows while keeping the base-orbital precision."""
    arch = nvidia_arch(projected.device)
    return (
        orbitals.dtype == torch.float64
        and (
            (
                projected.dtype == torch.float32
                and projected.shape[0] >= 128
                and arch in {(7, 0), (8, 0), (8, 9)}
            )
            or (
                projected.dtype == torch.float64
                and (
                    (
                        arch == (7, 0)
                        and projected.shape[0] >= 512
                        and projected.shape[-1] >= 28
                        and projected.numel() >= 5 << 19
                    )
                    or (arch == (8, 9) and _GRAPH_KERNELS.get() and projected.numel() >= 1 << 18)
                )
            )
        )
        and projected.is_contiguous()
        and orbitals.is_contiguous()
        and has_triton()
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


def use_triton_nnbf_occupations(x, width, mixed):
    """Encode narrow ordered occupations with one warp scan."""
    return (
        x.dtype == torch.int64
        and 0 < width <= 128
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and (
            (arch := nvidia_arch(x.device)) == (7, 0)
            or (mixed and arch in {(8, 0), (8, 9)})
            or (arch == (8, 9) and _GRAPH_KERNELS.get())
        )
        and has_triton()
    )


def use_native_parameter_jvp(vector):
    """A single forward AD level leaves physical tensors visible to Ada cofactors."""
    return (
        vector.is_cuda
        and vector.dtype == torch.float64
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.are_deterministic_algorithms_enabled()
        and nvidia_arch(vector.device) == (8, 9)
        and has_triton()
    )


def use_native_cofactors(matrix, count):
    """Half-warp FP64 sweeps with the same reduction order as 16-wide Triton tiles."""
    return (
        9 <= matrix.shape[-1] <= 16
        and count >= 512
        and matrix.numel() <= 2**31 - 1
        and nvidia_arch(matrix.device) == (8, 9)
    )


def cofactor_warps(matrix):
    """Keep pivot reductions within one warp for small FP64 tiles on Ada."""
    return 1 if matrix.shape[-1] <= 16 and nvidia_arch(matrix.device) == (8, 9) else 4


def use_triton_cofactors(spatial, factors, execution):
    """Scaled cofactor sweeps for FP64 and complex128, including rank-deficient nodes."""
    arch = nvidia_arch(spatial.device)
    if factors.dtype == torch.complex128:
        limit = 16
    elif spatial.dtype == factors.dtype == torch.float64:
        limit = 64 if arch == (7, 0) else 32
    else:
        return False
    return (
        not torch.compiler.is_compiling()
        and arch in {(7, 0), (8, 9)}
        and (8 if arch == (7, 0) else 3) <= spatial.shape[-1] <= limit
        and use_nvidia_triton(spatial.device, execution)
    )


def use_slater_differentials(device):
    """Reuse LU and solve for the qualified standalone Volta derivative path."""
    return is_volta(device)


def use_sharded_ntk(device):
    """Use packed NCCL exchanges for parameter-blockized kernel products."""
    return nvidia_arch(device) in {(7, 0), (8, 9)}


def use_replicated_factors(device):
    """Keep the original column reduction order in deterministic mode."""
    return (
        nvidia_arch(device) in {(7, 0), (8, 9)} and not torch.are_deterministic_algorithms_enabled()
    )


def use_gram_refinement(rhs):
    """Restrict optional FP32 corrections to measured, replicated FP64 systems."""
    return (
        rhs.dtype == torch.float64
        and 3072 <= len(rhs) <= 22528
        and nvidia_arch(rhs.device) == (8, 9)
        and not _INITIAL_MOMENTS.get()
        and not torch.are_deterministic_algorithms_enabled()
    )


def use_gram_reductions(device):
    """Select measured reductions of replicated Gram storage after moment initialization."""
    return (
        nvidia_arch(device) == (8, 9)
        and not _INITIAL_MOMENTS.get()
        and not torch.are_deterministic_algorithms_enabled()
        and has_triton()
    )


def _large_fp64_system(matrix, vector):
    return (
        matrix.dtype == vector.dtype == torch.float64
        and matrix.ndim == 2
        and vector.ndim == 1
        and len(matrix) >= 1024
        and matrix.device == vector.device
        and nvidia_arch(matrix.device) in {(7, 0), (8, 9)}
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and not (matrix.requires_grad or vector.requires_grad)
    )


def use_triangular_solve(factor, rhs):
    """Avoid copying a large Cholesky factor for one real right-hand side."""
    return _large_fp64_system(factor, rhs)


def native_panel_width(n):
    """One FP64 diagonal tile per CUDA block on measured medium-sized systems."""
    return 64 if 1536 <= n <= 4096 else 0


def cholesky_panel_width(n):
    """Panel size for replicated FP64 systems, shared across ranks."""
    if large_factor_rows(n) or (3584 <= n <= 8192 and (n <= 4096 or n % 32 == 0)):
        return 128 if n < 7168 else 256
    return 0


def use_panel_cholesky(matrix, rhs):
    return (
        _large_fp64_system(matrix, rhs)
        and matrix.shape == (len(rhs),) * 2
        and not (matrix.is_neg() or rhs.is_neg())
        and use_gram_products(matrix.device)
        and has_triton()
    )


def use_triton_gram_center(gram, weights, components):
    """Center and weight one contiguous, real sample Gram in a single pass."""
    return (
        components in (1, 2)
        and _large_fp64_system(gram, weights)
        and len(gram) <= 46340
        and gram.shape == (len(weights) * components,) * 2
        and gram.is_contiguous()
        and not gram.is_neg()
        and has_triton()
    )


def large_factor_rows(n):
    """Additional real Gram sizes measured on Ada."""
    return 8192 < n <= 22528


def use_triangular_factors(device, n):
    """Use a single triangle for replicated factors, including variable Ada batch sizes."""
    return (
        (n % 128 == 0 or (3072 <= n <= 4096 and use_gram_reductions(device)))
        and (
            1792 <= n <= 8192
            or ((512 <= n < 1792 or large_factor_rows(n)) and use_gram_reductions(device))
        )
        and use_replicated_factors(device)
        and has_triton()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    )


def use_gram_products(device):
    """Use integer products only for eligible Ada factors after moment initialization."""
    return nvidia_arch(device) == (8, 9) and not _INITIAL_MOMENTS.get()


def use_wide_gram(matrix):
    """Wide real Jacobians with measured symmetric-product gains on Ada."""
    rows, width = matrix.shape
    return (
        matrix.is_cuda
        and 448 <= rows <= 3584
        and 65536 <= width <= matrix.stride(0) < 2**31
        and matrix.stride(1) == 1
        and matrix.dtype == torch.float64
        and not matrix.requires_grad
        and not matrix.is_neg()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.are_deterministic_algorithms_enabled()
        and use_gram_products(matrix.device)
    )


def wide_syrk_rows(matrix):
    """Keep full waves of 64 by 32 triangular tiles on 114-SM Ada."""
    n = len(matrix)
    if (
        960 <= n <= 1696
        and torch.cuda.get_device_properties(matrix.device).multi_processor_count == 114
    ):
        # Beyond each full wave, a short rectangular product avoids another long traversal.
        for rows in (928, 1152, 1312, 1472, 1632):
            if rows < n <= rows + (96 if rows <= 1152 else 64):
                return rows
    return n


def use_triton_gram_mix(psi, n, k):
    """The fused kernel uses signed int32 offsets into a dense (n*k)^2 matrix."""
    return (
        2 <= k <= 5
        and 1024 <= n * k <= 46340
        and psi.dtype == torch.float64
        and nvidia_arch(psi.device) in {(7, 0), (8, 9)}
        and has_triton()
        and not torch.are_deterministic_algorithms_enabled()
    )


def use_column_gram(psi, n, k):
    """Keep independent blocks for a smaller first-pivot solve on Ada."""
    return (
        3 <= k <= 5
        and n >= (1536 if k == 3 else 1024)
        and n * k <= 8192
        and not _INITIAL_MOMENTS.get()
        and nvidia_arch(psi.device) == (8, 9)
        and use_triton_gram_mix(psi, n, k)
    )


def use_gram_overlap(device):
    """Enable double-buffered async Gram tile reductions on qualified NVIDIA GPUs."""
    return nvidia_arch(device) == (8, 9)


def use_triton_transformer_norm(device, execution, *, reference=False):
    """Use fused normalization on Volta and for native FP64 inference on Ada."""
    arch = nvidia_arch(device)
    return (arch == (7, 0) or (reference and arch == (8, 9))) and use_nvidia_triton(
        device, execution
    )


def slater_adjoint_chunk(device, rows, max_rows):
    """Amortize Volta launches when the exact adjoint can fit a larger batch."""
    if rows > 256 and min(rows, 1024) <= max_rows and is_volta(device):
        return 1024
    return 256


def _small_complex_warp(width, count):
    return width <= 24 or (width <= 32 and count <= 128)


def use_warp_slogdet_shape(device, dtype, width, count):
    """Select measured factorization shapes before allocating a matrix tile."""
    if dtype == torch.complex128:
        if nvidia_arch(device) == (8, 9):
            return 3 <= width <= 16 and 1 <= count <= (2**31 - 1) // 2
        suitable = (
            width >= 1 and 1 <= count <= (2**31 - 1) // 2 and _small_complex_warp(width, count)
        ) or (1 <= width <= 64 and 256 <= count <= 2048)
    else:
        suitable = dtype == torch.float64 and 33 <= width <= 64 and 1 <= count <= (2**31 - 1) // 2
    return suitable and is_volta(device)


def use_warp_slogdet(matrix):
    """Dispatch eligible FP64 and complex128 inference batches."""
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


def use_panel_slogdet(matrix):
    if matrix.ndim < 2 or matrix.dtype != torch.float64:
        return False
    width = matrix.shape[-1]
    arch = nvidia_arch(matrix.device)
    count = matrix.numel() // max(1, width * width)
    suitable = (arch == (7, 0) and 65 <= width <= 128 and 128 <= count <= 4096) or (
        arch == (8, 9) and 65 <= width <= 96 and 128 <= count <= 512
    )
    return (
        suitable
        and matrix.shape[-2] == width
        and not (matrix.requires_grad or matrix.is_neg())
        and matrix.layout == torch.strided
        and (matrix.is_contiguous() or matrix.mT.is_contiguous())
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
    if arch in {(8, 0), (8, 9)}:
        supported = (matrix.dtype == torch.float64 and modern_fp64_lu_shape(n, count)) or (
            arch == (8, 9)
            and matrix.dtype == torch.complex128
            and 65 <= n <= 128
            and 128 <= count <= 512
        )
        return supported and (matrix.is_contiguous() or matrix.mT.is_contiguous()) and has_triton()
    return arch == (7, 0) and suitable and 1 <= count <= 2**31 - 1 and has_triton()


def use_triton_prefix_attention(device, execution, head_width, length):
    """A single FP64 attention tile per prefix and head on Volta."""
    return (
        head_width <= 32
        and length <= 128
        and use_nvidia_triton(device, execution)
        and is_volta(device)
    )


def use_triton_tree_attention(tokens, execution, width, heads):
    """Materialize shared ancestors for large FP64 inference batches."""
    rows, length = tokens.shape
    return (
        rows >= 1024
        and 9 <= length <= 33
        and 32 <= width <= 128
        and rows * length * (3 * width) < 2**31
        and width // heads <= 32
        and use_nvidia_triton(tokens.device, execution)
        and (
            is_volta(tokens.device)
            or (nvidia_arch(tokens.device) == (8, 9) and not _INITIAL_MOMENTS.get())
        )
    )


def use_native_tree_attention(qkv, links, positions):
    """Two half-warps cover the FP64 32-coordinate head on Ada."""
    return (
        qkv.shape[-1] == 32
        and 17 <= links.shape[1] <= 32
        and qkv.dtype == torch.float64
        and links.dtype == positions.dtype == torch.int32
        and nvidia_arch(qkv.device) == (8, 9)
        and all(
            t.is_contiguous() and not t.is_neg() and not t.requires_grad
            for t in (qkv, links, positions)
        )
        and qkv.data_ptr() % 16 == 0
    )


def use_triton_count_tree(device, execution, dims):
    """Use the measured small-alphabet FP64 tree kernels on Volta and Ada."""
    return (
        min(dims) >= 2
        and max(dims) <= 8
        and len(dims) <= 256
        and use_nvidia_triton(device, execution)
        and nvidia_arch(device) in {(7, 0), (8, 9)}
    )


def prefix_projection_rows(width, hidden):
    """Batch limit for warp GEMV. Larger projections use the PyTorch library path."""
    if width > 128 or hidden > 256:
        return 0
    return 512 if width <= 32 else 128
