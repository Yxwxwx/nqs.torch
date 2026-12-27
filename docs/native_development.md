# Optional CUDA operators

[简体中文](zh/native_development.md) · [Documentation](README.md)

`nqs-torch` runs out of the box on CPU with standard PyTorch. On NVIDIA GPUs, installing `nqs-torch[cuda]` (or `nqs-torch[cu126]` on V100) activates Triton kernels; adding a prebuilt architecture wheel—or compiling the C++/CUDA extension from source—further unlocks GPU hash deduplication for bit-packed configurations and specialized batched `slogdet` kernels.

## Installing native wheels

`nqs-torch` ships the Python API, Triton kernels, and C++/CUDA sources together. For the `0.1.2` Linux x86-64 wheelhouse (CPython 3.12), install the validated `torch==2.14.1+cu126` runtime from the official CUDA 12.6 index or a local wheelhouse first:

| Extra | Native wheel | Target GPU architectures |
| --- | --- | --- |
| `sm70` | `nqs-torch-kernels-legacy` | NVIDIA V100 (SM70) |
| `sm80` or `sm89` | `nqs-torch-kernels-modern` | NVIDIA A100 (SM80) and RTX 4090 D (SM89) |

```bash
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-index --find-links ./wheelhouse --find-links ./runtime-wheelhouse \
  'nqs-torch[sm89]==0.1.2'
```

Choose `sm70` for V100 or `sm80` / `sm89` for A100 and RTX 4090 D. These extras leave default `float64` / `complex128` reference precision unchanged. On first eligible use, the lazy loader verifies the library checksum, installed core version, Torch/CUDA ABI, embedded SM cubins, and host `glibc` version against the wheel manifest before binding operators to the tensor's device. Both `legacy` and `modern` wheels can coexist in one environment.

## Building from source

Complete the [GPU installation](../README.md#installation) first. Source builds require Ninja plus a CUDA Toolkit and host C++ compiler compatible with your installed PyTorch build (set `CUDA_HOME` if `nvcc` is not on `PATH`). Native sources are included in both wheels and source distributions.

### Building architecture-specific wheels

```bash
uv sync --locked --extra cu126 --group native
uv build --sdist --wheel --out-dir ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel legacy ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel modern ./wheelhouse
```

The wheel builder uses `nvcc`, `cuobjdump`, `readelf`, and the host compiler (including on CPU-only build hosts). It isolates `legacy` (SM70) and `modern` (SM80/SM89) build trees, audits embedded cubins, and writes compiler versions, ABI metadata, ELF symbol versions, and SHA-256 checksums into the manifest.

### Manual shared-library build

To target a custom PyTorch/CUDA stack, build and load a standalone shared library directly (set `TORCH_CUDA_ARCH_LIST` for your GPU, e.g. `7.0` or `8.9`):

```bash
pip install ninja
MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=7.0 \
  python -m nqs_torch._native.build "$PWD/nqs_cuda.so"
```

```python
import torch
from nqs_torch.linalg import slogdet

torch.ops.load_library("/absolute/path/to/nqs_cuda.so")
sign_or_phase, logabsdet = slogdet(matrices)  # matrices: [..., n, n]
```

Registered operators execute asynchronously on the caller's active CUDA stream, and the public API stays identical whether dispatch selects a native kernel or falls back to PyTorch.

## Kernel dispatch and numerical guarantees

The modern wheel links cuSOLVER. On RTX 4090 D, the optional block solve in [excited-state MinSR](excited_states.md) can call `cusolverDnDpotri` on a private column-major FP64 Cholesky factor. If any rank lacks the binding, all ranks use a triangular solve and a symmetric product. A request for more than two blocks of workspace triggers the dense retry.

- **Real MinSR feature Grams on V100 and RTX 4090 D.** When every replica has matching native support, large aligned batches can use cuBLAS SYRK on row-strided FP64 activations and sensitivities. A Triton update reads only the initialized lower triangles and accumulates both halves of the Gram before centering or projection. This needs at most the same two square work matrices as the ordinary products. Deterministic mode, sharded tiles, complex components and unsupported shapes keep the PyTorch path. Floating-point summation order can differ between cuBLAS algorithms.
- **Exact bit-packed configuration deduplication.** Eligible bit-packed occupation batches deduplicate targets through an exact full-key GPU hash table so `local_energy` and `apply_operator` decode and evaluate only unique configurations before reducing back into original sample order (out-of-range inputs fall back to sorting).
- **Direct molecular estimator tiling (A100 & RTX 4090 D).** A100 runs packed Triton connection generation and sampling on eligible molecular `direct` workloads; both A100 and RTX 4090 D bound dense candidate tiles and merge sampled neighbors across tiles prior to wavefunction evaluation.
- **Batched `slogdet` on V100 (SM70).** Eligible real `float64` inference batches select PyTorch for orders 1–16, warp-parallel pivoted LU for contiguous orders 33–64, multi-warp panel LU or cuBLAS batched LU + Triton reduction for larger orders (up to 128), and order/layout-aware warp LU or cuBLAS LU for `complex128`.
- **Batched `slogdet` on A100 (SM80) & RTX 4090 D (SM89).** Contiguous real `float64` inference batches of order 8–32 (128–4096 matrices) and large multi-warp panel-LU shapes—as well as qualified large `complex128` batches on RTX 4090 D—dispatch to native LU / cuBLAS batched LU with a Triton log-magnitude and phase reduction independently of the active `PrecisionPolicy`. Differentiable (`requires_grad`) and `torch.compile` calls always use PyTorch.
- **Pivot parity and singular matrices.** Reductions reconstruct permutation parity from LU pivots without mutating input tensors. Singular or exceptional matrices are rechecked in a private workspace, returning `0` for sign/phase and $-\infty$ for `logabsdet`.

## Developing C++/CUDA sources

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` probes local PyTorch include paths and C++ ABI flags to write `csrc/compile_commands.json` (defaulting to `sm_70`; pass `--cuda-arch sm_89` to change target SM). Re-run after switching virtual environments or CUDA toolkits.
