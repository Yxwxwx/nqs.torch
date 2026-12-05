# Optional CUDA operators

[简体中文](zh/native_development.md) · [Documentation](README.md)

The base package runs on CPU with standard PyTorch. On supported NVIDIA GPUs, installing `nqs-torch[cuda]` (or `nqs-torch[cu126]` on V100) enables Triton kernels. Installing a matching native wheel—or compiling the CUDA extension from source—adds GPU hash deduplication for bit-packed configurations and specialized batched `slogdet` kernels.

## Installing native wheels

`nqs-torch` bundles the Python API, Triton kernels, and C++/CUDA sources. For the `0.1.1.dev1` wheelhouse, use CPython 3.12 on Linux x86-64 with PyTorch `2.14.1+cu126` from the CUDA 12.6 index or a verified runtime wheelhouse.

| Extra | Native wheel | Target architectures |
| --- | --- | --- |
| `sm70` | `nqs-torch-kernels-legacy` | V100 (SM70) |
| `sm80` or `sm89` | `nqs-torch-kernels-modern` | A100 (SM80) and RTX 4090 D (SM89) |

```bash
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-index --find-links ./wheelhouse --find-links ./runtime-wheelhouse \
  'nqs-torch[sm89]==0.1.1.dev1'
```

Select `sm70` for V100 or `sm80` / `sm89` for A100 and RTX 4090 D. These extras only manage package dependencies and leave the default reference precision unchanged. On the first eligible call, the loader validates the kernel library and installed core version against the wheel manifest (including glibc compatibility) before binding operators to the input tensor's device. Both wheel families can coexist in the same environment.

## Building from source

Complete the [GPU installation](../README.md#installation) first. Building requires a CUDA Toolkit and host C++ compiler matching your PyTorch build, plus Ninja. Set `CUDA_HOME` if `nvcc` is not on your default `PATH`. Native sources are packaged in both wheels and source distributions.

### Building architecture-specific wheels

```bash
uv sync --locked --extra cu126 --group native
uv build --sdist --wheel --out-dir ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel legacy ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel modern ./wheelhouse
```

The wheel builder requires `nvcc`, `cuobjdump`, `readelf`, and a compatible host compiler, and can run on a CPU build host. It isolates legacy and modern build directories, verifies the embedded SM70 or SM80/SM89 cubins, and records compiler versions, exact Torch/CUDA ABI, ELF dependencies, and checksums in the wheel manifest. Built wheels carry the `linux_x86_64` tag and must be installed against the matching Torch/CUDA build; the repository lockfile tracks runtime dependencies separately from locally built kernel wheels.

### Manual shared-library build

When targeting a different PyTorch stack, compile and load a standalone shared library directly (adjust `TORCH_CUDA_ARCH_LIST` to your GPU, e.g. `7.0` for V100):

```bash
pip install ninja
MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=7.0 \
  python -m nqs_torch._native.build "$PWD/nqs_cuda.so"
```

Load the shared library once per process before running models:

```python
import torch
from nqs_torch.linalg import slogdet

torch.ops.load_library("/absolute/path/to/nqs_cuda.so")
sign_or_phase, logabsdet = slogdet(matrices)
```

`slogdet` accepts square matrices of shape `[..., n, n]`. All registered operators execute asynchronously on the caller's current CUDA stream, and the public API stays identical whether dispatch picks a native kernel or falls back to PyTorch.

## Kernel dispatch and numerical behavior

- **Packed-configuration deduplication.** Eligible bit-packed occupation batches use an exact GPU hash table comparing full keys so `local_energy` decodes only unique configurations and reduces results back into the original sample order. Inputs outside hash-table limits or on unsupported layouts fall back to sorting.
- **Direct molecular estimator on A100 and RTX 4090 D.** On A100, eligible molecular direct estimators run packed Triton connection generation and sampling. On both A100 and RTX 4090 D, the direct estimator bounds the dense candidate tile and merges sampled neighbors across tiles before wavefunction evaluation.
- **Batched `slogdet` on V100.** With the extension loaded, eligible real `float64` inference batches use PyTorch for matrix orders 1–16, warp-parallel pivoted LU for contiguous orders 33–64, and cuBLAS batched LU with a Triton reduction for orders 17–32 and 65–128. `complex128` batches choose between warp LU and cuBLAS based on order, batch size, and layout. `torch.compile` and differentiable (`requires_grad`) calls always use PyTorch.
- **Batched `slogdet` on A100 and RTX 4090 D.** When the matching native wheel is available, contiguous real `float64` inference batches of order 8–32 with 128–4096 matrices use cuBLAS batched LU and a Triton reduction—independently of the active wavefunction precision policy. Differentiable calls and other shapes use PyTorch.
- **Pivot parity and singular matrices.** The reduction reconstructs permutation parity from pivots and accumulates log magnitude and sign/phase without mutating the input matrices. Singular or exceptional matrices are rechecked in a private workspace; a singular matrix returns zero for sign/phase and $-\infty$ for `logabsdet`.

## Working on the C++/CUDA source

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` detects local PyTorch include paths and C++ ABI flags and generates `csrc/compile_commands.json`; rerun it after switching environments or CUDA toolkits. The default editor target is `sm_70`—pass `--cuda-arch sm_89` (or another SM target) to change it. C++ binding files can also be indexed in CPU-only environments.
