# Optional CUDA operators

[简体中文](zh/native_development.md) · [Documentation](README.md)

The base package runs on CPU with standard PyTorch. On supported NVIDIA GPUs, install `nqs-torch[cuda]` or use the `cu126` extra for V100. Compiling and loading the optional native CUDA library additionally enables packed-configuration hash deduplication and specialized batched determinant kernels (`slogdet`).

## Installing native wheels

`nqs-torch` contains the Python API, Triton kernels and native build sources. For the `0.1.1.dev1` wheelhouse, use CPython 3.12 on Linux x86-64 and install PyTorch `2.14.1+cu126` from the CUDA 12.6 index or the verified runtime wheelhouse.

| Extra | Native distribution | Images |
| --- | --- | --- |
| `sm70` | `nqs-torch-kernels-legacy` | V100 (SM70) |
| `sm80` or `sm89` | `nqs-torch-kernels-modern` | A100 (SM80) and RTX 4090 D (SM89) |

```bash
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-index --find-links ./wheelhouse --find-links ./runtime-wheelhouse \
  'nqs-torch[sm89]==0.1.1.dev1'
```

Use `sm70` for V100. These extras select dependencies and retain the default reference precision. The resolver checks the library and installed core against the artifact manifest on first eligible use. CUDA operators use the input tensor's device, including in a process with both wheel families installed. Automatic A100 dispatch uses PyTorch and supports opt-in mixed precision for qualified wavefunction regions. The SM80 image has passed explicit packed-key and complex128 determinant smoke tests.

## Building and loading the extension

Follow the [GPU installation instructions](../README.md#installation) first. Building requires a CUDA Toolkit and C++ compiler compatible with your PyTorch build, plus Ninja. Set `CUDA_HOME` if the toolkit is not on your default search path, and set `TORCH_CUDA_ARCH_LIST` to match your target GPU architecture (`7.0` for V100). All native sources are packaged in both wheels and source distributions.

```bash
uv sync --locked --extra cu126 --group native
uv build --sdist --wheel --out-dir ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel legacy ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel modern ./wheelhouse
```

The release builder needs `nvcc`, `cuobjdump`, `readelf` and a compatible host compiler. Run it on a CPU build host if desired. It uses separate build directories and verifies SM70 or both SM80 and SM89 cubins. The manifest records the compiler, exact Torch/CUDA ABI, ELF dependencies and checksums. The local wheels carry the `linux_x86_64` tag. The resolver checks the required glibc version from the manifest before loading the library. Keep the same Torch/CUDA build at installation time. The source checkout lock exports runtime dependencies separately from locally built kernel wheels.

For manual builds against a different PyTorch stack, build and load a shared library explicitly.

```bash
pip install ninja
MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=7.0 \
  python -m nqs_torch._native.build "$PWD/nqs_cuda.so"
```

Load the compiled shared library once per process before running models:

```python
import torch
from nqs_torch.linalg import slogdet

torch.ops.load_library("/absolute/path/to/nqs_cuda.so")
sign_or_phase, logabsdet = slogdet(matrices)
```

`slogdet` accepts square matrices of shape `[..., n, n]`. All registered custom operators run asynchronously on the caller's current CUDA stream, and the public API stays identical whether dispatch picks a native kernel or falls back to PyTorch.

## Kernel dispatch and numerical behavior

- **Packed-configuration deduplication.** Eligible bit-packed occupation batches use an exact GPU hash table comparing full keys so `local_energy` decodes only unique configurations and reduces results back into the original sample order. Inputs outside the hash-table limits or on unsupported layouts fall back to sorting.
- **Batched `slogdet` on V100.** With the extension loaded, eligible real `float64` inference batches dispatch to PyTorch for matrix orders 1–16, warp-parallel pivoted LU for contiguous orders 33–64, and cuBLAS batched LU followed by a Triton reduction for orders 17–32 and 65–128. `complex128` batches choose between warp LU and cuBLAS based on order, batch size, and memory layout. `torch.compile` and differentiable (`requires_grad`) paths always use PyTorch.
- **Batched `slogdet` on RTX 4090 D.** Contiguous real FP64 inference batches with orders 8–32 and 128–4096 matrices use batched cuBLAS LU and a Triton reduction when the native wheel is available. Differentiable calls and other Ada shapes use PyTorch.
- **Pivot parity and singular matrices.** The reduction reconstructs permutation parity from pivots and accumulates log magnitude and sign/phase without mutating the input matrices. Singular or exceptional matrices are rechecked in a private workspace; a singular matrix returns zero for sign/phase and $-\infty$ for `logabsdet`.

## Working on the C++/CUDA source

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` detects local PyTorch include paths and C++ ABI flags and writes `csrc/compile_commands.json`; rerun it after switching environments or CUDA toolkits. The default editor architecture is `sm_70`—pass `--cuda-arch sm_89` (or another SM target) to change it. C++ binding files can also be indexed in CPU-only environments.
