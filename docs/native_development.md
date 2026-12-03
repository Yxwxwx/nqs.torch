# Optional CUDA operators

[简体中文](zh/native_development.md) · [Documentation](README.md)

The base package runs on CPU with standard PyTorch. On supported NVIDIA GPUs, install `nqs-torch[cuda]` or use the `cu126` extra for V100. Compiling and loading the optional native CUDA library additionally enables packed-configuration hash deduplication and specialized batched determinant kernels (`slogdet`).

## Building and loading the extension

Follow the [GPU installation instructions](../README.md#installation) first. Building requires a CUDA Toolkit and C++ compiler compatible with your PyTorch build, plus Ninja. Set `CUDA_HOME` if the toolkit is not on your default search path, and set `TORCH_CUDA_ARCH_LIST` to match your target GPU architecture (`7.0` for V100). All native sources are packaged in both wheels and source distributions.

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
- **Pivot parity and singular matrices.** The reduction reconstructs permutation parity from pivots and accumulates log magnitude and sign/phase without mutating the input matrices. Singular or exceptional matrices are rechecked in a private workspace; a singular matrix returns zero for sign/phase and $-\infty$ for `logabsdet`.

## Working on the C++/CUDA source

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` detects local PyTorch include paths and C++ ABI flags and writes `csrc/compile_commands.json`; rerun it after switching environments or CUDA toolkits. The default editor architecture is `sm_70`—pass `--cuda-arch sm_89` (or another SM target) to change it. C++ binding files can also be indexed in CPU-only environments.
