# Optional CUDA operators

[简体中文](zh/native_development.md) · [Documentation](README.md)

`nqs-torch` runs out of the box on CPU with standard PyTorch. On NVIDIA GPUs, installing `nqs-torch[cuda]` (or `nqs-torch[cu126]` on V100) activates Triton kernels; adding a prebuilt architecture wheel—or compiling the C++/CUDA extension from source—further unlocks GPU hash deduplication for bit-packed configurations, cuBLAS/cuSOLVER Gram acceleration, and specialized batched `slogdet` kernels.

## Installing native wheels

`nqs-torch` ships the Python API, Triton kernels, and C++/CUDA sources together. For the `0.1.3` Linux x86-64 wheelhouse (CPython 3.12), install the validated `torch==2.14.1+cu126` runtime from the official CUDA 12.6 index or a local wheelhouse first:

| Extra | Native wheel | Target GPU architectures |
| --- | --- | --- |
| `sm70` | `nqs-torch-kernels-legacy` | NVIDIA V100 (SM70) |
| `sm80` or `sm89` | `nqs-torch-kernels-modern` | NVIDIA A100 (SM80) and RTX 4090 D (SM89) |

```bash
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-index --find-links ./wheelhouse --find-links ./runtime-wheelhouse \
  'nqs-torch[sm89]==0.1.3'
```

Choose `sm70` for V100 or `sm80` / `sm89` for A100 and RTX 4090 D. These extras leave default `float64` / `complex128` reference precision unchanged. On first eligible use, the lazy loader verifies the library checksum, installed core version, Torch/CUDA ABI, embedded SM cubins, and host `glibc` version against the wheel manifest before binding operators to the tensor's device. Both `legacy` and `modern` wheels can coexist in one environment.

## Verify the device and native wheel

Select the worker's CUDA device first and run the check before graph capture. Calling `runtime_info()` checks the CPU without initializing CUDA.

```python
from nqs_torch.runtime import runtime_info

print(runtime_info("cuda"))
```

A `native_status` of `loaded` means the wheel passed verification and loaded. The report explains missing wheels, unsupported targets and manifest mismatches. `triton_available` indicates package discovery. Each operation still selects kernels by shape, dtype and precision policy. The wheel status excludes manually loaded shared libraries.

In a local two-GPU Slurm allocation, `bash tools/run.sbatch 2 tools/check_env.py --require-native` checks the wheel on each worker and fails if either cannot load it.

## Running regression checks

From the checkout, prepare the locked development environment and put Pyright on PATH.
Select local Slurm partitions with the scheduler's environment variables.
Keep the source tree unchanged until the checks finish.

For regular development use `SBATCH_PARTITION=cpu bash tools/check_suite.sh unit`.
This runs the default `pytest` selection in `tests/unit/`. Keep these small CPU
checks within 170 collected cases after parameter expansion and 46 test files.
Place workflow, optional dependency, device and multi-process regressions in
`tests/regression/`. Both suites use the reference problems in `tests/_fixtures/`.

Before a release run all three commands below. The static check covers the lockfile,
Ruff, project-wide Pyright and the type completeness of the public package in `src/`.
It excludes third-party internals from the completeness score. The CPU and GPU
launchers select from the entire `tests/` tree, including every unit test.

```bash
bash tools/check_suite.sh static
SBATCH_PARTITION=cpu bash tools/check_suite.sh cpu
SBATCH_PARTITION=gpu bash tools/check_suite.sh gpu-native
```

The CPU command runs the serial tests followed by four Gloo workers. The GPU command verifies
the optional wheel on both devices, splits independent GPU tests and then runs distributed
tests on two NCCL workers. Use `gpu` to permit a portable installation. The launcher waits
for each job, returns nonzero on failure and prints job IDs for the reports under `logs/`.
Compare [update throughput](logging.md#measuring-update-throughput) separately.

## Building from source

Complete the [GPU installation](../README.md#installation) first. Source builds require Ninja plus a CUDA Toolkit and host C++ compiler compatible with your installed PyTorch build (set `CUDA_HOME` if `nvcc` is not on `PATH`). Native sources are included in both wheels and source distributions.

### Building architecture-specific wheels

```bash
uv sync --locked --extra cu126 --group native
uv build --sdist --wheel --out-dir ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel legacy ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel modern ./wheelhouse
```

The wheel builder isolates `legacy` (SM70) and `modern` (SM80/SM89) build trees, audits embedded cubins via `cuobjdump` and `readelf`, and writes compiler versions, ABI metadata, ELF symbol versions, and SHA-256 checksums into the manifest.

This checkout excludes native wheels from the uv lock so the source tree can build them. When installing locally built wheels from inside the checkout, use `uv --no-config pip install` with the target interpreter and the matching wheel files. Otherwise uv can silently skip the native package. Verify `runtime_info("cuda")["native_status"] == "loaded"` on each target GPU.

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
matrices = torch.randn(128, 16, 16, device="cuda", dtype=torch.float64)
sign_or_phase, logabsdet = slogdet(matrices)
```

Registered operators execute asynchronously on the caller's active CUDA stream, and the public API stays identical whether dispatch selects a native kernel or falls back to PyTorch.

## Kernel dispatch and numerical guarantees

- **cuBLAS SYRK & cuSOLVER Gram helpers.** On V100 and RTX 4090 D, large aligned real `float64` `MinSR` batches use cuBLAS SYRK + Triton triangular accumulation without extra square work buffers, and RTX 4090 D multi-state block `MinSR` solves can invoke `cusolverDnDpotri` on private column-major FP64 Cholesky factors (falling back cleanly to triangular solves when unavailable). The modern wheel also supplies a single-block FP64 Cholesky kernel for eligible RTX 4090 D shapes. It factors up to 64 rows per diagonal tile in the lower triangle of a private workspace.
- **Exact bit-packed configuration deduplication.** Eligible bit-packed occupation batches deduplicate targets through an exact full-key GPU hash table so `local_energy` and `apply_operator` decode and evaluate only unique configurations before reducing back into sample order.
- **Direct molecular estimator tiling (A100 & RTX 4090 D).** Bounds dense candidate tiles and merges sampled neighbors across tiles prior to wavefunction evaluation.
- **Batched `slogdet` (SM70, SM80, SM89).** Dispatches non-differentiable `float64` and `complex128` batches across PyTorch, warp-parallel / multi-warp panel pivoted LU, and cuBLAS batched LU + Triton log-magnitude/phase reduction by matrix order and batch size. Singular matrices are rechecked in a private workspace, returning `0` for sign/phase and $-\infty$ for `logabsdet`; `requires_grad` and `torch.compile` calls always use PyTorch.

## Developing C++/CUDA sources

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` probes local PyTorch include paths and C++ ABI flags to write `csrc/compile_commands.json` (defaulting to `sm_70`; pass `--cuda-arch sm_89` to change target SM).

---

Related: [Wavefunction compute precision](precision.md) · [Memory budgets](memory.md) · [Documentation](README.md)
