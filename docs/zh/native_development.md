# 可选 CUDA 算子

[English](../native_development.md) · [技术文档](README.md)

基础包可直接使用标准 PyTorch 在 CPU 上运行。在受支持的 NVIDIA GPU 上，安装 `nqs-torch[cuda]`（V100 使用 `nqs-torch[cu126]`）即可启用 Triton 核函数；进一步安装匹配的原生 wheel 或从源码编译 CUDA 扩展后，符合条件的批次还可启用位压缩组态哈希去重以及专用的批量 `slogdet` 行列式核函数。

## 安装预编译原生 wheel

`nqs-torch` 包含 Python API、Triton 核函数与 C++/CUDA 源码。安装 `0.1.1.dev1` wheelhouse 时，请使用 Linux x86-64 下的 CPython 3.12，并先从 CUDA 12.6 索引或已验证的运行时 wheelhouse 安装 `torch==2.14.1+cu126`。

| Extra | 原生包名 | 目标架构 |
| --- | --- | --- |
| `sm70` | `nqs-torch-kernels-legacy` | V100（SM70） |
| `sm80` 或 `sm89` | `nqs-torch-kernels-modern` | A100（SM80）与 RTX 4090 D（SM89） |

```bash
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-index --find-links ./wheelhouse --find-links ./runtime-wheelhouse \
  'nqs-torch[sm89]==0.1.1.dev1'
```

V100 请选用 `sm70`，A100 与 RTX 4090 D 选用 `sm80` 或 `sm89`。这些 extra 仅决定安装的依赖，不会改变默认的 reference 计算精度。首次调用符合条件的 CUDA 算子时，加载器会按 wheel manifest 核对核函数库、核心包版本及 glibc 兼容性，并按输入张量所在设备自动绑定算子；两套架构的原生 wheel 可以在同一匹配环境中共存。

## 从源码编译

请先完成 [GPU 安装](README.zh-CN.md#安装)。编译需要与当前 PyTorch 构建版本兼容的 CUDA Toolkit、C++ 编译器及 Ninja；若 `nvcc` 不在默认 `PATH` 中，请设置 `CUDA_HOME`。wheel 与源码分发包中均包含完整的原生源码。

### 构建架构专用 wheel

```bash
uv sync --locked --extra cu126 --group native
uv build --sdist --wheel --out-dir ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel legacy ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel modern ./wheelhouse
```

构建器需要 `nvcc`、`cuobjdump`、`readelf` 与兼容的宿主机编译器，可在纯 CPU 编译节点上执行。它会为 legacy 与 modern 使用独立构建目录，校验内嵌的 SM70 或 SM80/SM89 cubin，并将编译器版本、精确 Torch/CUDA ABI、ELF 依赖与校验和写入 manifest。生成的 wheel 带有 `linux_x86_64` 标签，安装环境须与构建时的 Torch/CUDA 版本一致；仓库 lock 文件将运行时依赖与本地构建的核函数 wheel 分开管理。

### 手动编译共享库

若需适配其他 PyTorch 版本，可直接编译并显式加载共享库（请将 `TORCH_CUDA_ARCH_LIST` 设为目标 GPU 架构，例如 V100 为 `7.0`）：

```bash
pip install ninja
MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=7.0 \
  python -m nqs_torch._native.build "$PWD/nqs_cuda.so"
```

在每个进程运行模型前加载一次共享库：

```python
import torch
from nqs_torch.linalg import slogdet

torch.ops.load_library("/absolute/path/to/nqs_cuda.so")
sign_or_phase, logabsdet = slogdet(matrices)
```

`slogdet` 接受形状为 `[..., n, n]` 的方阵张量。所有已注册算子均在调用方当前的 CUDA stream 上异步执行；无论自动分发选中原生核函数还是回退到 PyTorch，公开调用方式都完全一致。

## 算子分发与数值行为

- **压缩组态哈希去重。** 符合条件的位压缩占据态批次会使用比较完整键值的精确 GPU 哈希表，`local_energy` 仅解码唯一组态，再将结果还原回原始样本顺序。超出哈希表容量或不适用当前布局的输入会自动回退到排序去重。
- **A100 与 RTX 4090 D 上的分子 direct 估计器。** 在 A100 上，符合条件的分子 direct 估计器自动启用位压缩 Triton 连接生成与抽样；在 A100 与 RTX 4090 D 上，direct 估计器会限制稠密候选连接分块（tile）的大小，并在波函数求值前跨分块合并抽样得到的邻居组态。
- **V100 批量 `slogdet` 分发。** 加载扩展后，符合条件的实数 `float64` 推理批次按阶数自动分发：1–16 阶使用 PyTorch，33–64 阶连续布局使用 warp 并行主元 LU，17–32 与 65–128 阶使用 cuBLAS 批量 LU 搭配 Triton 归约。`complex128` 批次则根据阶数、批大小和内存布局在 warp LU 与 cuBLAS 之间选择。`torch.compile` 与需要求导（`requires_grad`）的调用一律走 PyTorch 路径。
- **A100 与 RTX 4090 D 批量 `slogdet` 分发。** 安装匹配的原生 wheel 后，阶数为 8–32、矩阵数为 128–4096 的连续实数 `float64` 推理批次会自动使用 cuBLAS 批量 LU 与 Triton 归约——该分发独立于当前波函数的精度策略。求导及其他形状沿用 PyTorch。
- **主元奇偶性与奇异矩阵。** 归约阶段根据主元置换还原符号奇偶性并累加对数模长与相位，过程中不会改写输入矩阵。奇异或数值异常矩阵会在私有工作区复核；对于奇异矩阵，行列式符号（或相位）返回 `0`，`logabsdet` 返回 $-\infty$。

## 参与 C++/CUDA 源码开发

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` 会自动探测本地 PyTorch 头文件路径与 C++ ABI 并生成 `csrc/compile_commands.json`；切换 Python 环境或 CUDA Toolkit 后请重新运行。编辑器索引默认目标为 `sm_70`，可通过 `--cuda-arch sm_89` 等参数切换至其他架构。纯 CPU 环境下也可正常索引 C++ 绑定代码。
