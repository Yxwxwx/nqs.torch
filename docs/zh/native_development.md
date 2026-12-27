# 可选 CUDA 算子

[English](../native_development.md) · [技术文档](README.md)

`nqs-torch` 基础包可直接使用标准 PyTorch 在 CPU 上运行。在 NVIDIA GPU 上安装 `nqs-torch[cuda]`（V100 使用 `nqs-torch[cu126]`）即可启用 Triton 核函数；进一步安装匹配的预编译原生 wheel 或从源码编译 C++/CUDA 扩展后，符合条件的批次还会自动启用位压缩组态 GPU 哈希去重与专用批量 `slogdet` 行列式算子。

## 安装预编译原生 wheel

`nqs-torch` 同时打包了 Python API、Triton 核函数与 C++/CUDA 源码。安装 `0.1.2` Linux x86-64 wheelhouse（CPython 3.12）时，请先从官方 CUDA 12.6 索引或本地已验证运行时目录安装 `torch==2.14.1+cu126`：

| Extra | 原生包名 | 目标 GPU 架构 |
| --- | --- | --- |
| `sm70` | `nqs-torch-kernels-legacy` | NVIDIA V100（SM70） |
| `sm80` 或 `sm89` | `nqs-torch-kernels-modern` | NVIDIA A100（SM80）与 RTX 4090 D（SM89） |

```bash
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-index --find-links ./wheelhouse --find-links ./runtime-wheelhouse \
  'nqs-torch[sm89]==0.1.2'
```

V100 选用 `sm70`，A100 与 RTX 4090 D 选用 `sm80` 或 `sm89`。这些 extra 不会改变默认的 `float64` / `complex128` 参考精度。首次触发符合条件的算子时，惰性加载器会对照 wheel manifest 校验动态库 SHA-256、核心包版本、Torch/CUDA ABI、内嵌 SM cubin 及宿主机 `glibc` 版本，再绑定至输入张量所在设备；`legacy` 与 `modern` 两套 wheel 可在同一环境共存。

## 从源码编译

请先完成 [GPU 安装](README.zh-CN.md#安装)。源码编译需要 Ninja 以及与当前 PyTorch 构建匹配的 CUDA Toolkit 和 C++ 编译器（若 `nvcc` 不在 `PATH` 中，请设置 `CUDA_HOME`）。wheel 与源码分发包均内置完整原生源码。

### 构建架构专用 wheel

```bash
uv sync --locked --extra cu126 --group native
uv build --sdist --wheel --out-dir ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel legacy ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel modern ./wheelhouse
```

构建器调用 `nvcc`、`cuobjdump`、`readelf` 与宿主机编译器（可在纯 CPU 编译节点上运行），隔离 `legacy`（SM70）与 `modern`（SM80/SM89）构建目录，核验内嵌 cubin，并将编译器版本、ABI 元数据、ELF 符号版本与校验和写入 manifest。

### 手动编译独立共享库

若需适配自定义 PyTorch / CUDA 版本，可直接编译并加载独立共享库（按目标 GPU 设置 `TORCH_CUDA_ARCH_LIST`，如 `7.0` 或 `8.9`）：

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

所有已注册算子均在调用方当前 CUDA stream 上异步执行；无论自动派发选中原生算子还是回退至 PyTorch，公开接口保持完全一致。

## 算子派发与数值保证

现代架构的 wheel 链接 cuSOLVER。在 RTX 4090 D 上，[激发态 MinSR](excited_states.md) 的分块求解可调用 `cusolverDnDpotri` 处理内部独占的列主序 FP64 Cholesky 因子。任何进程缺少绑定时，所有进程统一使用三角求解与对称矩阵乘法。临时空间请求超过两个分块缓冲区时统一回到稠密求解。

- **V100 和 RTX 4090 D 上的实数 MinSR 特征 Gram 矩阵。** 当所有副本都具备所需原生算子时，对齐的大批量可用 cuBLAS SYRK 计算 FP64 激活值和灵敏度的行内积，允许行间存在间隔。Triton 只读取已经写入的下三角，在中心化或投影前同时累加上下三角。与常规乘法一样，临时方阵最多两个。确定性模式、分片分块、复数分量和未覆盖的形状沿用 PyTorch 路径。不同 cuBLAS 算法的浮点累加顺序可能有差异。
- **位压缩组态精确哈希去重。** 符合条件的位压缩占据态批次通过比较完整键值的 GPU 哈希表去重，使 `local_energy` 与 `apply_operator` 仅解码并评估唯一目标组态，再严格按原样本顺序归约（超出哈希表容量或不适用的布局自动回退至排序去重）。
- **A100 与 RTX 4090 D 分子 `direct` 分块归并。** A100 对符合条件的分子 `direct` 估计启用位压缩 Triton 连接生成与抽样；A100 与 RTX 4090 D 均约束稠密候选连接分块大小，并在调用波函数前跨分块合并抽样邻居。
- **V100（SM70）批量 `slogdet` 派发。** 实数 `float64` 推理批次按阶数自动派发：1–16 阶走 PyTorch，33–64 阶连续布局走 warp 并行主元 LU，更大阶数（至 128 阶）在多 warp 面板 LU 与 cuBLAS 批量 LU + Triton 归约间选择；`complex128` 按阶数、批量与内存布局在 warp LU 与 cuBLAS 间择优。
- **A100（SM80）与 RTX 4090 D（SM89）批量 `slogdet` 派发。** 8–32 阶（128–4096 矩阵）连续实数 `float64` 推理批次、大阶多 warp 面板 LU 形状以及 RTX 4090 D 上符合条件的大阶 `complex128` 批次，会自动派发至原生 LU 或 cuBLAS 批量 LU + Triton 对数模长/相位归约（独立于当前 `PrecisionPolicy`）。凡需自动求导（`requires_grad`）或处于 `torch.compile` 中的调用一律走 PyTorch 路径。
- **主元奇偶性与奇异矩阵复核。** 归约核函数从主元置换恢复严格符号奇偶性，不改写输入矩阵；奇异或数值异常矩阵在私有工作区复核，奇异矩阵返回符号/相位 `0` 与 `logabsdet = -inf`。

## 参与 C++/CUDA 源码开发

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` 自动探测本地 PyTorch 头文件路径与 C++ ABI 并生成 `csrc/compile_commands.json`（默认目标 `sm_70`，可通过 `--cuda-arch sm_89` 切换）；切换环境或 CUDA Toolkit 后请重新生成。
