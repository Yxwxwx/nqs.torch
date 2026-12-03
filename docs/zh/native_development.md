# 可选 CUDA 算子

[English](../native_development.md) · [技术文档](README.md)

基础包可直接使用标准 PyTorch 在 CPU 上运行。在受支持的 NVIDIA GPU 上，安装 `nqs-torch[cuda]` 即可启用 Triton 核函数，V100 使用 `cu126` extra；进一步编译并加载可选的原生 CUDA 扩展后，符合条件的批次还可启用压缩组态哈希去重以及专用的批量行列式核函数（`slogdet`）。

## 编译与加载扩展

先完成 [GPU 安装](README.zh-CN.md#安装)。编译需要与当前 PyTorch 构建版本兼容的 CUDA Toolkit、C++ 编译器以及 Ninja。若 Toolkit 不在默认搜索路径中，请设置 `CUDA_HOME`；同时根据目标 GPU 架构设置 `TORCH_CUDA_ARCH_LIST`（例如 V100 对应 `7.0`）。wheel 与源码分发包中均包含完整的原生源码。

```bash
pip install ninja
MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=7.0 \
  python -m nqs_torch._native.build "$PWD/nqs_cuda.so"
```

在每个进程运行模型前加载一次编译好的共享库：

```python
import torch
from nqs_torch.linalg import slogdet

torch.ops.load_library("/absolute/path/to/nqs_cuda.so")
sign_or_phase, logabsdet = slogdet(matrices)
```

`slogdet` 接受形状为 `[..., n, n]` 的方阵张量。所有已注册算子均在调用方当前的 CUDA stream 上异步执行；无论自动分发选中原生核函数还是回退到 PyTorch，公开调用方式都完全一致。

## 算子分发与数值行为

- **压缩组态哈希去重。** 符合条件的位压缩占据态批次会使用比较完整键值的精确 GPU 哈希表，`local_energy` 仅解码唯一组态，再将结果还原回原始样本顺序。超出哈希表容量或不适用当前布局的输入会自动回退到排序去重。
- **V100 批量 `slogdet` 分发。** 加载扩展后，符合条件的实数 `float64` 推理批次按阶数自动分发：1–16 阶使用 PyTorch，33–64 阶连续布局使用 warp 并行主元 LU，17–32 与 65–128 阶使用 cuBLAS 批量 LU 搭配 Triton 归约。`complex128` 批次则根据阶数、批大小和内存布局在 warp LU 与 cuBLAS 之间选择。`torch.compile` 与需要求导（`requires_grad`）的调用一律走 PyTorch 路径。
- **主元奇偶性与奇异矩阵。** 归约阶段根据主元置换还原符号奇偶性并累加对数模长与相位，过程中不会改写输入矩阵。奇异或数值异常矩阵会在私有工作区复核；对于奇异矩阵，行列式符号（或相位）返回 `0`，`logabsdet` 返回 $-\infty$。

## 参与 C++/CUDA 源码开发

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` 会自动探测本地 PyTorch 头文件路径与 C++ ABI 并生成 `csrc/compile_commands.json`；切换 Python 环境或 CUDA Toolkit 后请重新运行。编辑器索引默认目标为 `sm_70`，可通过 `--cuda-arch sm_89` 等参数切换至其他架构。纯 CPU 环境下也可正常索引 C++ 绑定代码。
