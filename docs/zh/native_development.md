# 可选 CUDA 算子

[English](../native_development.md) · [技术文档](README.md)

`nqs-torch` 仅依赖标准 PyTorch 即可在 CPU 上开箱运行。在 NVIDIA GPU 上，安装 `nqs-torch[cuda]`（或 V100 上的 `nqs-torch[cu126]`）可启用 Triton 内核；进一步安装对应架构的预编译原生 wheel（或从源码编译 C++/CUDA 扩展）则可解锁位压缩构型 GPU 哈希去重、cuBLAS/cuSOLVER Gram 加速以及专用批量 `slogdet` 行列式算子。

## 安装预编译原生 wheel

`nqs-torch` 将 Python API、Triton 内核与 C++/CUDA 源码一同分发。使用 `0.2.0` Linux x86-64 wheelhouse（CPython 3.12）时，请先从官方 CUDA 12.6 索引或本地 wheelhouse 安装经过验证的 `torch==2.14.1+cu126` 运行时：

| Extra | 原生算子 wheel | 目标 GPU 架构 |
| --- | --- | --- |
| `sm70` | `nqs-torch-kernels-legacy` | NVIDIA V100 (SM70) |
| `sm80` 或 `sm89` | `nqs-torch-kernels-modern` | NVIDIA A100 (SM80) 与 RTX 4090 D (SM89) |

```bash
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-index --find-links ./wheelhouse --find-links ./runtime-wheelhouse \
  'nqs-torch[sm89]==0.2.0'
```

V100 选用 `sm70`，A100 与 RTX 4090 D 选用 `sm80` / `sm89`。原生算子保持默认的 `float64` / `complex128` 参考精度不变。首次命中加速条件时，惰性加载器会对照 wheel 清单严格校验动态库 SHA-256 校验和、核心包版本、Torch/CUDA ABI、内嵌 SM cubin 与宿主机 `glibc` 版本，随后绑定到张量所在设备。`legacy` 与 `modern` 两个 wheel 可在同一环境中并存。

## 核对实际设备与原生扩展

先在每个进程选好 CUDA 设备，在图捕获之前执行以下检查。只检查 CPU 时使用 `runtime_info()`，不会初始化 CUDA。

```python
from nqs_torch.runtime import runtime_info

print(runtime_info("cuda"))
```

`native_status` 为 `loaded` 表示对应的 wheel 已通过校验并加载。缺包、目标架构不支持或清单不兼容时，返回具体原因。`triton_available` 表示可找到 Triton 包。每次计算仍按形状、类型与精度策略选择内核。手工加载的动态库不计入 wheel 状态。

在本地 Slurm 双卡分配内运行 `bash tools/run.sbatch 2 tools/check_env.py --require-native` 可逐进程检查 wheel，任一卡加载失败时以非零状态退出。

## 回归检查

在仓库根目录使用锁定的开发环境，并确保 PATH 中包含 Pyright。
通过 Slurm 环境变量选择本地分区。检查结束前请保持源码不变。

日常开发运行 `SBATCH_PARTITION=cpu bash tools/check_suite.sh unit`。它按 `pytest` 的默认
范围运行 `tests/unit/` 下的小型 CPU 测试。参数展开后最多收集 170 项，测试文件最多
46 个。端到端流程、可选依赖、设备和多进程回归放在 `tests/regression/`。两套测试
共用 `tests/_fixtures/` 中的参照体系。

发布前执行以下三条命令。静态检查包含锁文件、Ruff、全仓 Pyright 和 `src/` 下公共
接口的类型完整性。完整性评分排除第三方库的内部类型。CPU 和 GPU 启动器从完整的
`tests/` 目录中选取用例，覆盖所有单元测试。

```bash
bash tools/check_suite.sh static
SBATCH_PARTITION=cpu bash tools/check_suite.sh cpu
SBATCH_PARTITION=gpu bash tools/check_suite.sh gpu-native
```

CPU 命令依次执行单进程测试和四进程 Gloo 测试。GPU 命令先验证两卡原生扩展并分片执行
独立 GPU 测试，再用两个 NCCL 进程运行分布式测试。若允许缺少原生扩展，用 `gpu`。
启动器会等待每项作业结束，失败时返回非零状态，在终端列出对应 `logs/` 日志的作业号。
[训练更新吞吐量](logging.md#训练更新吞吐量) 单独比较。

## 从源码编译

请先完成 [GPU 环境安装](README.zh-CN.md#安装)。源码编译需要 Ninja 以及与当前已安装 PyTorch 匹配的 CUDA Toolkit 和宿主机 C++ 编译器（若 `nvcc` 不在 `PATH` 中请设置 `CUDA_HOME`）。

### 构建分架构原生 wheel

```bash
uv sync --locked --extra cu126 --group native
uv build --sdist --wheel --out-dir ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel legacy ./wheelhouse
uv run --no-sync python -m nqs_torch._native.build --wheel modern ./wheelhouse
```

构建器将 `legacy`（SM70）与 `modern`（SM80/SM89）编译目录完全隔离，通过 `cuobjdump` 与 `readelf` 审计内嵌 cubin 与 ELF 符号版本，并将编译器信息、ABI 元数据与 SHA-256 摘要写入清单。

为支持从源码构建，仓库的 uv 锁定配置排除了原生 wheel。在仓库内安装本地构建的包时，请用 `uv --no-config pip install` 指定目标解释器和匹配的 wheel 文件，避免 uv 静默跳过原生扩展。安装后在每张目标卡上确认 `runtime_info("cuda")["native_status"] == "loaded"`。

### 手动编译独立共享库

针对自定义 PyTorch/CUDA 环境，可直接编译并加载独立 `.so` 共享库（按目标显卡设置 `TORCH_CUDA_ARCH_LIST`，如 `7.0` 或 `8.9`）：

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

注册算子在调用方当前活跃 CUDA 流上异步执行；无论自动派发选择原生内核还是回退 PyTorch，公开 API 行为完全一致。

## 算子派发与数值保证

- **cuBLAS SYRK 与 cuSOLVER Gram 加速。** 在 V100 与 RTX 4090 D 上，大规模对齐实数 `float64` `MinSR` 批次通过 cuBLAS SYRK + Triton 三角累加构造特征 Gram 而无需额外方阵工作区；RTX 4090 D 多态分块 `MinSR` 还可在私有列主序 FP64 Cholesky 因子上调用 `cusolverDnDpotri`（不可用时自动回退三角求解）。 现代版扩展还包含单线程块的 FP64 Cholesky 分解，仅在 RTX 4090 D 的适用形状上自动启用。每个对角块最多 64 行，原地使用私有工作区的下三角。
- **位压缩构型精确哈希去重。** 符合条件的位压缩占据批次通过全键精确 GPU 哈希表去重，使 `local_energy` 与 `apply_operator` 仅对唯一目标构型解码并调用波函数，再按原样本顺序归约。
- **分子 `direct` 估计器分块（A100 与 RTX 4090 D）。** 限制稠密候选分块大小并在调用波函数前跨分块合并抽样邻居。
- **批量 `slogdet`（SM70、SM80、SM89）。** 非求导模式下的 `float64` 与 `complex128` 批次按矩阵阶数和批大小在 PyTorch、warp 并行 / 多 warp 分块主元 LU 以及 cuBLAS 批量 LU + Triton 对数模/相位归约间自动选择。奇异矩阵在私有工作区复核并返回符号/相位 `0` 与 `logabsdet = -inf`；`requires_grad` 与 `torch.compile` 调用始终走 PyTorch 原生路径。

## C++/CUDA 源码开发工具

```bash
python tools/clangd.py
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

`tools/clangd.py` 自动探测当前 PyTorch 头文件路径与 C++ ABI 标志以生成 `csrc/compile_commands.json`（默认 `sm_70`，可通过 `--cuda-arch sm_89` 切换目标架构）。

---

相关文档：[波函数计算精度](precision.md) · [显存预算](memory.md) · [技术文档](README.md)
