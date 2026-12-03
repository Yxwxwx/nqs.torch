# 编辑与构建原生算子

在仓库根目录运行以下命令，为 `csrc/` 生成当前环境的编译数据库。脚本读取已安装 PyTorch 的头文件目录和 C++ ABI。编辑 CUDA 源文件还需要与 PyTorch 匹配的 NVIDIA 开发工具包，包括 cuBLAS 和 CCCL 头文件。可加载集群的 CUDA module，或将 `CUDA_HOME` 设为工具包根目录。

```bash
uv run --no-sync python tools/clangd.py
```

打开仓库中的原生源码时，clangd 会读取 `csrc/.clangd` 和生成的 `csrc/compile_commands.json`。数据库包含本机绝对路径，切换虚拟环境、工具包或移动检出目录后重新运行命令。只有 CPU 开发环境时，脚本也能为 C++ 绑定和头文件生成条目。

默认用 Volta 的 `sm_70` 分析 CUDA 源码；例如为另一架构运行 `tools/clangd.py --cuda-arch sm_89`。此参数仅供编辑器使用。实际扩展仍使用 PyTorch 的构建流程和 `TORCH_CUDA_ARCH_LIST`。

```bash
clang-format --dry-run --Werror csrc/cuda/*/*.{cpp,cu,h}
clang-tidy -p csrc csrc/cuda/linalg/cublas_lu.cu
```

MUSA 的绑定、头文件和 `.mu` 实现在 `csrc/musa/<operator>/`。使用供应商的 PyTorch 扩展构建器和 mcc，在相同 PyTorch、SDK 和设备架构上加载生成的共享库。wheel 附带可选扩展源码。构建与双卡验证命令见[后端迁移与 MUSA 实机验证](musa.md)。

MUSA 的批量 LU 在私有副本上工作。每个有限矩阵的 `info` 沿用 LAPACK 约定，正值是首个零主元的 1 基下标。含 NaN 或 Inf 的矩阵用 `info=-1` 标记，后续应忽略该行的 LU 因子。批内其余矩阵仍独立分解。局域能使用的 `slogdet` 在这种输入上返回零相位和 NaN 对数幅度。
