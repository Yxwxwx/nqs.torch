# 稀疏精确对角化

若为已编译的 H 覆盖 `connections`，CSR、矩阵自由乘法和求谱都使用新的矩阵行。此时每行最多按整个扇区的列数预留空间，厄米性按实际矩阵元核对。`H.to_scipy_csr(execution="torch")` 可显式选择可移植的行实现。

先按[自定义 Hamiltonian](hamiltonian.md)定义物理算符和目标扇区。

## 求解接口

`H.index` 按声明的局域态编号提供字典序 `dimension / rank / unrank / iter_chunks`。本征矢按列返回，可用相同索引恢复组态。`H.to_scipy_csr()` 分块装配，`H.as_linear_operator()` 提供 CPU 的 `matvec` 和 `matmat`。`H.diagonalize(...)` 委派给 `exact.diagonalize(H,...)`。

角动量和双群使用相同的索引与求解器。`target` 固定所有轴，`sector={轴号: 值}` 只固定列出的轴，显式的 0 会选定该轴的零荷。合法但不可达的扇区维数是零，求谱时报 `no eigenpairs in an empty sector (D=0)`。比较不同软件的本征矢时，先按轨道顺序和费米相位对齐基组，简并根应比较整个子空间的投影。两个独立脚本展示如何构造 H、读取扇区维数、能量和真残差。[标量 Lz 示例](../examples/scalar_lz_ed.py) · [旋量 Jz 与 C2h* 示例](../examples/spinor_jz_ed.py)

- `representation` 接受 `csr`、`matrix_free`、`auto`、`dense`。`auto` 同时预算存储和 Krylov 工作区，结果附选择原因。小空间全谱须显式请求 `dense`，默认上限 `dense_max_dimension=256`。
- `which="SA"` 求最低代数根。`k`、`tol`、`maxiter`、`seed`、`device` 和 `memory_budget_bytes` 可配置。返回真残差、正交误差、求解器及可用计数。未收敛抛出带 `result` 的 `ConvergenceError`。
- 单进程 CPU 稀疏求解用 SciPy ARPACK。加速卡和分布式求解使用重启的 block Rayleigh–Ritz，CSR 通过稀疏矩阵乘法应用，matrix-free 直接应用算符。稀疏路径的稠密分解限于投影空间。

## 设备与后端

模型定义和 `H.connections` 的行格式独立于设备。传入 PyTorch 设备上的组态即可查询本机行。对可运行通用张量算子的加速卡，可以这样调用 ED。

```python
rows = H.connections(x, execution="torch")
result = H.diagonalize(k=3, device=x.device, representation="matrix_free", execution="torch")
```

`execution="auto"` 会为实测适用的 NVIDIA 模型和形状启用专用路径。`execution="torch"` 使用通用 PyTorch 张量路径和标准稀疏乘法，便于跨设备对拍。ED 保留 FP64/complex128 精度契约。其他设备需要由其 PyTorch 运行时提供相应精度、索引、归约和线性代数算子。

算子派发策略由 `_dispatch.py` 管理，二态扇区的 Triton 矩阵应用实现在 `_kernels/triton/exact/`。

## 单个扇区的多卡 ED

在每个 rank 上构造相同的 `H`，初始化 PyTorch process group，然后把组传给 `diagonalize`。各 rank 使用自己的设备，传入相同的求解参数，共同完成一次求解。

```python
import os

import torch
import torch.distributed as dist

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group("nccl")
try:
    result = H.diagonalize(
        k=4,
        device=device,
        representation="matrix_free",
        process_group=dist.group.WORLD,
        memory_budget_bytes=10 << 30,
        tol=1e-9,
    )
    print(result.eigenvalues, result.basis_slice)
finally:
    dist.destroy_process_group()
```

多卡支持 `csr`、`matrix_free` 和 `auto`。各 rank 的本征值和全局残差相同。每个 rank 的 `eigenvectors` 只含 `basis_slice` 指定的字典序行，列对应同一组谱根。需要完整矢量时按 `basis_slice.start` 汇集和拼接，`global_dimension` 给出总行数。Krylov 基和矩阵行按 rank 分布，矩阵应用时汇集当前向量块。内积和残差用全局归约。预算按每卡计算，包含临时通信工作区。实际加速取决于扇区规模和 GPU 互连。

使用 `torchrun --standalone --nproc-per-node=4 examples/distributed_ed.py --sites 24` 启动。在 SAI 使用站点分配的设备可见性和仓库的四卡 Slurm 启动器。CPU 可用 `--device cpu` 和 Gloo 校核。同一脚本直接用 Python 启动时走单设备求解。[完整示例](../examples/distributed_ed.py)

仓库的 `uv.lock` 锁定开发用的 CUDA 12.6 环境，GPU 验收在 SAI 单节点四张 V100 上进行。发布 wheel 可安装到已有的兼容 PyTorch 环境，基础依赖允许 CPU build，Triton 随可选的 `nvidia` extra 提供。ROCm 版 PyTorch 也使用 `cuda:0` 设备名，运行时用 HIP build 信息区分。[PyTorch HIP 文档](https://docs.pytorch.org/docs/main/notes/hip.html)
