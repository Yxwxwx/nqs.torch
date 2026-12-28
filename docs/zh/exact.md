# 稀疏 exact diagonalization

[English](../exact.md) · [技术文档](README.md)

编译好 [自定义](hamiltonian.md) 或 [分子](molecular_local_energy.md) Hamiltonian 后，调用 `H.diagonalize(...)` 即可在声明的对称扇区内求解最低的若干代数本征对——直接由传给 VMC 与 TDVP 的同一个 `H` 给出精确参考能量、自旋/点群归属与变分基准：

```bash
python examples/hubbard_2d.py
python examples/molecular_ed.py
```

```python
# 给定任意已编译的 Hamiltonian H（例如来自 examples/hubbard_2d.py）：
result = H.diagonalize(k=3, device="cpu", representation="auto", tol=1e-10)
print(result.eigenvalues, result.residuals, result.selection_reason)
```

## 基矢顺序与独立残差复核

`H.index` 提供扇区维数及字典序 `rank`、`unrank`、`iter_chunks` 工具，`result.eigenvectors` 按该字典序基矢以列向量存储本征态。与外部程序比对本征向量时，需先对齐轨道顺序与 Fock 相位约定，并在简并多重态上比较不变子空间而非单列向量。

返回前，`diagonalize` 会独立重算相对与绝对本征残差以及本征向量正交性；若收敛停滞在 `tol` 之上，将抛出 `ConvergenceError` 并在 `error.result` 上附带当前诊断信息。

## 矩阵表示、外部算符与硬件后端

| `representation` | 策略与内存占用 |
| --- | --- |
| `auto` | 默认策略。在符合条件的 GPU 上优先使用直接二进制位串寻址；否则当矩阵与 Krylov 工作区可放入 `memory_budget_bytes`（数值或 `"auto"`）时选 `csr`，超出预算时回退 `matrix_free`。 |
| `csr` | 一次性组装稀疏矩阵并在 Krylov 迭代间复用（适合行生成开销占主导的体系）。 |
| `matrix_free` | 每次矩阵—向量乘直接按编译行计划作用 $H$，最大限度节省矩阵存储。 |
| `dense` | 在极小扇区上构造稠密矩阵调用 `torch.linalg.eigh`（默认维数上限 `dense_max_dimension=256`）。 |

- **SciPy 与外部算符适配。** CPU 上可通过 `H.to_scipy_csr()` 分块组装 SciPy CSR 矩阵，或通过 `H.as_linear_operator()` 获取 `LinearOperator`。反之，`nqs_torch.exact.diagonalize(op, k=2)` 亦支持任何暴露 `op.space`（`Space`）、`op.dtype`（`float64` / `complex128`）与 `op.connections(x)` 的外部算符对象（建议声明 `op.row_capacity` 或 `PreparedRows.capacity` 以避免按稠密矩阵预估显存）。
- **硬件后端。** 单进程 CPU 调用 SciPy ARPACK（`eigsh`）并做简并根核查；单卡与多卡 GPU 在预分配的 Krylov 工作区内运行 restarted block Rayleigh–Ritz 求解器，自动启用优化的 CSR SpMV、两态交换内核与全二进制直积空间免查表位翻转寻址（设 `execution="torch"` 可切换至同精度可移植参考路径）。

## 多 GPU 分布式精确对角化

将单个大维数扇区分布到多张 GPU 时，按每卡一进程启动并将当前 rank 的 `device` 与已初始化的 `process_group` 传给 `H.diagonalize(...)`（`representation` 取 `"auto"`、`"csr"` 或 `"matrix_free"`；按单卡可用显存及通信余量设置 `memory_budget_bytes`）：

```python
import os
import torch
import torch.distributed as dist

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group("nccl")
try:
    result = H.diagonalize(k=4, device=device, process_group=dist.group.WORLD)
finally:
    dist.destroy_process_group()
```

每个 rank 仅存储属于自身的矩阵行分片（`result.basis_slice`）与 Krylov 向量分片，在矩阵—向量乘时聚合活动向量块并全局归约内积与残差。

## 有限支撑波函数观测量

利用 `nqs_torch.estimator` 中的精确算符工具分析 ED 本征态（或确定性全支撑态向量；分布式分片需先收集完整行，切勿将未加权 MCMC 样本直接当作振幅传入）：

```python
import torch
from nqs_torch.estimator import (
    ConfigurationDistribution,
    OneBodyOperator,
    SpinCorrelationOperator,
    SpinSquaredOperator,
)

rows = H.index.unrank(torch.arange(H.index.dimension, dtype=torch.int64))
psi0 = result.eigenvectors[:, 0]

dist_info = ConfigurationDistribution(H.space, rows, psi0)
print("IPR:", dist_info.ipr, "Shannon H:", dist_info.entropy)
print("轨道平均占据数:", dist_info.occupations())
print("半体系二阶 Rényi 熵 (nats):", dist_info.renyi2(range(len(H.space.dims) // 2)))

s2_op = SpinSquaredOperator(H.space)
spin_corr = SpinCorrelationOperator(H.space, left=[0], right=[1])
```

- `ConfigurationDistribution` 在互异基矢行上归一化振幅（未列出的基矢振幅视为零），并在 `renyi2(sites)` 构造约化矩阵前校验稠密内存预算。
- `SpinSquaredOperator(space)`、`SpinCorrelationOperator(space, left, right)`（不相交空间轨道子集间的 $\hat{\mathbf{S}}_A \cdot \hat{\mathbf{S}}_B$）与 `OneBodyOperator(space, matrix)` 均遵循标准 bra 行 `connections(x)` 合同，可同时用于精确期望值与 VMC `local_energy` 测量。

---

相关文档：[自定义 Hamiltonian](hamiltonian.md) · [分子 Hamiltonian](molecular_local_energy.md) · [Variational Monte Carlo](vmc.md)
