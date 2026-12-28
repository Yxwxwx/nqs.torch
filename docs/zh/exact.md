# 稀疏 exact diagonalization

[English](../exact.md) · [技术文档](README.md)

构造好[自定义格点](hamiltonian.md)或[分子 Hamiltonian](molecular_local_energy.md) 后，直接调用 `H.diagonalize(...)` 即可在声明的对称扇区内求解最低的若干代数本征对，用同一套算符对象为 VMC、激发态与 TDVP 提供精确基准：

```bash
python examples/hubbard_2d.py
```

```python
result = H.diagonalize(k=3, device="cpu", representation="auto", tol=1e-10)
print(result.eigenvalues, result.residuals, result.selection_reason)
```

## 字典序基矢与独立残差复核

`H.index` 提供当前扇区维数及按字典序排列的 `rank`、`unrank` 与 `iter_chunks` 工具；`result.eigenvectors` 以列向量形式按该基矢顺序存储本征态。与外部程序核对时请先对齐轨道顺序与 Fock 相位约定，并在简并重态上比较整个不变子空间而非单个列向量。

返回前，求解器会独立重算各本征对的相对/绝对残差及本征向量正交性；若迭代停滞未达 `tol`，将抛出 `ConvergenceError` 并在 `error.result` 上附带当前部分结果与诊断元数据。

## 矩阵表示、外部算符与硬件后端

| `representation` | 计算策略与内存特征 |
| --- | --- |
| `auto` | 默认模式。在符合条件的 GPU 二态空间优先启用直接位串寻址；其余情形结合 `memory_budget_bytes`（数值上限或 `"auto"`）判断 CSR 与 Krylov 工作区是否放得下，放得下选 `csr`，否则自动切至 `matrix_free`。 |
| `csr` | 一次性组装稀疏矩阵并在 Krylov 迭代中反复复用（适合矩阵行生成较慢的体系）。 |
| `matrix_free` | 每次矩阵–向量乘实时执行编译好的行算符，将矩阵存储开销降至最低。 |
| `dense` | 构造稠密矩阵调用 `torch.linalg.eigh`，适合极小扇区或全谱计算（默认上限 `dense_max_dimension=256`）。 |

- **SciPy 导出与外部算符接入。** CPU 上可通过 `H.to_scipy_csr()` 分块导出 SciPy CSR 矩阵，或用 `H.as_linear_operator()` 获取 `LinearOperator`。反之，`nqs_torch.exact.diagonalize(op, k=2)` 也支持任何提供 `op.space`（`Space`）、`op.dtype`（`float64` / `complex128`）与 `op.connections(x)` 的外部算符对象（通过 `op.row_capacity` 或 `PreparedRows.capacity` 声明每行非对角连接数上界以避免按稠密矩阵估算内存）。
- **求解器与硬件加速。** 单进程 CPU 调用带简并防漏根（deflation）校验的 SciPy ARPACK（`eigsh`）。单卡与多卡 GPU 采用向预分配 Krylov 工作区追加列的 restarted block Rayleigh–Ritz 求解器：在受支持的 NVIDIA GPU 上自动启用调优 CSR SpMV、位压缩二态交换核函数，以及完整二态直积空间上免查表的位串直接翻转寻址（传入 `execution="torch"` 可在同精度下运行可移植参考实现）。

## 多 GPU 联合求解大扇区

按每张 GPU 一进程启动，在各 rank 上构造相同的 `H`，并将本地 `device` 与已初始化的 `process_group` 传入 `H.diagonalize(...)`（`representation` 取 `"auto"`、`"csr"` 或 `"matrix_free"`，按 rank 设置 `memory_budget_bytes` 并预留通信缓冲）：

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

每个 rank 仅持有本地行分片（`result.basis_slice`）的矩阵与 Krylov 向量，矩阵–向量乘时跨卡收集当前向量块，内积与残差做全局归约。

## 有限支持集上的物理量

`nqs_torch.estimator.ConfigurationDistribution(space, x, psi)` 归一化无重复组态上的完整振幅向量。未列组态视作零振幅。`ipr` 为 Born 概率平方和，`entropy` 为香农熵。`occupations()` 返回自旋轨道平均占据，`renyi2(sites)` 在给定占据基的张量分解下计算二阶 Rényi 熵，使用自然对数并检查稠密矩阵内存预算。分布式数据须先汇总。不能把无权链样本直接当作振幅。

`SpinCorrelationOperator(space, left, right)` 提供两个不相交空间轨道组间自旋内积的精确 bra 行。总自旋平方使用 `SpinSquaredOperator(space)`。
